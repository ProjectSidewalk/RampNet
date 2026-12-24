#!/usr/bin/env python
"""Low-floor curb-ramp responses on the harvested open-imagery panoramas (openrig track).

For every pano in --panos (one JSON per line, with `id` and `set`) this runs the three one-epoch
DINOv3-ConvNeXt RampNets of #107 and the released ConvNeXt V2 model, single pass, and stores

* `ens`:      peaks of the MEAN heatmap of the three DINOv3 seeds, floor 0.02, min_distance 10;
* `s42/s1/s2/rel`: each model's own peaks, floor 0.05;
* a max-pooled (128 x 256, uint8) copy of the mean heatmap, so a later step can read the
  response at any projected point, peak or not.

No benchmark pano is read here: the panos come from the crosswalk harvest (labeler issue 244).
Sharded by position in the file and resumable: an id already in the output is skipped, and the npz
parts are written atomically every --part panos.
"""
import argparse, glob, json, os, sys, time
import numpy as np
import torch
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from skimage.feature import peak_local_max
from torchvision import transforms

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from rampnet.loading import load_checkpoint                                    # noqa: E402
from rampnet.model import BACKBONE_NAME, DINOV3_CONVNEXT_BASE, IMAGENET_MEAN, IMAGENET_STD, KeypointModel  # noqa: E402

PRE = transforms.Compose([transforms.Resize((2048, 4096)), transforms.ToTensor(),
                          transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def peaks(h, floor, top=150):
    pk = peak_local_max(np.clip(h, 0, 1), min_distance=10, threshold_abs=floor,
                        exclude_border=False, num_peaks=top)
    H, W = h.shape
    return [[round(float(c / W), 5), round(float(r / H), 5), round(float(h[r, c]), 4)] for r, c in pk]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--panos', required=True)
    ap.add_argument('--roots', required=True, help='set=dir pairs, comma separated')
    ap.add_argument('--ckpt', action='append', required=True, help='name=path; name rel uses ConvNeXt V2')
    ap.add_argument('--out', required=True)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--n-shards', type=int, default=1)
    ap.add_argument('--limit', type=int)
    ap.add_argument('--flat', action='store_true', help='images sit directly in the root')
    ap.add_argument('--part', type=int, default=500)
    a = ap.parse_args()
    roots = dict(r.split('=', 1) for r in a.roots.split(','))
    rows = [json.loads(l) for l in open(a.panos)][a.shard::a.n_shards][:a.limit]
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, f'peaks_{a.shard:02d}.jsonl')
    # an id counts as done only when its npz part exists too, so a preemption loses at most one part
    done = set()
    for p in glob.glob(os.path.join(a.out, f'heat_{a.shard:02d}_*.npz')):
        done |= set(np.load(p)['ids'].tolist())
    keep = []
    if os.path.exists(out):
        for l in open(out):
            try:
                if json.loads(l)['id'] in done:
                    keep.append(l)
            except ValueError:
                pass
        with open(out + '.tmp', 'w') as f:
            f.writelines(keep)
        os.replace(out + '.tmp', out)
    todo = [r for r in rows if r['id'] not in done]
    print(f'shard {a.shard}: {len(rows)} panos, {len(done)} done, {len(todo)} to do', flush=True)
    models = {}
    for c in a.ckpt:
        name, path = c.split('=', 1)
        m = KeypointModel(backbone_name=BACKBONE_NAME if name == 'rel' else DINOV3_CONVNEXT_BASE)
        models[name] = load_checkpoint(m, path).eval().cuda()

    def load(r):
        p = os.path.join(roots[r['set']], '' if a.flat else r['id'][:2], r['id'] + '.jpg')
        try:
            return r, PRE(Image.open(p).convert('RGB'))
        except Exception as e:
            return r, repr(e)

    ids, maps, lines, t0, n = [], [], [], time.time(), 0

    def flush():
        nonlocal ids, maps, lines
        if not ids:
            return
        part = os.path.join(a.out, f'heat_{a.shard:02d}_{ids[0]}.npz')
        with open(out, 'a') as f:
            f.writelines(lines)
        with open(part + '.tmp', 'wb') as f:
            np.savez_compressed(f, ids=np.array(ids), heat=np.stack(maps))
        os.replace(part + '.tmp', part)
        ids, maps, lines = [], [], []

    with ThreadPoolExecutor(6) as ex:
        for i in range(0, len(todo), 24):
            for r, t in ex.map(load, todo[i:i + 24]):
                if isinstance(t, str):
                    print('SKIP', r['id'], t, flush=True)
                    continue
                x = t.unsqueeze(0).cuda(non_blocking=True)
                hs = {}
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
                    for k, m in models.items():
                        hs[k] = m(x).float()[0, 0]
                ens = torch.stack([h for k, h in hs.items() if k != 'rel']).mean(0)
                if not torch.isfinite(ens).all() or not torch.isfinite(hs.get('rel', ens)).all():
                    raise SystemExit(f'non-finite heatmap on {r["id"]}')
                pooled = torch.nn.functional.max_pool2d(ens[None, None], 4)[0, 0].clamp(0, 1)
                rec = {'id': r['id'], 'ens': peaks(ens.cpu().numpy(), 0.02)}
                for k, h in hs.items():
                    rec[k] = peaks(h.cpu().numpy(), 0.05)
                ids.append(r['id']); maps.append((pooled.cpu().numpy() * 255).round().astype(np.uint8))
                lines.append(json.dumps(rec) + '\n')
                n += 1
                if len(ids) >= a.part:
                    flush()
                    print(f'{n}/{len(todo)} {(time.time() - t0) / n:.2f} s/pano', flush=True)
    flush()
    print('DONE', n, flush=True)


if __name__ == '__main__':
    main()
