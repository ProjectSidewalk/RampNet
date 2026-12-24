#!/usr/bin/env python
"""Stage 1's placement step on open imagery: aim the crop model at inventory bearings.

For each harvest pano with inventory ramps 3-18 m away, cut Stage 1's own strip (90-degree view at
-30 degrees, centre third, +-18.4 degrees of bearing; rampnet/stage1_geometry.py) at each ramp's
bearing, run projectsidewalk/rampnet-crop-model round 2, and store its peaks as pano fractions.

The null, cut in the same panos: one strip per real one at a random bearing at least 40 degrees from
every inventory ramp within 30 m. The crop model was trained on crops that DO face a ramp, so its hit
rate at a bearing with no ramp is the number that decides whether its placements can be labels.

Input rows (--jobs, one JSON per line): {id, set, h, strips: [[bearing_deg, dist_m, inv_index, kind]]}
with kind 1 = inventory, 0 = null. Written by make_jobs() from harvest metadata. Resumable per part.
"""
import argparse, glob, json, os, sys, time
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
SW, SH = 352, 1024                       # the crop model's input
HW, HH = 88, 256                         # its heatmap
F = 0.5                                  # tan(45 deg) focal in units of render width: x_cam = (u - .5) / F


def strip_rays(u, v, theta, phi=-30.0):
    """(lon, lat) degrees of strip fractions u, v in [0, 1] (u spans the centre third of a
    90-degree view centred at pano longitude theta)."""
    cx = ((1 / 3 + np.asarray(u, float) / 3) - .5) / F
    cy = -(np.asarray(v, float) - .5) / F
    t, p = np.radians(theta), np.radians(phi)
    # camera basis in (right, up, forward) at longitude 0, pitched by phi, then turned by theta
    y = cy * np.cos(p) + np.sin(p)
    z = -cy * np.sin(p) + np.cos(p)
    lon = np.degrees(np.arctan2(cx, z) + t)
    lat = np.degrees(np.arctan2(y, np.hypot(cx, z)))
    return lon, lat


def ray_xy(lon, lat, pr=(0., 0.)):
    """Pano fractions of gravity-frame rays; pr = (pitch, roll) in rampnet.stage1_geometry's signs."""
    if pr[0] or pr[1]:
        from rampnet.stage1_geometry import gravity_to_rig
        lon, lat = gravity_to_rig(lon, lat, pr[0], pr[1])
    return (0.5 + np.asarray(lon) / 360.0) % 1.0, 0.5 - np.asarray(lat) / 180.0


def make_jobs(panos, inv_dir, out, rmin=3.0, rmax=18.0, seed=1223):
    import harvest_geo as G
    from label_study import rings
    P = {}
    for l in open(panos):
        r = json.loads(l); P[r['id']] = r
    yes, _ = G.load_inventories(inv_dir)
    R = rings(P, yes); rng = np.random.default_rng(seed); n = [0, 0, 0]
    with open(out, 'w') as f:
        for i, (b, d, q) in R.items():
            use = np.where((d >= rmin) & (d <= rmax))[0]
            if not len(use):
                continue
            s = [[round(float(b[k]), 2), round(float(d[k]), 2), int(q[k]), 1] for k in use]
            free = [t for t in range(0, 360, 5) if np.all(np.abs((b - t + 180) % 360 - 180) >= 40)]
            if free:
                for k in use:
                    s.append([float(rng.choice(free)), round(float(d[k]), 2), -1, 0])
            n[0] += 1; n[1] += len(use); n[2] += len(s) - len(use)
            # tilt_fit.py: the harvest's stored pose maps gravity to image as (-pitch, +roll)
            f.write(json.dumps({'id': i, 'set': P[i]['set'], 'h': P[i]['h'], 'strips': s,
                                'pr': [-(P[i]['pitch'] or 0.), P[i]['roll'] or 0.]}) + '\n')
    print('panos, inventory strips, null strips', n)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--make-jobs', nargs=3, metavar=('PANOS', 'INV', 'OUT'))
    ap.add_argument('--jobs'); ap.add_argument('--roots'); ap.add_argument('--ckpt'); ap.add_argument('--out')
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--n-shards', type=int, default=1)
    ap.add_argument('--limit', type=int)
    a = ap.parse_args()
    if a.make_jobs:
        return make_jobs(*a.make_jobs)
    import torch
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image
    from skimage.feature import peak_local_max
    from rampnet.loading import load_checkpoint
    from rampnet.model import IMAGENET_MEAN, IMAGENET_STD, KeypointModel
    roots = dict(r.split('=', 1) for r in a.roots.split(','))
    rows = [json.loads(l) for l in open(a.jobs)][a.shard::a.n_shards][:a.limit]
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, f'crop_{a.shard:02d}.jsonl')
    done, keep = set(), []
    if os.path.exists(out):
        for l in open(out):
            try:
                done.add(json.loads(l)['id']); keep.append(l)
            except ValueError:
                pass                                            # a torn last line after a preemption
        open(out + '.tmp', 'w').writelines(keep); os.replace(out + '.tmp', out)
    todo = [r for r in rows if r['id'] not in done]
    print(f'{len(rows)} panos, {len(done)} done', flush=True)
    model = load_checkpoint(KeypointModel(heatmap_size=(HH, HW), pretrained_backbone=False), a.ckpt).eval().cuda()
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1).cuda(); std = torch.tensor(IMAGENET_STD).view(3, 1, 1).cuda()
    uu, vv = np.meshgrid((np.arange(SW) + .5) / SW, (np.arange(SH) + .5) / SH)

    def load(r):
        try:
            im = Image.open(os.path.join(roots[r['set']], r['id'][:2], r['id'] + '.jpg')).convert('RGB')
            return r, torch.from_numpy(np.asarray(im).copy())
        except Exception as e:
            return r, repr(e)
    t0 = time.time()
    with ThreadPoolExecutor(6) as ex, open(out, 'a') as f:
        for i in range(0, len(todo), 24):
            for n, (r, im) in enumerate(ex.map(load, todo[i:i + 24])):
                if isinstance(im, str):
                    print('SKIP', r['id'], im, flush=True); continue
                im = im.cuda().permute(2, 0, 1)[None].float() / 255
                im = torch.cat([im, im[..., :1]], -1)            # wrap column, so sampling crosses the seam
                res = []
                for j in range(0, len(r['strips']), 16):
                    S = r['strips'][j:j + 16]; g = []
                    for s in S:
                        x, y = ray_xy(*strip_rays(uu, vv, s[0] - r['h']), r.get('pr', (0., 0.)))
                        W, Hh = im.shape[-1] - 1, im.shape[-2]
                        px = (x * W - .5) % W; py = np.clip(y * Hh - .5, 0, Hh - 1)
                        g.append(np.stack([px / W * 2 - 1, py / (Hh - 1) * 2 - 1], -1))
                    g = torch.from_numpy(np.stack(g)).float().cuda()
                    x = torch.nn.functional.grid_sample(im.expand(len(S), -1, -1, -1), g, align_corners=True)
                    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
                        hm = model((x - mean) / std).float()[:, 0].clamp(0, 1).cpu().numpy()
                    for s, h in zip(S, hm):
                        pk = peak_local_max(h, min_distance=8, threshold_abs=0.1, exclude_border=False, num_peaks=6)
                        lon, lat = strip_rays((pk[:, 1] + .5) / HW, (pk[:, 0] + .5) / HH, s[0] - r['h'])
                        xx, yy = ray_xy(lon, lat, r.get('pr', (0., 0.)))
                        # x, y in the image; confidence; bearing and depression in the gravity frame
                        res.append([[round(float(p), 5), round(float(q), 5), round(float(h[c[0], c[1]]), 3),
                                     round(float(o + r['h']) % 360, 3), round(float(-t), 3)]
                                    for p, q, c, o, t in zip(xx, yy, pk, lon, lat)])
                f.write(json.dumps({'id': r['id'], 'strips': r['strips'], 'peaks': res}) + '\n')
            f.flush()
            if (i // 24) % 10 == 0:
                print(f'{i + 24}/{len(todo)} {(time.time() - t0) / (i + 24):.2f} s/pano', flush=True)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
