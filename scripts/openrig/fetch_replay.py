#!/usr/bin/env python
"""Fetch a seeded subset of the published Stage 2 TRAIN shards as GSV replay (openrig track).

The full re-stage needs 431 GB of shards plus 462 GB of output; a 2,000-step fine-tune at global
batch 16 draws at most 32,000 panos, so this takes --shards of the 128 train shards (seeded, sorted),
one at a time: download to node-local disk, write the jpg/json pairs with
restage_from_parquet.process_shard (the parquet's own bytes, placeholder rows quarantined), delete
the shard. Resumable: a shard with a done-marker is skipped, a pano with both files is not rewritten.
"""
import argparse, json, os, random, shutil, sys, time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from restage_from_parquet import process_shard, split_state     # noqa: E402

REV = 'ee882e3f3c779dc13182f307bca616e50d9b8c5c'
REPO = 'projectsidewalk/rampnet-dataset'


def one(job):
    i, out, scratch = job
    mark = Path(out) / 'done' / f'{i:05d}'
    if mark.exists():
        return i, 'already done'
    from huggingface_hub import hf_hub_download
    d = Path(scratch) / f'sh{i}'
    for t in range(6):
        try:
            p = hf_hub_download(REPO, f'train/data-{i:05d}-of-00128.parquet', repo_type='dataset',
                                revision=REV, local_dir=str(d))
            break
        except Exception as e:                                   # network: back off and retry
            print(f'shard {i} try {t + 1}: {str(e)[:200]}', flush=True)
            time.sleep(30 * 2 ** t)
    else:
        raise SystemExit(f'shard {i}: download failed')
    r = process_shard((p, str(Path(out) / 'train'), str(Path(out) / '_quarantine')))
    shutil.rmtree(d)
    mark.write_text(json.dumps(r))
    return i, r


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True)
    ap.add_argument('--scratch', required=True)
    ap.add_argument('--shards', type=int, default=28)
    ap.add_argument('--seed', type=int, default=1223)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    ids = sorted(random.Random(a.seed).sample(range(128), a.shards))
    out = Path(a.out)
    for s in ('train', 'done'):
        (out / s).mkdir(parents=True, exist_ok=True)
    for t in (out / 'train').glob('*.tmp'):
        t.unlink()
    print('shards', ids, flush=True)
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(one, [(i, a.out, a.scratch) for i in ids]):
            print(time.strftime('%T'), r, flush=True)
    pairs, jo, js, tmp, dig = split_state(out / 'train')
    (out / 'REPLAY.json').write_text(json.dumps({'revision': REV, 'shards': ids, 'pairs': pairs,
                                                 'jpg_only': jo, 'json_only': js, 'ids_sha256': dig}, indent=1))
    print('DONE', pairs, jo, js, tmp, dig, flush=True)
    return 1 if (jo or js or tmp) else 0


if __name__ == '__main__':
    sys.exit(main())
