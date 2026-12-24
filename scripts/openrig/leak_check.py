#!/usr/bin/env python
"""Leak check of the openrig training panos against EVERY reviewed split (fails closed).

Compares harvest panos with: every benchmark/*/records.jsonl of this checkout, every id list under
benchmark/ (*ids*.txt), and Rio Linda's records (branch origin/benchmark/rio_linda, --rio-linda).
Fails on a shared pano id, a shared sequence, or a pano within --km of a reviewed one. A creator who
also shot a reviewed split is excluded from training (--drop-out lists the ids), because the harvest
shares that person's rig and mounting with the split. GSV replay ids are checked by id only: the
published Stage 2 set has always held four Bend panos, which are dropped here.
"""
import argparse, collections, glob, json, math, os, sys
import numpy as np
from scipy.spatial import cKDTree

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')


def xyz(ll):
    a = np.radians(np.asarray(ll, float).reshape(-1, 2))
    return 6371.0 * np.stack([np.cos(a[:, 0]) * np.cos(a[:, 1]), np.cos(a[:, 0]) * np.sin(a[:, 1]),
                              np.sin(a[:, 0])], -1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--harvest', required=True, help='meta/panos.jsonl')
    ap.add_argument('--train-ids', help='the ids actually trained on (default: all harvest panos)')
    ap.add_argument('--replay-ids')
    ap.add_argument('--rio-linda')
    ap.add_argument('--km', type=float, default=5.0)
    ap.add_argument('--drop-out')
    a = ap.parse_args()
    rec, files = [], sorted(glob.glob(os.path.join(ROOT, 'benchmark/*/records.jsonl')))
    if a.rio_linda:
        files.append(a.rio_linda)
    ids, seqs, creators, pos = {}, {}, collections.defaultdict(set), []
    for f in files:
        split = 'rio_linda' if f == a.rio_linda else os.path.basename(os.path.dirname(f))
        n = 0
        for l in open(f):
            if not l.strip():
                continue
            p = json.loads(l)['pano']; n += 1
            ids[str(p['panorama_id'])] = split
            if p.get('sequence_id'):
                seqs[str(p['sequence_id'])] = split
            c = ((p.get('source_metadata') or {}).get('creator') or {})
            if isinstance(c, dict) and c.get('id'):
                creators[str(c['id'])].add(split)
            if p.get('lat') is not None:
                pos.append((float(p['lat']), float(p['lng']), split))
        rec.append((split, n))
    for f in glob.glob(os.path.join(ROOT, 'benchmark/**/*ids*.txt'), recursive=True):
        for l in open(f):
            t = l.split('#')[0].strip()
            if t:
                ids.setdefault(t, os.path.relpath(f, ROOT))
    T = cKDTree(xyz([p[:2] for p in pos]))
    H = [json.loads(l) for l in open(a.harvest)]
    drop = {h['id'] for h in H if str(h['creator']) in creators}
    if a.train_ids:
        want = {l.strip() for l in open(a.train_ids) if l.strip()}
        miss = want - {h['id'] for h in H}
        assert not miss, f'{len(miss)} trained ids have no harvest metadata'
        H = [h for h in H if h['id'] in want]
    d, j = T.query(xyz([(h['lat'], h['lng']) for h in H]))
    bad_id = [h['id'] for h in H if h['id'] in ids]
    bad_seq = [h['id'] for h in H if str(h['seq']) in seqs]
    bad_cr = collections.Counter((h['creator'], tuple(sorted(creators[str(h['creator'])])))
                                 for h in H if str(h['creator']) in creators)
    near = [h['id'] for h, q in zip(H, d) if q < a.km]
    rep = {'reviewed': rec, 'reviewed_ids': len(ids), 'reviewed_sequences': len(seqs),
           'reviewed_creators': len(creators), 'harvest_checked': len(H), 'shared_id': len(bad_id),
           'shared_sequence': len(bad_seq), 'shared_creator': {str(k): v for k, v in bad_cr.items()},
           f'within_{a.km}km': len(near), 'nearest_km': round(float(d.min()), 1),
           'nearest_split': pos[int(j[d.argmin()])][2]}
    fail = bool(bad_id or bad_seq or near or (a.train_ids and bad_cr))
    if a.replay_ids:
        r = [l.strip() for l in open(a.replay_ids) if l.strip()]
        hit = [x for x in r if x in ids]
        rep['replay_ids'], rep['replay_shared'] = len(r), {x: ids[x] for x in hit}
        fail |= bool(hit)
    if a.drop_out:
        open(a.drop_out, 'w').write(''.join(sorted(x + '\n' for x in drop)))
        rep['creator_dropped'] = len(drop)
    rep['verdict'] = 'FAIL' if fail else 'PASS'
    print(json.dumps(rep, indent=1))
    return int(fail)


if __name__ == '__main__':
    sys.exit(main())
