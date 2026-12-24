#!/usr/bin/env python
"""Sparse curb-ramp labels for harvest panos: inventory says there is one, the crop model says where.

A positive is a strip whose placement passes audit2.hit (confidence, and agreement with the inventory
point on the ground, camera lean corrected) AND that the panorama ensemble reports at --min-ens or above. The null audit fixed that
last clause: placements the ensemble reports at >= 0.30 are right at least 92% of the time, those at
0.10-0.30 about two times in three, and those below 0.10 at most about one in five. Two inventory ramps
placed on one point keep the more confident one. Everything else any model reports (panorama ensemble
>= 0.1, crop model >= 0.2, rejected placements) is an ignore point, so an uninventoried
ramp is never taught as background. Mode `sparse`: the loss is on only near positives
(docs/sparse_supervision.md); background is taught by the dense GSV replay mixed in by build_roots.py.

Writes one training JSON per line (the pano JSON of stage_two/train.py) plus a summary.
"""
import argparse, collections, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from label_study import load                                                   # noqa: E402
from audit2 import heights, hit                                             # noqa: E402
from place_study import near, rig_of                    # noqa: E402

MERGE = 0.012          # two placements closer than this (scorer units) are one ramp


def label_pano(p, r, ens, h, tol, conf, rmax, min_ens=0.):
    """(positives [[x, y]], status per positive, inventory index per positive, ignore [[x, y]])."""
    cand = []
    for s, pk in zip(r['strips'], r['peaks']):
        if s[3] != 1 or s[1] > rmax:
            continue
        q = hit(s, pk, h, tol, conf)
        q = q and q[0]
        if q is not None and (near(np.array(ens, float).reshape(-1, 3), q) or 0) >= min_ens:
            cand.append((q[2], q, s[2]))
    pos, inv = [], []
    for c, q, k in sorted(cand, key=lambda t: -t[0]):
        if near(np.array([[*x[:2], 1.] for x in pos]).reshape(-1, 3), q, MERGE) is None:
            pos.append([q[0], q[1]]); inv.append(k)
    e = np.array(ens, float).reshape(-1, 3)
    st = []
    for q in pos:
        c = near(e, q) or 0
        st.append('strong' if c >= .3 else 'weak' if c >= .1 else 'silent')
    P = np.array([[*q, 1.] for q in pos]).reshape(-1, 3); ign = []
    for q in [x for x in ens if x[2] >= .1] + [x for s in r['peaks'] for x in s if x[2] >= .2]:
        if near(P, q, MERGE) is None and near(np.array([[*x, 1.] for x in ign]).reshape(-1, 3), q, .004) is None:
            ign.append([q[0], q[1]])
    return pos, st, inv, ign


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--crops', required=True); ap.add_argument('--peaks', required=True)
    ap.add_argument('--panos', required=True); ap.add_argument('--drop', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--conf', type=float, default=.4)
    ap.add_argument('--tol', type=float, default=2., help='gate in sigmas, audit2.hit')
    ap.add_argument('--rmax', type=float, default=15.); ap.add_argument('--min-ens', type=float, default=.30)
    a = ap.parse_args()
    P, K = load(a.peaks, a.panos)
    drop = {l.strip() for l in open(a.drop) if l.strip()}
    C = {}
    for f in sorted(glob.glob(os.path.join(a.crops, 'crop_*.jsonl'))):
        for l in open(f):
            r = json.loads(l)
            if r['id'] in K:
                C[r['id']] = r
    H = heights(P, C, K)
    n = collections.Counter(); by = collections.defaultdict(collections.Counter)
    with open(a.out, 'w') as f:
        for i in sorted(C):
            if i in drop:
                n['dropped creator'] += 1; continue
            p = P[i]
            pos, st, inv, ign = label_pano(p, C[i], K[i]['ens'], H[rig_of(p)], a.tol, a.conf, a.rmax, a.min_ens)
            if not pos:
                n['no positive'] += 1; continue
            f.write(json.dumps({
                'pano_id': i, 'curb_ramp_points_normalized': pos, 'pano_coord': [p['lat'], p['lng']],
                'pano_azimuth': p['h'], 'pano_meta': {'source': 'mapillary', 'rig': p['rig'], 'capture_date': p['date'],
                                                      'area': p['area'], 'set': p['set'], 'native_sha256': p['sha']},
                'supervision': {'mode': 'sparse', 'sources': st, 'ignore_points': ign, 'city': p['area'],
                                'site_ids': [f"{p['area']}:inv:{k}" for k in inv]}}) + '\n')
            n['panos'] += 1; n['positives'] += len(pos)
            for s in st:
                n[s] += 1; by[rig_of(p)][s] += 1; by[p['area']][s] += 1
    print(json.dumps({'conf': a.conf, 'tol': a.tol, 'min_ens': a.min_ens, 'rmax': a.rmax, 'counts': n, 'by': by,
                      'heights': {k: round(v, 3) for k, v in H.items()}}, indent=1))


if __name__ == '__main__':
    main()
