#!/usr/bin/env python
"""Rescue test for silent labels: keep only ramps another pano proves are there today.

place_study.py compares all inventory bearings with null ones, so stale or misplaced inventory points
dilute the silent bucket. Here a strip counts only if the SAME inventory ramp was placed on a strong
panorama peak (>= 0.5, range-consistent) in a DIFFERENT pano. The comparison is conditional, which is
the fair one: among strips where the panorama ensemble reports nothing >= --quiet within the strip,
how often does the crop model still place a range-consistent ramp, at real versus null bearings?
"""
import argparse, collections, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from label_study import load                                                   # noqa: E402
from place_study import fit_heights, near, place, rig_of                       # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--crops', required=True); ap.add_argument('--peaks', required=True); ap.add_argument('--panos', required=True)
    ap.add_argument('--rmax', type=float, default=12.); ap.add_argument('--quiet', type=float, default=.10)
    ap.add_argument('--list')
    a = ap.parse_args()
    P, K = load(a.peaks, a.panos); C = {}
    for f in glob.glob(os.path.join(a.crops, 'crop_*.jsonl')):
        for l in open(f):
            r = json.loads(l)
            if r['id'] in K:
                C[r['id']] = r
    H = fit_heights(P, C, K); seen = collections.defaultdict(set); E = {i: np.array(K[i]['ens']).reshape(-1, 3) for i in C}
    for i, r in C.items():
        h = H[P[i]['creator'], rig_of(P[i])]
        for s, pk in zip(r['strips'], r['peaks']):
            q = place(P[i], s, pk, h, .3, .4) if s[3] else None
            if q is not None and (near(E[i], q) or 0) >= .5:
                seen[P[i]['area'], s[2]].add(i)
    lst = []
    for name, rigs in (('all rigs', None), ('GoPro Max + MAX2', ('GoPro Max', 'MAX2'))):
        for conf in (.4, .6, .8):
            n = np.zeros((3, 2)); base = collections.Counter()
            for i, r in C.items():
                if rigs and rig_of(P[i]) not in rigs:
                    continue
                h = H[P[i]['creator'], rig_of(P[i])]; e = E[i]
                for s, pk in zip(r['strips'], r['peaks']):
                    if s[1] > a.rmax:
                        continue
                    k = 0 if s[3] == 0 else 1
                    other = s[3] == 1 and bool(seen[P[i]['area'], s[2]] - {i})
                    db = np.abs(((e[:, 0] - .5) * 360 + P[i]['h'] - s[0] + 180) % 360 - 180)
                    top = e[(db < 18.4) & (e[:, 1] > .52), 2]; top = top.max() if len(top) else 0
                    if other:
                        base['proven'] += 1; base['strong' if top >= .3 else 'weak' if top >= a.quiet else 'silent'] += 1
                    if top >= a.quiet:
                        continue
                    q = place(P[i], s, pk, h, .3, conf); hit = q is not None
                    n[k] += [1, hit]
                    if other:
                        n[2] += [1, hit]
                        if conf == .4 and not rigs:
                            lst.append({'id': i, 'set': P[i]['set'], 'h': P[i]['h'], 'b': s[0], 'd': s[1], 'inv': s[2], 'q': q, 'H': h, 'rig': rig_of(P[i])})
            r = n[:, 1] / np.maximum(n[:, 0], 1); se = np.sqrt(r * (1 - r) / np.maximum(n[:, 0], 1))
            print(f'{name:17s} conf {conf}: quiet strips  null {r[0]:.3f}+-{se[0]:.3f} (n={int(n[0,0])})  inventory {r[1]:.3f}+-{se[1]:.3f} (n={int(n[1,0])})  '
                  f'proven elsewhere {r[2]:.3f}+-{se[2]:.3f} (n={int(n[2,0])})' + (f'   {dict(base)}' if conf == .4 else ''))
    if a.list:
        json.dump(lst, open(a.list, 'w'))


if __name__ == '__main__':
    main()
