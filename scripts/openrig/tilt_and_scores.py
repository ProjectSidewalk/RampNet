#!/usr/bin/env python
"""Two checks the debate asked for. (1) Does the silent-label null result survive on near-level panos
(the audit projects with a flat camera; bicycle rigs lean)? (2) Are scores of true ramps compressed on
GoPro imagery relative to GSV (which would make confirmation training more than a threshold move)?"""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from label_study import load                                                   # noqa: E402
from place_study import fit_heights, near, place, rig_of                       # noqa: E402
W = sys.argv[1]
P, K = load(W + '/peaks', W + '/meta/panos.jsonl'); C = {}
for f in glob.glob(W + '/crops/crop_*.jsonl'):
    for l in open(f):
        r = json.loads(l)
        if r['id'] in K:
            C[r['id']] = r
H = fit_heights(P, C, K)
tilt = lambda p: np.hypot(p['pitch'], p['roll']) if p['pitch'] is not None and p['roll'] is not None else np.nan  # noqa: E731
for rigs in (('GoPro Max', 'MAX2'), None):
    for lo, hi in ((0, 3), (3, 8), (8, 90)):
        out = []
        for conf in (.4, .6, .8):
            n = np.zeros((2, 2)); base = np.zeros(2)
            for i, r in C.items():
                p = P[i]; t = tilt(p)
                if not lo <= t < hi or (rigs and rig_of(p) not in rigs):
                    continue
                e = np.array(K[i]['ens']).reshape(-1, 3); h = H[p['creator'], rig_of(p)]
                for s, pk in zip(r['strips'], r['peaks']):
                    if s[1] > 12:
                        continue
                    db = np.abs(((e[:, 0] - .5) * 360 + p['h'] - s[0] + 180) % 360 - 180)
                    top = e[(db < 18.4) & (e[:, 1] > .52), 2]; top = top.max() if len(top) else 0
                    if s[3]:
                        base += [1, top >= .3]
                    if top < .1:
                        n[int(s[3])] += [1, place(p, s, pk, h, .3, conf) is not None]
            q = n[:, 1] / np.maximum(n[:, 0], 1); se = np.sqrt(q * (1 - q) / np.maximum(n[:, 0], 1))
            out.append(f'conf {conf}: inventory {q[1]:.3f}+-{se[1]:.3f} null {q[0]:.3f}+-{se[0]:.3f}')
        print(f"{'GoPro/MAX2' if rigs else 'all':10s} tilt {lo}-{hi}: {int(base[0])} strips, ensemble strong {base[1] / max(base[0], 1):.2f}, quiet n={int(n[1, 0])}/{int(n[0, 0])}  " + ' | '.join(out))
S = {}
for i, r in C.items():
    p = P[i]; e = np.array(K[i]['ens']).reshape(-1, 3)
    for s, pk in zip(r['strips'], r['peaks']):
        q = place(p, s, pk, H[p['creator'], rig_of(p)], .5, .4) if s[3] and s[1] <= 15 else None
        if q is not None and (near(e, q) or 0) >= .3:
            for m in ('s42', 's1', 's2'):
                S.setdefault((('GoPro/MAX2' if rig_of(p) in ('GoPro Max', 'MAX2') else 'other open rigs'), m), []).append(near(np.array(K[i][m]).reshape(-1, 3), q) or 0)
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'docs/data/dinov3_107/caches/')
sys.path[:0] = [D + '../../../..', D + '../../../../scripts/analysis']
from verifier_candidates_258 import label_peaks                                # noqa: E402
from operating_point_curve import read_cache                                   # noqa: E402
from rampnet.detection_eval import radius_sq_for                               # noqa: E402
for m, d in (('s42', 'a1_e1'), ('s1', 'a1s1_e1'), ('s2', 'a1s2_e1')):
    for c in ('annapolis', 'clovis', 'gainesville', 'morgantown', 'paterson', 'laurens_gsv', 'bend'):
        for q in read_cache(D + d + f'/{c}.json')[0]:
            S.setdefault(('GSV true positives >=.30', m), []).extend(x[2] for x in label_peaks(q['preds'], q['gt'], radius_sq_for()) if x[3] == 'tp' and x[2] >= .3)
for k, v in sorted(S.items()):
    v = np.array(v); v = v[v >= .3]
    print(f'{k[0]:26s} {k[1]:4s} n={len(v):5d} quartiles {np.round(np.percentile(v, [10, 25, 50, 75]), 2)}  share .30-.55 {np.mean(v < .55):.2f}')
