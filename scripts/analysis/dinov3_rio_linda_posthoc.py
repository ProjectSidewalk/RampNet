#!/usr/bin/env python
"""POST HOC, not in the plan: DINOv3 against the three retrained V2 models on Rio Linda, and hit/false counts.

    python scripts/analysis/dinov3_rio_linda_posthoc.py <caches dir>
"""
import sys
import numpy as np
import dinov3_rio_linda as d

rec, ver, _ = d.bundle(); ids = [p for p in sorted(ver) if ver[p]['group'] != 'top']; g = d.ground_truth(rec, ver)
C = {m: d.Curve([(q[p]['preds'], *g[p]) for p in ids]) for m in ['released', *d.DINO, *d.V2]
     for q in [d.load(f'{sys.argv[1]}/{m}/rio_linda.json')]}
W = np.vstack([np.ones(len(ids)), d.boot(['a'] * len(ids))]); ref = np.array([C['released'].summary(w)[0] for w in W])
S = {m: np.array([c.summary(w, r) for w, r in zip(W, ref)]) for m, c in C.items()}
v = np.mean([S[m] for m in d.V2], 0)
for lab, x in (('seed 1', S['dino_s1']), ('DINOv3 mean', np.mean([S[m] for m in d.DINO], 0))):
    print(f'{lab} minus V2 retrain mean:', '  '.join(f'{n} {z[0]:+.3f} {d.ci(z[1:])}' for n, z in zip(d.NAMES, (x - v).T)))
for m, c in C.items():
    k = c.c >= d.T; print(m, 'at 0.30: found', int(c.t[k].sum()), 'of', int(c.ng.sum()), ' false', int((c.t[k] == 0).sum()))
