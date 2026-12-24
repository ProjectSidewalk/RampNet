#!/usr/bin/env python
"""Exploratory, no training: can a threshold rule recover open-rig recall? From committed caches only.

For the released model (analysis_out/op_cache) and each one-epoch DINOv3 seed: fixed 0.30, the
threshold sao_paulo picks, and leave-one-open-rig-out thresholds (the split's own GT is never used to
pick its own threshold). Intervals: paired pano bootstrap, 2,000 draws, seed 82, pooled over splits.
Every number here re-reads benchmark splits that have been read many times: exploratory, no decision.
"""
import json, os, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'scripts/analysis'))
from operating_point_curve import read_cache                                    # noqa: E402
from rampnet.detection_eval import radius_sq_for, score_pano                    # noqa: E402

OPEN = ['laurens_mapillary', 'bayonne', 'juneau']
TH = np.round(np.arange(0.06, 0.901, 0.02), 2)
R2 = radius_sq_for()
D = os.path.join(ROOT, 'docs/data/dinov3_107/caches')
RUNS = {'released': os.path.join(ROOT, 'analysis_out/op_cache'), 'dino s42': f'{D}/a1_e1',
        'dino s1': f'{D}/a1s1_e1', 'dino s2': f'{D}/a1s2_e1'}


def counts(panos):
    """(n_pano, n_th, 3): tp, fp, n_gt with the shared scorer."""
    out = np.zeros((len(panos), len(TH), 4))
    for i, p in enumerate(panos):
        for k, t in enumerate(TH):
            s = score_pano([q for q in p['preds'] if q[2] >= t], p['gt'], R2)
            out[i, k] = [s.tp, s.fp, s.tp_recall if hasattr(s, 'tp_recall') else s.tp, s.n_gt_recall if hasattr(s, 'n_gt_recall') else s.n_gt]
    return out


def prf(c):
    c = c.sum(0); p = c[..., 0] / np.maximum(c[..., 0] + c[..., 1], 1); r = c[..., 2] / np.maximum(c[..., 3], 1)
    return p, r, 2 * p * r / np.maximum(p + r, 1e-9)


def at(t):
    return int(np.argmin(abs(TH - t)))


def main():
    C = {}
    for run, d in RUNS.items():
        for s in OPEN + ['sao_paulo']:
            c = read_cache(os.path.join(d, f'{s}.json'))
            C[run, s] = counts(c['panos'] if isinstance(c, dict) else c[0])
    rng = np.random.default_rng(82); N = {s: len(C['released', s]) for s in OPEN}
    W = {s: rng.multinomial(N[s], np.ones(N[s]) / N[s], 2000) for s in OPEN}

    def pooled(run, k):
        return np.concatenate([C[run, s][:, k[s]] for s in OPEN])

    def boot(run, k):
        x = sum(np.einsum('bi,ic->bc', W[s], C[run, s][:, k[s]]) for s in OPEN)
        p = x[:, 0] / (x[:, 0] + x[:, 1]); r = x[:, 2] / x[:, 3]
        return p, r, 2 * p * r / (p + r)
    base = {s: at(.30) for s in OPEN}; b0 = boot('released', base)
    for run in RUNS:
        sp = int(np.argmax(prf(C[run, 'sao_paulo'])[2]))
        loo = {s: int(np.argmax(prf(np.concatenate([C[run, o] for o in OPEN if o != s]))[2])) for s in OPEN}
        for name, k in (('0.30', base), (f'sao_paulo {TH[sp]:.2f}', {s: sp for s in OPEN}),
                        ('leave-one-rig-out ' + '/'.join(f'{TH[loo[s]]:.2f}' for s in OPEN), loo)):
            p, r, f = prf(pooled(run, k)); b = boot(run, k)
            ci = [np.percentile(b[j] - b0[j], [2.5, 97.5]) for j in range(3)]
            print(f'{run:9s} {name:36s} P {p:.3f} R {r:.3f} F1 {f:.3f}   vs released@.30: '
                  + ' '.join(f'd{n} {x:+.3f} [{c[0]:+.3f},{c[1]:+.3f}]' for n, x, c in
                             zip('PRF', [v.mean() for v in (b[0] - b0[0], b[1] - b0[1], b[2] - b0[2])], ci)))


if __name__ == '__main__':
    main()
