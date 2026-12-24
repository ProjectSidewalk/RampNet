#!/usr/bin/env python
"""The pre-registered read of the openrig run (docs/openrig/preregistration.md).

    python scripts/openrig/analyse.py --scores <dir with T_s42/, C_s42/, ...> [--pairs T_s42:C_s42,...]

Per seed pair, from operating_point_curve caches: maximum F1 over thresholds (threshold-free), recall at
the precision the control has at 0.30, F1 at 0.30. Mean over the pairs; interval = paired pano
bootstrap (2,000 draws, seed 82), panos resampled within split, the same draw for every checkpoint.
"""
import argparse, json, os, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
sys.path[:0] = [ROOT, os.path.join(ROOT, 'scripts/analysis')]
from operating_point_curve import read_cache                                    # noqa: E402
from rampnet.detection_eval import radius_sq_for, score_pano                    # noqa: E402

POOLS = {'open-rig 3 (PRIMARY)': ['laurens_mapillary', 'bayonne', 'juneau'],
         'laurens_mapillary': ['laurens_mapillary'], 'bayonne': ['bayonne'], 'juneau': ['juneau'],
         'GSV US pool': ['annapolis', 'bend', 'clovis', 'gainesville', 'laurens_gsv', 'morgantown', 'paterson'],
         'richmond': ['richmond'], 'manual_gold': ['manual_gold'], 'budapest (low confidence)': ['budapest_district5']}
TH = np.round(np.arange(0.05, 0.951, 0.01), 2)
T30 = int(np.argmin(abs(TH - .30)))
R2 = radius_sq_for()


def counts(path, memo={}):
    """(pano, threshold, [tp, fp, gt]) via the shared scorer at each threshold."""
    if path not in memo:
        d = read_cache(path); d = d['panos'] if isinstance(d, dict) else d[0]
        out = np.zeros((len(d), len(TH), 3)); ids = []
        for i, p in enumerate(d):
            ids.append(p['pano']); last, s = None, None
            for k, t in enumerate(TH):
                q = [x for x in p['preds'] if x[2] >= t]
                if len(q) != last:
                    s, last = score_pano(q, p['gt'], R2), len(q)
                out[i, k] = s.tp, s.fp, s.n_gt
        o = np.argsort(ids); memo[path] = (np.array(ids)[o], out[o])
    return memo[path]


def stats(x):
    """x: (..., threshold, 3) summed counts -> max F1, F1@.30, precision curve, recall curve."""
    p = x[..., 0] / np.maximum(x[..., 0] + x[..., 1], 1); r = x[..., 0] / np.maximum(x[..., 2], 1)
    f = 2 * p * r / np.maximum(p + r, 1e-9)
    return f.max(-1), f[..., T30], p, r


def recall_at(p, r, target):
    """Highest recall over thresholds whose precision is at least target (row-wise)."""
    return np.where(p >= target[..., None], r, 0).max(-1)


def contrast(scores, pairs, splits, draws=2000):
    rng = np.random.default_rng(82); tot = {}
    W = {}
    for a, b in pairs:
        S = {}
        for m in (a, b):
            pt, bt = 0, 0
            for s in splits:
                ids, c = counts(os.path.join(scores, m, s + '.json'))
                if s not in W:
                    W[s] = (ids, rng.multinomial(len(c), np.ones(len(c)) / len(c), draws))
                assert (W[s][0] == ids).all(), f'{m} {s}: different panos'
                pt = pt + c.sum(0); bt = bt + np.einsum('bi,ikc->bkc', W[s][1].astype(float), c)
            S[m] = np.concatenate([pt[None], bt])
        A, B = stats(S[a]), stats(S[b]); tgt = B[2][:, T30]
        tot[a, b] = np.stack([A[0] - B[0], recall_at(A[2], A[3], tgt) - recall_at(B[2], B[3], tgt), A[1] - B[1],
                              A[2][:, T30] - B[2][:, T30], A[3][:, T30] - B[3][:, T30]])
    m = np.mean(list(tot.values()), 0)
    return {n: {'mean': float(m[j, 0]), 'ci': [float(v) for v in np.percentile(m[j, 1:], [2.5, 97.5])], 'boot_sd': float(m[j, 1:].std()),
                'per_pair': [round(float(v[j, 0]), 4) for v in tot.values()]}
            for j, n in enumerate(('max F1', 'recall at control precision', 'F1@.30', 'P@.30', 'R@.30'))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scores', required=True)
    ap.add_argument('--pairs', default='T_s42:C_s42,T_s1:C_s1,T_s2:C_s2'); ap.add_argument('--json')
    a = ap.parse_args()
    pairs = [tuple(p.split(':')) for p in a.pairs.split(',')]
    out = {}
    for n, sp in POOLS.items():
        if not all(os.path.exists(os.path.join(a.scores, m, s + '.json')) for p in pairs for m in p for s in sp):
            print(n, ': caches missing'); continue
        out[n] = contrast(a.scores, pairs, sp)
        print(n)
        for k, v in out[n].items():
            print(f"   {k:28s} {v['mean']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]  sd {v['boot_sd']:.4f}  per pair {v['per_pair']}")
    if a.json:
        json.dump(out, open(a.json, 'w'), indent=1)
    P = out.get('open-rig 3 (PRIMARY)'); G, M = out.get('GSV US pool'), out.get('manual_gold')
    if P and G and M:
        f = P['max F1']
        ok = {'primary: mean max-F1 gain >= .015': f['mean'] >= .015, 'primary: interval above 0': f['ci'][0] > 0,
              'primary: all seeds positive': min(f['per_pair']) > 0,
              'recall at control precision, interval above 0': P['recall at control precision']['ci'][0] > 0,
              'gate: GSV US max F1 mean >= -.010': G['max F1']['mean'] >= -.010,
              'gate: manual_gold max F1 mean >= -.010': M['max F1']['mean'] >= -.010}
        for k, v in ok.items():
            print(('PASS ' if v else 'FAIL ') + k)
        print('VERDICT:', 'ADOPT-CANDIDATE' if all(ok.values()) else 'NOT ADOPTED')


if __name__ == '__main__':
    main()
