#!/usr/bin/env python
"""How precise would inventory-attested curb-ramp labels be? Measured without ratings, by a null.

For each harvest pano in an inventoried area: match the ensemble's peaks to inventory ramps 3-15 m
away (harvest_geo.match), then do the same against two nulls:
  * rot:  the same inventory ring with the bearings turned by a random 40-320 degrees;
  * swap: the inventory ring of another random pano of the same area with at least one ramp.
For peaks of confidence bin c, with m = the match rate of a true ramp (read off the >=0.7 peaks),
n(c) = the null rate and t(c) = the observed rate:
    share real  p(c) = (t - n) / (m - n)          (clipped to [0, 1])
    precision of a MATCHED peak = p*m / t = 1 - (1 - p) * n / t
"""
import argparse, collections, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harvest_geo as G                                                        # noqa: E402

BINS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.55, 0.7, 1.01]


def load(peaks, panos, drop=()):
    P = {}
    for l in open(panos):
        r = json.loads(l)
        if r['id'] not in drop:
            P[r['id']] = r
    K = {}
    for f in sorted(glob.glob(os.path.join(peaks, 'peaks_*.jsonl'))):
        for l in open(f):
            try:
                r = json.loads(l)
            except ValueError:
                continue
            K[r['id']] = r
    return P, K


def rings(P, inv, rmax=30.0):
    from scipy.spatial import cKDTree
    out = {}
    for area, pts in inv.items():
        ps = [p for p in P.values() if p['area'] == area]
        if not ps or not len(pts):
            continue
        la = float(np.mean([p['lat'] for p in ps])); s = np.array([G.m_lng(la), G.M_LAT])
        T = cKDTree(pts * s)
        for p, q in zip(ps, T.query_ball_point(np.array([[p['lng'], p['lat']] for p in ps]) * s, rmax)):
            q = np.array(q, int)
            b, d = G.to_polar(p, pts[q]) if len(q) else (np.zeros(0), np.zeros(0))
            out[p['id']] = (b, d, q)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--peaks', required=True); ap.add_argument('--panos', required=True)
    ap.add_argument('--inv', required=True)
    ap.add_argument('--gate', type=float, default=2.0)
    ap.add_argument('--rmin', type=float, default=3.0); ap.add_argument('--rmax', type=float, default=15.0)
    ap.add_argument('--by', default='area', choices=['area', 'rig', 'all'])
    a = ap.parse_args()
    P, K = load(a.peaks, a.panos)
    yes, _ = G.load_inventories(a.inv)
    R = rings(P, yes)
    rng = np.random.default_rng(1223)
    byarea = collections.defaultdict(list)
    for i, (b, d, q) in R.items():
        if len(b):
            byarea[P[i]['area']].append(i)
    hit = collections.defaultdict(lambda: np.zeros((3, len(BINS) - 1)))
    tot = collections.defaultdict(lambda: np.zeros(len(BINS) - 1))
    res = collections.defaultdict(list); ninv = collections.Counter(); minv = collections.Counter()
    for i, (b, d, q) in R.items():
        if i not in K or not len(K[i]['ens']):
            continue
        p = P[i]; pk = np.array(K[i]['ens']); bp, dp = G.xy_to_polar(p['h'], pk[:, :2])
        ok = (dp >= a.rmin) & (dp <= a.rmax); pk, bp, dp = pk[ok], bp[ok], dp[ok]
        key = {'area': p['area'], 'rig': p['rig'].split('|')[1] if '|' in p['rig'] else p['rig'], 'all': 'all'}[a.by]
        k = np.digitize(np.minimum(pk[:, 2], 1.0), BINS) - 1
        np.add.at(tot[key], k, 1)
        for v in range(3):
            if v == 0:
                bb, dd = b, d
            elif v == 1:
                bb, dd = (b + rng.uniform(40, 320)) % 360, d
            else:
                o = R[byarea[p['area']][rng.integers(len(byarea[p['area']]))]]
                bb, dd = o[0], o[1]
            use = dd <= a.rmax + 6
            for ii, jj, c in G.match(bb[use], dd[use], bp, dp, a.gate):
                hit[key][v, k[jj]] += 1
                if v == 0 and pk[jj, 2] >= .5:
                    db = (bp[jj] - bb[use][ii] + 180) % 360 - 180
                    res[key].append((dd[use][ii] * np.sin(np.radians(db)), dp[jj] - dd[use][ii]))
        ninv[key] += int(((d >= a.rmin) & (d <= a.rmax)).sum())
    print('bins', BINS)
    for key in sorted(tot):
        t = hit[key] / np.maximum(tot[key], 1)
        n = np.maximum(t[1], t[2]); m = t[0, -1]
        real = np.clip((t[0] - n) / max(m - n[-1], 1e-6), 0, 1)
        prec = np.where(t[0] > 0, 1 - (1 - real) * n / np.maximum(t[0], 1e-9), 0)
        f = lambda v: ' '.join(f'{x:6.2f}' for x in v)                         # noqa: E731
        print(f'\n{key}: inventory ramps {ninv[key]}\n  peaks     ' + ' '.join(f'{int(x):6d}' for x in tot[key]) +
              '\n  matched   ' + ' '.join(f'{int(x):6d}' for x in hit[key][0]) +
              f'\n  rate      {f(t[0])}\n  null rot  {f(t[1])}\n  null swap {f(t[2])}\n  real      {f(real)}\n  prec|match {f(prec)}')
        if res[key]:
            r = np.array(res[key]); print('  residual lateral med/MAD, range med/MAD:', np.round([np.median(r[:, 0]), np.median(abs(r[:, 0] - np.median(r[:, 0]))), np.median(r[:, 1]), np.median(abs(r[:, 1] - np.median(r[:, 1])))], 2))


if __name__ == '__main__':
    main()
