#!/usr/bin/env python
"""Can Stage 1's crop model turn an inventory bearing into a pixel label on open imagery?

Reads crop_place.py's output. For every strip: the crop model's best peak that is range-consistent
with the inventory distance (|ln(d_peak/d_inv)| <= --tol, with the rig's fitted camera height). The
same test on the null strips, whose `distance` is borrowed from a real strip of the same pano, gives
the false-hit rate n; the real strips give t. If a ramp is truly in view with probability v,
t = v*h + (1-v)*n, so the precision of a hit is at least (t - n)/t (n charged to every strip).

Split by what the panorama ensemble says at the placed point (within 0.022 of a pano width):
  strong >= 0.30   weak 0.10-0.30   silent < 0.10
because only weak and silent labels teach the detector a ramp it does not already report.
"""
import argparse, collections, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harvest_geo as G                                                        # noqa: E402
from label_study import load                                                   # noqa: E402

R = 0.022


def rig_of(p):
    s = p['rig'].split('|')
    return s[1] if len(s) > 1 and s[1] else s[0]


def fit_heights(P, C, K, lo=1.6, hi=4.5):
    """Effective camera height per (creator, rig): the median of d_inv * tan(dip) over strips whose
    placed point the panorama ensemble also reports at >= 0.5. Under 20 of them: the pooled rig value."""
    by, rig = collections.defaultdict(list), collections.defaultdict(list)
    for i, r in C.items():
        if i not in K:
            continue
        e = np.array([q for q in K[i]['ens'] if q[2] >= .5]).reshape(-1, 3)
        for s, pk in zip(r['strips'], r['peaks']):
            if s[3] != 1 or not pk or not len(e):
                continue
            # the peak nearest the inventory bearing among those >= 0.5
            best = [q for q in pk if q[2] >= .5]
            if not best:
                continue
            q = min(best, key=lambda q: abs(((q[0] - .5) * 360 + P[i]['h'] - s[0] + 180) % 360 - 180))
            if near(e, q) is None or q[1] <= .52:
                continue
            h = s[1] * np.tan(np.radians((q[1] - .5) * 180))
            if lo <= h <= hi:
                by[P[i]['creator'], rig_of(P[i])].append(h); rig[rig_of(P[i])].append(h)
    out = {}
    for p in P.values():
        k = (p['creator'], rig_of(p))
        v = by.get(k, []) if len(by.get(k, [])) >= 20 else rig.get(rig_of(p), [])
        out[k] = float(np.median(v)) if len(v) >= 20 else G.H
    return out


def near(e, q, r=R):
    """Max confidence among e within r of q in the scorer's metric, or None."""
    if not len(e):
        return None
    dx = np.abs(e[:, 0] - q[0]); dx = np.minimum(dx, 1 - dx)
    ok = np.hypot(dx, (e[:, 1] - q[1]) / 2) <= r
    return float(e[ok, 2].max()) if ok.any() else None


def place(p, s, pk, h, tol, conf):
    """The accepted placement of strip s, or None: best-confidence peak >= conf whose flat-ground
    range agrees with the inventory distance."""
    ok = []
    for q in pk:
        dip = np.radians((q[1] - .5) * 180)
        if q[2] >= conf and dip > .02 and abs(np.log(h / np.tan(dip) / s[1])) <= tol:
            ok.append(q)
    return max(ok, key=lambda q: q[2]) if ok else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--crops', required=True); ap.add_argument('--peaks', required=True); ap.add_argument('--panos', required=True)
    ap.add_argument('--by', default='all', choices=['all', 'area', 'rig']); ap.add_argument('--rmax', type=float, default=15.)
    a = ap.parse_args()
    P, K = load(a.peaks, a.panos)
    C = {}
    for f in glob.glob(os.path.join(a.crops, 'crop_*.jsonl')):
        for l in open(f):
            r = json.loads(l); C[r['id']] = r
    C = {i: r for i, r in C.items() if i in K}
    Hh = fit_heights(P, C, K)
    print(len(C), 'panos; fitted heights', {k[1] + ':' + k[0][-4:]: round(v, 2) for k, v in sorted(Hh.items())}, '\n')
    for tol in (9., .5, .3):
        for conf in (.2, .4, .6, .8):
            T = collections.defaultdict(lambda: np.zeros((2, 4)))
            for i, r in C.items():
                p = P[i]; e = np.array(K[i]['ens']).reshape(-1, 3); h = Hh[p['creator'], rig_of(p)]
                key = {'all': 'all', 'area': p['area'], 'rig': rig_of(p)}[a.by]
                for s, pk in zip(r['strips'], r['peaks']):
                    if s[1] > a.rmax:
                        continue
                    k = 1 - s[3]; T[key][k, 3] += 1
                    q = place(p, s, pk, h, tol, conf)
                    if q is None:
                        continue
                    c = near(e, q) or 0
                    T[key][k, 0 if c >= .3 else 1 if c >= .1 else 2] += 1
            for key, t in sorted(T.items()):
                r = t / np.maximum(t[:, 3:], 1)
                pr = lambda j: max(0, (r[0, j] - r[1, j]) / max(r[0, j], 1e-9))        # noqa: E731
                print(f'tol {tol:3.1f} conf {conf} {key:22s} strips {int(t[0,3]):6d}  ' + '  '.join(
                    f'{n}: n={int(t[0,j]):5d} {r[0,j]:.3f} vs {r[1,j]:.3f} prec>={pr(j):.2f}' for j, n in enumerate(('strong', 'weak', 'silent'))))


if __name__ == '__main__':
    main()
