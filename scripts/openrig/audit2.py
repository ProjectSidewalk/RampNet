#!/usr/bin/env python
"""The label audit, redone with tilt-corrected strips and a two-sided position gate (supersedes
place_study.py and rescue_study.py, whose flat projection mis-aimed on leaning rigs).

A placement counts when the crop model's peak lands within --gate sigmas of the inventory point on the
ground (harvest_geo.cost: 1.5 m across the ray, 1 m + 15% along it), using gravity-frame rays and the
rig's fitted height. Null strips get the identical gate around their own bearing and borrowed distance.
Quiet = the panorama ensemble has nothing >= .10 anywhere in the strip.
    precision of a hit >= 1 - null rate / inventory rate   (null charged to every strip)
"""
import argparse, collections, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harvest_geo as G                                                        # noqa: E402
from label_study import load                                                   # noqa: E402
from place_study import near, rig_of                                           # noqa: E402


def load_crops(d, K):
    C = {}
    for f in glob.glob(os.path.join(d, 'crop_*.jsonl')):
        for l in open(f):
            r = json.loads(l)
            if r['id'] in K:
                C[r['id']] = r
    return C


def heights(P, C, K):
    """Per rig class: median d_inv * tan(depression) over confident placements at strong peaks, near-axis."""
    v = collections.defaultdict(list)
    for i, r in C.items():
        e = np.array(K[i]['ens']).reshape(-1, 3)
        for s, pk in zip(r['strips'], r['peaks']):
            q = max(pk, key=lambda q: q[2]) if pk else None
            if s[3] and q and q[2] >= .5 and q[4] > 3 and abs((q[3] - s[0] + 180) % 360 - 180) < 8 and (near(e, q) or 0) >= .5:
                h = s[1] * np.tan(np.radians(q[4]))
                if 1.5 < h < 4.8:
                    v[rig_of(P[i])].append(h)
    return {k: float(np.median(x)) if len(x) >= 20 else G.H for k, x in collections.defaultdict(list, v).items()}


def hit(s, pk, h, gate, conf):
    """(peak, cost) of the most confident placement inside the gate, or None."""
    ok = []
    for q in pk:
        if q[2] < conf or q[4] <= 2:
            continue
        c = G.cost([s[0]], [s[1]], [q[3]], [h / np.tan(np.radians(q[4]))])[0, 0]
        if c <= gate:
            ok.append((q, float(c)))
    return max(ok, key=lambda t: t[0][2]) if ok else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--work', required=True); ap.add_argument('--crops', default='crops2'); ap.add_argument('--rmax', type=float, default=15.)
    a = ap.parse_args(); W = a.work
    P, K = load(W + '/peaks', W + '/meta/panos.jsonl'); C = load_crops(f'{W}/{a.crops}', K); H = heights(P, C, K)
    print(len(C), 'panos', {k: round(v, 2) for k, v in H.items()})
    E = {i: np.array(K[i]['ens']).reshape(-1, 3) for i in C}
    rows = []
    for i, r in C.items():
        p, e = P[i], E[i]; t = np.hypot(p['pitch'] or 0, p['roll'] or 0); go = rig_of(p) in ('GoPro Max', 'MAX2')
        from rampnet.stage1_geometry import direction_rfu, gravity_to_rig
        for s, pk in zip(r['strips'], r['peaks']):
            if s[1] > a.rmax:
                continue
            # strong/weak/quiet: the best ensemble peak within 18 degrees (sphere) of the aim point
            b, el = gravity_to_rig(s[0] - p['h'], -np.degrees(np.arctan2(H.get(rig_of(p), G.H), s[1])), -(p['pitch'] or 0.), p['roll'] or 0.)
            v = direction_rfu((e[:, 0] - .5) * 360, (.5 - e[:, 1]) * 180).reshape(-1, 3)
            m = v @ direction_rfu(b, el) >= np.cos(np.radians(18)) if len(e) else np.zeros(0, bool)
            top = e[m, 2].max() if m.any() else 0.
            rows.append((s[3], go, t, top, s, pk, H.get(rig_of(p), G.H), i))
    k = np.array([r[0] for r in rows]); go = np.array([r[1] for r in rows]); t = np.array([r[2] for r in rows]); top = np.array([r[3] for r in rows])
    print('ensemble state near the aim point, inventory strips:', {n: round(float(x.mean()), 3) for n, x in (
        ('strong', top[k == 1] >= .3), ('weak', (top[k == 1] < .3) & (top[k == 1] >= .1)), ('quiet', top[k == 1] < .1))})
    for name, sel in (('quiet, all', top < .1), ('quiet, GoPro/MAX2', (top < .1) & go), ('quiet, GoPro/MAX2 tilt<8', (top < .1) & go & (t < 8)),
                      ('weak, all', (top >= .1) & (top < .3)), ('strong, all', top >= .3)):
        idx = np.where(sel)[0]
        for gate in (2., 1.2):
            for conf in (.4, .6, .8):
                h = np.array([hit(rows[j][4], rows[j][5], rows[j][6], gate, conf) is not None for j in idx]); kk = k[idx]
                a1, a0 = h[kk == 1], h[kk == 0]; x, y = a1.mean(), a0.mean()
                se = np.hypot(np.sqrt(x * (1 - x) / len(a1)), np.sqrt(y * (1 - y) / len(a0)))
                print(f'{name:25s} gate {gate} conf {conf}: inventory {int(a1.sum()):5d}/{len(a1)} = {x:.3f}   null {y:.3f} (n={len(a0)})   excess {x - y:+.3f}+-{se:.3f}   precision >= {max(0, 1 - y / max(x, 1e-9)):.2f}')
    # The label rule: what the ensemble says AT the placed point, as a share of every strip of that kind
    for name, sel in (('all rigs', np.ones(len(k), bool)), ('GoPro/MAX2', go), ('GoPro/MAX2 tilt>=8', go & (t >= 8))):
        for gate, conf in ((2., .4), (1.2, .6)):
            c = {}
            for j in np.where(sel)[0]:
                q = hit(rows[j][4], rows[j][5], rows[j][6], gate, conf); x = c.setdefault(int(k[j]), collections.Counter()); x['n'] += 1
                if q:
                    v = near(E[rows[j][7]], q[0]) or 0; x['strong' if v >= .3 else 'weak' if v >= .1 else 'silent'] += 1
            for w in ('strong', 'weak', 'silent'):
                x, y = c[1][w] / c[1]['n'], c[0][w] / c[0]['n']
                print(f"{name:18s} gate {gate} conf {conf} {w:6s}: inventory {c[1][w]:5d}/{c[1]['n']} = {x:.3f}   null {y:.3f} (n={c[0]['n']})   precision >= {max(0, 1 - y / max(x, 1e-9)):.2f}")
    # New information per student on tilt-corrected strips: attested = placement the ensemble reports >= .30
    for m in ('s42', 's1', 's2', 'rel'):
        v = []
        for j in np.where((k == 1) & (top >= .3))[0]:
            q = hit(rows[j][4], rows[j][5], rows[j][6], 2., .4)
            if q and (near(E[rows[j][7]], q[0]) or 0) >= .3 and m in K[rows[j][7]]:
                v.append(near(np.array(K[rows[j][7]][m]).reshape(-1, 3), q[0]) or 0)
        if v:
            print(f'{m}: attested {len(v)}, below .30: {np.sum(np.array(v) < .3)} ({np.mean(np.array(v) < .3):.1%}), below .05: {np.sum(np.array(v) < .05)}')


if __name__ == '__main__':
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
    main()
