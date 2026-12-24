#!/usr/bin/env python
"""Which tilt convention explains the harvest, and does the detector itself lose ramps on tilted panos?

Projects each inventory ramp (3-12 m) into the pano with the camera's pitch/roll applied under each
sign convention, and asks how often the ensemble has a peak >= .30 within --deg degrees on the sphere.
Null: the same ring turned by 40-320 degrees. The convention is chosen on half the creators' panos
(even hash) and read on the other half."""
import argparse, json, os, sys, zlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import harvest_geo as G                                                        # noqa: E402
from label_study import load, rings                                            # noqa: E402
from place_study import rig_of                                                 # noqa: E402
from rampnet.stage1_geometry import direction_rfu, gravity_to_rig              # noqa: E402

CONV = {'flat': (0, 0), '+p+r': (1, 1), '+p-r': (1, -1), '-p+r': (-1, 1), '-p-r': (-1, -1)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--work', required=True); ap.add_argument('--deg', type=float, default=10.)
    a = ap.parse_args(); W = a.work
    P, K = load(W + '/peaks', W + '/meta/panos.jsonl'); R = rings(P, G.load_inventories(W + '/inv')[0])
    rng = np.random.default_rng(3); T = {}
    for i, (b, d, q) in R.items():
        p = P[i]; u = (d >= 3) & (d <= 12)
        if i not in K or not u.any() or p['pitch'] is None or p['roll'] is None:
            continue
        e = np.array(K[i]['ens']).reshape(-1, 3); e = e[e[:, 2] >= .3]
        v = direction_rfu((e[:, 0] - .5) * 360, (.5 - e[:, 1]) * 180).reshape(-1, 3)
        t = np.hypot(p['pitch'], p['roll']); band = 0 if t < 3 else 1 if t < 8 else 2 if t < 20 else 3
        h = 3.45 if 'Ladybug' in p['rig'] else 2.63; go = 'GoPro/MAX2' if rig_of(p) in ('GoPro Max', 'MAX2') else 'other'
        fold = zlib.crc32(str(p['creator']).encode()) % 2; el = -np.degrees(np.arctan2(h, d[u])); br = b[u] - p['h']
        off = rng.uniform(40, 320)
        for c, (sp, sr) in CONV.items():
            for null in (0, 1):
                bb, ee = gravity_to_rig(br + null * off, el, sp * p['pitch'], sr * p['roll'])
                g = direction_rfu(bb, ee).reshape(-1, 3)
                hit = ((g @ v.T).max(1) >= np.cos(np.radians(a.deg))).sum() if len(v) else 0
                x = T.setdefault((go, band, fold, c), np.zeros((2, 2))); x[null] += [len(g), hit]
    for go in ('GoPro/MAX2', 'other'):
        for band, bn in enumerate(('0-3', '3-8', '8-20', '20+')):
            for fold in (0, 1):
                r = {c: T.get((go, band, fold, c), np.zeros((2, 2))) for c in CONV}
                print(f'{go:10s} tilt {bn:5s} fold {fold} n={int(r["flat"][0, 0]):5d}  ' + '  '.join(
                    f'{c} {x[0, 1] / max(x[0, 0], 1):.2f}({x[1, 1] / max(x[1, 0], 1):.2f})' for c, x in r.items()))


if __name__ == '__main__':
    main()
