#!/usr/bin/env python
"""Seed 1 DINOv3 against the released RampNet on Rio Linda; the plan is docs/data/dinov3_rio_linda/PLAN.md.

    python scripts/analysis/dinov3_rio_linda.py --caches <dir with <model>/<split>.json> --stored <dir> [--out x.json]
    python scripts/analysis/dinov3_rio_linda.py --selftest

``--stored`` holds the earlier score caches ``released/`` and ``dino_s1/`` for the gates and the descriptive pool. CPU only.
"""
import argparse, itertools, json, math, os
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SPLIT, R, T, B, SEED = 'rio_linda', 0.022, 0.30, 10000, 107
DINO, V2 = ['dino_s1', 'dino_s2', 'dino_s42'], ['v2_s1', 'v2_s2', 'v2_s3']
OPEN8 = ['laurens_mapillary', 'bayonne', 'juneau', 'budapest_district5', 'annapolis', 'clovis', 'morgantown', 'richmond']
DRIVEWAY = '1444864300380976'
BORDER = [('2437175733372908', 0), ('1670916487228193', 0), ('1408697707119700', 3)]
NAMES = ['P@.30', 'R@.30', 'F1@.30', 'maxF1', 'AP', 'R@equalP']


def dist(a, b):
    dx = abs(a[0] - b[0]) % 1.0
    return math.hypot(min(dx, 1 - dx), (a[1] - b[1]) * 0.5)


def bundle():
    d = f'{REPO}/benchmark/{SPLIT}'
    rec = {r['pano']['panorama_id']: r['detections'] for r in map(json.loads, open(f'{d}/records.jsonl'))}
    return rec, json.load(open(f'{d}/verdicts.json'))['panos'], json.load(open(f'{d}/rolled_curb_causes.json'))['points']


def xy(d):
    return (d['x_normalized'], d['y_normalized']) if 'x_normalized' in d else (d['x'], d['y'])


def rolled_marks(causes):
    return {(c['pano'], c['index']) for c in causes if c['kind'] == 'unsure_missed' and c['cause'] == 'rolled_curb'}


def ground_truth(rec, ver, driveway=None, flips=(), false_marks=()):
    """{pano: (ramps, ignore points)}. driveway: None = as committed, True = counts, False = does not count.

    false_marks: unsure missed marks to stop ignoring, so that a detection there is false.
    """
    out = {}
    for p, e in ver.items():
        gt, ig = [], []
        for i, (d, v) in enumerate(zip(rec[p], e['dets'], strict=True)):
            if (p, i) in flips:
                v = not v
            if p == DRIVEWAY and driveway is not None:
                v = driveway
            if v is True: gt.append(xy(d))
            elif v == 'unsure': ig.append(xy(d))
        for i, m in enumerate(e['missed']):
            if (p, i) in false_marks: continue
            u = bool(m.get('unsure'))
            if p == DRIVEWAY and driveway is not None:
                if not driveway: continue
                u = False
            (ig if u else gt).append((m['x'], m['y']))
        out[p] = gt, ig
    return out


def match(preds, gt, ig):
    """[(conf, 1 = ramp / 0 = false, point)], dropped detections left out."""
    used, out = set(), []
    for p in sorted(preds, key=lambda q: -q[2]):
        d = sorted((dist(p, g), j) for j, g in enumerate(gt) if j not in used)
        if d and d[0][0] < R:
            used.add(d[0][1]); out.append((p[2], 1, p))
        elif not any(dist(p, g) < R for g in ig):
            out.append((p[2], 0, p))
    return out


class Curve:
    def __init__(self, panos):
        """panos: [(preds, gt, ignore)] in a fixed order."""
        z = [(c, t, i) for i, (p, g, u) in enumerate(panos) for c, t, _ in match(p, g, u)]
        z.sort(key=lambda q: -q[0])
        self.c, self.t, self.i = (np.array(a) for a in zip(*z))
        self.ng = np.array([len(g) for _, g, _ in panos])
        self.last = np.append(self.c[:-1] > self.c[1:], True)

    def summary(self, w, ref_p=None):
        x = w[self.i]; tp, n = np.cumsum(x * self.t)[self.last], np.cumsum(x)[self.last]
        P, Rr = tp / np.maximum(n, 1e-9), tp / (w * self.ng).sum()
        k = np.searchsorted(-self.c[self.last], -T, side='right') - 1
        f = 2 * P * Rr / np.maximum(P + Rr, 1e-9); env = np.maximum.accumulate(P[::-1])[::-1]
        ok = np.flatnonzero(P >= (P[k] if ref_p is None else ref_p) - 1e-12)
        return np.array([P[k], Rr[k], f[k], f.max(), (np.diff(np.append(0, Rr)) * env).sum(), Rr[ok[-1]] if len(ok) else 0.])

    def hits(self, th):
        return int(self.t[self.c >= th].sum())


def boot(strata, b=B):
    rng, s = np.random.default_rng(SEED), np.array(strata); W = np.zeros((b, len(s)))
    for v in sorted(set(strata)):
        j = np.flatnonzero(s == v); W[:, j] = rng.multinomial(len(j), np.ones(len(j)) / len(j), b)
    return W


def ci(x):
    return [round(float(v), 4) for v in np.percentile(x, [2.5, 97.5])]


def compare(curves, W, ref='released'):
    """Point values of every model and its difference from the reference with a paired interval.

    dR (R@equalP) is measured against the reference's own recall at 0.30.
    """
    one = np.ones(W.shape[1]); p0 = curves[ref].summary(one); b0 = np.array([curves[ref].summary(w) for w in W])
    p0[5], b0[:, 5] = p0[1], b0[:, 1]
    out = {ref: dict(zip(NAMES, p0.round(4).tolist()))}; D, BD = {}, {}
    for m, c in curves.items():
        if m == ref: continue
        D[m] = c.summary(one, p0[0]) - p0; BD[m] = np.array([c.summary(w, b[0]) for w, b in zip(W, b0)]) - b0
    if all(d in D for d in DINO):
        D['dino_mean'], BD['dino_mean'] = np.mean([D[d] for d in DINO], 0), np.mean([BD[d] for d in DINO], 0)
    for m in D:
        out[m] = {n: [round(float(D[m][j]), 4), *ci(BD[m][:, j])] for j, n in enumerate(NAMES)}
    return out


def outcome(r):
    f, q = r['F1@.30'], r['R@equalP']
    if f[1] > 0 and q[0] > 0: return 'BETTER'
    if f[1] > 0 and q[2] < 0: return 'MIXED'
    if f[2] < 0 or q[2] < 0: return 'WORSE'
    if f[2] < .02: return 'NO USEFUL GAIN'
    return 'UNDECIDED, both points above 0' if f[0] > 0 and q[0] > 0 else 'UNDECIDED, a point at or below 0'


def load(path):
    return {str(p['pano']): p for p in json.load(open(path))['panos']}


def false_kept(stored):
    """Per pano of the 8 scored towns: released false detections at 0.55, and those seed 1 repeats at 0.30."""
    n, k = [], []
    for s in OPEN8:
        a, b = load(f'{stored}/released/{s}.json'), load(f'{stored}/dino_s1/{s}.json')
        for p in sorted(a):
            g = a[p]['gt']['gt_points'], a[p]['gt']['ignore_points']
            F = [z for c, t, z in match(a[p]['preds'], *g) if not t and c >= .55]
            if F:
                D = unmatched(b[p]['preds'], T, g); n.append(len(F)); k.append(sum(any(dist(z, q) < R for z in D) for q in F))
    return np.array(n), np.array(k)


def unmatched(preds, th, g):
    """Detections at th or above that no ramp claims (those by an unsure mark included)."""
    kept = [z for z in preds if z[2] >= th]; hit = {tuple(z) for _, t, z in match(kept, *g) if t}
    return [z for z in kept if tuple(z) not in hit]


def rolled(preds, rec, ver, causes, W, ids, stored=None):
    gt = ground_truth(rec, ver); notes = json.load(open(f'{REPO}/benchmark/{SPLIT}/verdicts.json'))['review_notes']['caveats'][0]
    A = [(p, i) for p in ver for i in range(len(rec[p])) if f'{p}[{i}]' in notes]
    M = sorted(rolled_marks(causes))
    assert len(A) == 20 and all(ver[p]['dets'][i] is False for p, i in A) and len(M) == 15
    pts = [(p, xy(rec[p][i]), 'det') for p, i in A] + [(p, xy(ver[p]['missed'][i]), 'mark') for p, i in M]
    other = [(p, xy(rec[p][i])) for p in ver for i, v in enumerate(ver[p]['dets']) if v is False and (p, i) not in A]
    true = [(p, xy(rec[p][i])) for p in ver for i, v in enumerate(ver[p]['dets']) if v is True]
    pos = {p: k for k, p in enumerate(ids)}; one = np.ones(len(ids)); out = {'n_det': 20, 'n_mark': 15, 'n_true': len(true), 'n_other_false': len(other)}
    curves = {m: Curve([(pr[p]['preds'], *gt[p]) for p in ids]) for m, pr in preds.items()}

    def fire(m, th, points):
        """Per-pano count of points with an unmatched detection at th or above within R."""
        n = np.zeros(len(ids)); mt = {}
        for p, q, *_ in points:
            if p not in mt: mt[p] = unmatched(preds[m][p]['preds'], th, gt[p])
            n[pos[p]] += any(dist(z, q) < R for z in mt[p])
        return n

    want = curves['released'].hits(T); eq = {}
    for m, c in curves.items():
        h = c.c[c.t == 1]; eq[m] = float(h[min(want, len(h)) - 1])
    for name, ths in (('at 0.30', {m: T for m in preds}), ('at 0.55', {m: .55 for m in preds}), ('at equal ramps found', eq)):
        F = {m: fire(m, ths[m], pts) for m in preds}; r = {}
        for m in preds:
            h = [any(dist(z, q) < R and z[2] >= ths[m] for z in preds[m][p]['preds']) for p, q in true]
            r[m] = {'threshold': round(ths[m], 4), 'all35': int(F[m].sum()), 'det20': int(fire(m, ths[m], pts[:20]).sum()),
                    'mark15': int(fire(m, ths[m], pts[20:]).sum()), 'true_dets_fired': int(sum(h)), 'other_false_fired': int(fire(m, ths[m], other).sum()),
                    'false_total': int(((curves[m].t == 0) & (curves[m].c >= ths[m])).sum())}
        for lab, ref in (('s1_minus_released', F['released']), ('s1_minus_v2_mean', np.mean([F[v] for v in V2], 0))):
            d = F['dino_s1'] - ref; r[lab] = [round(float(d @ one), 2), *ci(W @ d)]
        out[name] = r
    a, b = out['at 0.30']['s1_minus_released'], out['at 0.30']['s1_minus_v2_mean']
    c = [0, -1, 0]
    if stored:   # is the loss on the 20 larger than the ordinary loss on the released model's false detections?
        n, k = false_kept(stored); f20 = fire('dino_s1', T, pts[:20]); c20 = np.zeros(len(ids))
        for p, *_ in pts[:20]: c20[pos[p]] += 1
        Wf = boot(['f'] * len(n)); u = (W @ f20) / np.maximum(W @ c20, 1e-9) - (Wf @ k) / (Wf @ n)
        c = [round(float(f20.sum() / 20 - k.sum() / n.sum()), 4), *ci(u)]
        out['kept share: rolled 20 minus other towns false'] = {'rolled': f'{int(f20.sum())}/20', 'towns': f'{k.sum()}/{n.sum()}', 'difference': c}
    out['reading'] = 'FEWER' if a[2] < 0 and b[2] < 0 and c[2] < 0 else 'MORE' if a[1] > 0 and b[1] > 0 else 'no resolved difference'
    return out


def gates(preds, rec, stored, caches):
    new = preds['released']; ok = extra = 0
    for p, ds in rec.items():
        got = [z for z in new[p]['preds']]
        back = [any(abs((z[0] - xy(d)[0] + .5) % 1 - .5) <= 1.01 / 1024 and abs(z[1] - xy(d)[1]) <= 1.01 / 512
                    and abs(z[2] - d['confidence']) <= .01 for z in got) for d in ds]
        ok += sum(back)
        extra += sum(z[2] >= .55 and all(dist(z, xy(d)) >= R / 4 for d in ds) for z in got)
    g = {'reviewed detections back': ok, 'of': sum(map(len, rec.values())), 'extra at 0.55': extra}
    good = ok >= 145 and extra <= 3
    for m in ('released', 'dino_s1'):
        f = []
        for d in (caches, stored):
            c = load(f'{d}/{m}/laurens_mapillary.json')
            f.append(Curve([(c[p]['preds'], c[p]['gt']['gt_points'], c[p]['gt']['ignore_points']) for p in sorted(c)]).summary(np.ones(len(c)))[2])
        g[f'laurens_mapillary F1 {m} (new, stored)'] = [round(float(v), 5) for v in f]; good &= abs(f[0] - f[1]) <= .005
    g['pass'] = bool(good); return g


def run(a):
    rec, ver, causes = bundle(); ids = sorted(ver); models = ['released', *DINO, *V2]
    preds = {m: load(f'{a.caches}/{m}/{SPLIT}.json') for m in models}
    assert all(sorted(p) == ids for p in preds.values())
    res = {'gates': gates(preds, rec, a.stored, a.caches)}
    print(json.dumps(res['gates'], indent=1))
    if not res['gates']['pass']:
        raise SystemExit('GATE FAILED: no DINOv3 number read')
    unb = [p for p in ids if ver[p]['group'] != 'top']; assert len(unb) == 120

    def read(panos, ms, **kw):
        gt = ground_truth(rec, ver, **kw)
        r = compare({m: Curve([(preds[m][p]['preds'], *gt[p]) for p in panos]) for m in ms}, boot(['a'] * len(panos)))
        r['outcome'] = outcome(r['dino_s1']); r['n_panos'], r['n_ramps'] = len(panos), sum(len(gt[p][0]) for p in panos); return r

    # the committed file must give the scorer's own ground truth
    g0 = ground_truth(rec, ver)
    assert all(len(g0[p][0]) == len(preds['released'][p]['gt']['gt_points']) and
               len(g0[p][1]) == len(preds['released'][p]['gt']['ignore_points']) and preds['released'][p]['gt']['fn_confirmed'] for p in ids)
    res['primary: driveway crossing counts'] = read(unb, models, driveway=True)
    res['primary: driveway crossing does not count'] = read(unb, models, driveway=False)
    res['as committed'] = read(unb, models)
    res['all 125, as committed'] = read(ids, models)
    combos = {}
    for d in (True, False):
        for k in range(4):
            for fl, mk in itertools.product(itertools.combinations(BORDER, k), (False, True)):
                r = read(unb, ['released', 'dino_s1'], driveway=d, flips=set(fl), false_marks=rolled_marks(causes) if mk else ())
                combos[f'driveway={d} rolled_marks_false={mk} flips={[f"{p}[{i}]" for p, i in fl]}'] = [r['outcome'], r['dino_s1']['F1@.30'], r['dino_s1']['R@equalP']]
    res['combinations'] = combos
    seen = {v[0] for v in combos.values()} | {res['as committed']['outcome']}
    res['OUTCOME'] = seen.pop() if len(seen) == 1 else f'depends on the open verdicts: {sorted(seen)}; the least favourable governs'
    res['rolled'] = rolled(preds, rec, ver, causes, boot(['a'] * len(ids)), ids, a.stored)
    pool = {m: [] for m in ('released', 'dino_s1')}; st = []
    for s in OPEN8 + [SPLIT]:
        for m in pool:
            c = preds[m] if s == SPLIT else load(f'{a.stored}/{m}/{s}.json')
            keys = unb if s == SPLIT else sorted(c)
            pool[m] += [(c[p]['preds'], c[p]['gt']['gt_points'], c[p]['gt']['ignore_points']) for p in keys]
        st += [s] * len(keys)
    res['descriptive: 9 open towns'] = compare({m: Curve(v) for m, v in pool.items()}, boot(st, 2000))
    txt = json.dumps(res, indent=1); print(txt)
    if a.out: open(a.out, 'w').write(txt + '\n')


def selftest():
    assert abs(dist((.999, .5), (.001, .5)) - .002) < 1e-9
    rec, ver, causes = bundle(); g = ground_truth(rec, ver); ids = sorted(ver)
    assert sum(len(v[0]) for v in g.values()) == 161
    assert sum(len(g[p][0]) for p in ids if ver[p]['group'] != 'top') == 132
    assert sum(len(v[0]) for v in ground_truth(rec, ver, driveway=True).values()) == 163
    assert sum(len(v[0]) for v in ground_truth(rec, ver, flips=set(BORDER)).values()) == 160
    assert sum(len(v[1]) for v in g.values()) - sum(len(v[1]) for v in ground_truth(rec, ver, false_marks=rolled_marks(causes)).values()) == 15
    stored = {p: {'preds': [[*xy(d), d['confidence']] for d in rec[p]]} for p in ids}
    c = Curve([(stored[p]['preds'], *g[p]) for p in ids]); s = c.summary(np.ones(125))
    # the review counts 109 of 161; two false detections also sit within 0.022 of a missed ramp and take it, as in every split
    print('released from the bundle: P %.3f R %.3f' % tuple(s[:2])); assert round(s[1] * 161) == 111
    r = rolled({m: stored for m in ['released', *DINO, *V2]}, rec, ver, causes, boot(['a'] * 125, 100), ids)
    print(r['at 0.55']['released'], r['at 0.55']['s1_minus_released']); assert r['at 0.55']['released']['det20'] >= 18
    print('selftest passed')


if __name__ == '__main__':
    q = argparse.ArgumentParser(); q.add_argument('--caches'); q.add_argument('--stored'); q.add_argument('--out')
    q.add_argument('--selftest', action='store_true'); a = q.parse_args()
    selftest() if a.selftest else run(a)
