"""Apply PASS_RULE.txt (X1-lite, RampNet #107): klone vs makelab2 caches, tp/fp/fn at 0.30 and 0.55."""
import json, os, sys
REPO = sys.argv[1]; KL = sys.argv[2]
sys.path[:0] = [REPO, os.path.join(REPO, 'scripts', 'analysis')]
import operating_point_curve as opc
R = opc.radius_sq_for()
SPLITS = 'annapolis bend clovis gainesville manual_gold morgantown paterson richmond sao_paulo'.split()
fails, out = 0, {}
for s in (1, 2):
    pooled = {'klone': [], 'makelab2': []}
    for sp in SPLITS:
        k, _ = opc.read_cache(os.path.join(KL, f'rampnet_s{s}_best', f'{sp}.json'))
        m, _ = opc.read_cache(os.path.join(REPO, 'docs/data/seed_variance_51_135', f'rampnet_s{s}', f'{sp}.json'))
        assert sorted(p['pano'] for p in k) == sorted(p['pano'] for p in m), (s, sp, 'pano sets differ')
        pooled['klone'] += k; pooled['makelab2'] += m
        for t in (0.30, 0.55):
            a, b = opc._score_at(k, t, R), opc._score_at(m, t, R)
            ca, cb = (a.tp, a.fp, a.fn), (b.tp, b.fp, b.fn)
            ok = ca == cb; fails += not ok
            print(f's{s} {sp:12s} {t:.2f} klone {ca} makelab2 {cb} {"OK" if ok else "DIFF"}')
    fk, fm = opc._score_at(pooled['klone'], 0.30, R).f1, opc._score_at(pooled['makelab2'], 0.30, R).f1
    print(f's{s} pooled F1@0.30 klone {fk:.6f} makelab2 {fm:.6f} diff {fk - fm:+.6f}')
    out[f's{s}'] = dict(f1_klone=fk, f1_makelab2=fm, diff=fk - fm)
print('VERDICT:', 'PASS' if fails == 0 and all(abs(v['diff']) <= 0.0005 for v in out.values()) else f'FAIL ({fails} of 36 count comparisons differ)')
