"""Arm B guard 1 and the recall-matched thresholds (s6 pre-registration rules, docs/crosswalk_followups_285.md A4):
each arm B seed's threshold = the highest grid threshold whose val recall >= the paired s4 seed's val recall at
its adopted threshold (0.23, 0.30, 0.13) -- score_274.recall_matched_threshold on the same sweep rows score writes.
Then test P/R/F1 at that threshold. Run from the RampNet checkout on klone:
    python guard1.py <root> <s4 preds root for seed1> <s4 seeds preds root> <armb preds root> <out.json>
"""
import json, sys
sys.path.insert(0, 'scripts/analysis/stage1_crosswalk_sdot_274')
import score_274 as S
root, p_s4, p_seeds, p_armb, out = sys.argv[1:6]
anns = {s: S.load_split(root, s) for s in ('val', 'test')}
pairs = [('crosswalk_s4', p_s4, 0.23, 'crosswalk_armb'), ('crosswalk_s4_seed2', p_seeds, 0.30, 'crosswalk_armb_seed2'),
         ('crosswalk_s4_seed3', p_seeds, 0.13, 'crosswalk_armb_seed3')]
def cls(lab, d, s):
    pr = S.load_preds(d, lab, s, anns[s])
    return [(anns[s][p], S.classify_pano(pr[p], anns[s][p])) for p in anns[s]]
def sweep_rows(lab, d):
    v = cls(lab, d, 'val')
    return [{'model': lab, 'split': 'val', 'threshold': str(t), 'f1': str(m['f1']), 'recall': str(m['recall'])}
            for t in S.GRID for m in [S.metrics_from(S.counts_at(v, t))]]
res = {}
for b, bd, bt, n in pairs:
    t = S.recall_matched_threshold(sweep_rows(b, bd) + sweep_rows(n, p_armb), b, n, base_threshold=bt)
    for lab, d, tt in ((b, bd, bt), (n, p_armb, t)):
        m = S.metrics_from(S.counts_at(cls(lab, d, 'test'), tt))
        res[lab] = {'threshold': tt, **{k: m[k] for k in ('precision', 'recall', 'f1', 'tp', 'fp', 'n_gt')}}
        print(f"{lab:22s} t={tt:.2f} test P {m['precision']:.3f} R {m['recall']:.3f} F1 {m['f1']:.3f}")
for fam in ('crosswalk_s4', 'crosswalk_armb'):
    ks = [k for k in res if k.startswith(fam)]
    res[fam + '_mean_f1'] = sum(res[k]['f1'] for k in ks) / len(ks)
    print(fam, 'mean test F1', round(res[fam + '_mean_f1'], 4))
json.dump(res, open(out, 'w'), indent=1)
