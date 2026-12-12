"""Arm A: Seattle val/test pixel P/R/F1 (score_274's matching) for s4 seeds vs yaw seeds, at each model's val-F1
threshold and at the s4 seeds' recorded thresholds. Run from the RampNet checkout on klone:
python pixel_score.py <root> <label=predsdir> ..."""
import sys
sys.path.insert(0, 'scripts/analysis/stage1_crosswalk_sdot_274')
import score_274 as S
root = sys.argv[1]
anns = {s: S.load_split(root, s) for s in ('val', 'test')}
for spec in sys.argv[2:]:
    lab, d = spec.split('=')
    cls = {}
    for s in ('val', 'test'):
        pr = S.load_preds(d, lab, s, anns[s])
        cls[s] = [(anns[s][p], S.classify_pano(pr[p], anns[s][p])) for p in anns[s]]
    t, _ = S.pick_threshold(cls['val'])
    out = []
    for tt in sorted({t, 0.23}):
        m = S.metrics_from(S.counts_at(cls['test'], tt))
        out.append(f"t={tt:.2f} P {m['precision']:.3f} R {m['recall']:.3f} F1 {m['f1']:.3f} (tp {m['tp']} fp {m['fp']} gt {m['n_gt']})")
    print(f"{lab:22s} val-F1 t={t:.2f} | " + ' | '.join(out))
