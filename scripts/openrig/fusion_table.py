#!/usr/bin/env python
"""Print validator_fusion.json's inferential rows for the released model and each DINOv3 seed copy."""
import json, os, sys
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'); F = 'analysis_out/verifier_258/validator_fusion.json'
for m, d in (('released', R), *((s, os.path.join(sys.argv[1], s)) for s in ('s42', 's1', 's2'))):
    p = os.path.join(d, F)
    if not os.path.exists(p):
        print(m, 'missing'); continue
    j = json.load(open(p)); c = j['fusion']['coef']
    print(f"{m}: coef rampnet {c['logit_rampnet']:.2f} validator {c['logit_validator']:.2f}  deployed threshold {j['fusion']['deployed_threshold']}")
    for k in [*j['pooled'], '=laurens_mapillary', '=bayonne', '=juneau', '=manual_gold']:
        x = j['splits'][k[1:]] if k[0] == '=' else j['pooled'][k]; q = x['deployed']; ci = lambda v: '[' + ', '.join(f'{t:+.3f}' for t in v) + ']'  # noqa: E731
        print(f"  {k:19s} recall at matched precision {x['delta_recall']:+.3f} {ci(x['delta_recall_ci'])}   deployed: dF1 {q['delta_f1']:+.3f} {ci(q['delta_f1_ci'])} dR {q['delta_recall']:+.3f} dP {q['delta_precision']:+.3f}")
