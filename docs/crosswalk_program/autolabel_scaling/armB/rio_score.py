"""Arm B held-out check on 400 Rio Linda panos not used in training (fetch_rio_eval.py): per model and
threshold, how many sendable detections (rig mask 49 deg, range gate 5.625 deg) land in the Pilot One
roof-rack zone (x 0.45-0.55, y 0.54-0.60, the kept spots) and how many land elsewhere. "Elsewhere" is not
judged: it holds real crosswalks as well as false alarms, so it is a guard against arm B going silent,
not a precision number.

    python rio_score.py <preds_root> <split> <label[@t,t...]> ...
"""
import json, sys
RIG_Y, GATE_Y = 0.5 + 49 / 180, 0.5 + 5.625 / 180
root, split = sys.argv[1], sys.argv[2]
def zone(x, y):
    return 0.45 <= x <= 0.55 and 0.54 <= y <= 0.60
for spec in sys.argv[3:]:
    lab, _, ts = spec.partition('@')
    ts = [float(t) for t in ts.split(',')] if ts else [0.23]
    recs = [json.loads(l) for l in open(f'{root}/{lab}/{split}.jsonl')]
    for t in ts:
        z_det = z_pano = other = other_pano = 0
        for r in recs:
            d = [(x, y) for x, y, c in r['preds'] if c >= t and GATE_Y <= y <= RIG_Y]
            zz = [p for p in d if zone(*p)]
            z_det += len(zz); z_pano += bool(zz)
            other += len(d) - len(zz); other_pano += len(d) > len(zz)
        print(f'{lab:22s} t={t:.2f}  rig-zone: {z_det:4d} dets on {z_pano:3d}/{len(recs)} panos | '
              f'elsewhere: {other:4d} dets on {other_pano:3d} panos')
