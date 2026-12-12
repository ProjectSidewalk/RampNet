"""Arm B (S8_MERGED_PLAN draft 2): candidate rig/stitch negatives from sequence physics, tightened per Neon.

A sendable Crosswalk detection (conf >= 0.23, off the 49-degree rig mask, inside the 5.625-degree range gate) is a
candidate when stored detections (conf >= FLOOR) at the same image position (|dx|, |dy| <= TOL, x seam-wrapped)
appear on >= K panos of its Mapillary sequence (itself included) that together span >= SPAN_M metres (largest
pairwise distance) AND >= TURN_DEG of camera-heading change. Mapillary images keep the compass bearing at the centre
column, so a world object changes image x by the heading change; a part of the vehicle does not.
Candidates are grouped into templates (sequence, x, y rounded to 0.01) for one human check per template.
Usage (labeler repo root, PYTHONPATH=.): python mine_rig_static.py <run_dir> <out.csv> [excluded_sequences.txt]
"""
import collections, csv, json, math, sys
from detectors import on_camera_rig, beyond_range_gate
from detectors.registry import detections_of_type

TOL, K, SPAN_M, TURN_DEG, OP, FLOOR, GATE = 0.005, 8, 100.0, 30.0, 0.23, 0.10, 5.625
run, out = sys.argv[1], sys.argv[2]
excl = set(open(sys.argv[3]).read().split()) if len(sys.argv) > 3 else set()

def dist_m(a, b):
    return math.hypot((a[0] - b[0]) * 111320 * math.cos(math.radians(a[1])), (a[1] - b[1]) * 110540)

def wrapdx(a, b):
    d = abs(a - b); return min(d, 1 - d)

def turn_span(hs):
    """Smallest arc (degrees) containing all headings."""
    hs = sorted(h % 360 for h in hs)
    if len(hs) < 2: return 0.0
    gaps = [hs[i + 1] - hs[i] for i in range(len(hs) - 1)] + [hs[0] + 360 - hs[-1]]
    return 360 - max(gaps)

meta, seqdets, sendable = {}, collections.defaultdict(list), []
for line in open(f'{run}/results.jsonl', encoding='utf-8'):
    r = json.loads(line); p = r['pano']; pid = p['panorama_id']; seq = p.get('sequence_id')
    if not seq or seq in excl or p.get('camera_heading') is None: continue
    meta[pid] = (p['lng'], p['lat'], float(p['camera_heading']), seq, f"{p.get('camera_model')}|{p.get('copyright')}")
    for d in detections_of_type(r, 'Crosswalk'):
        x, y, c = d['x_normalized'], d['y_normalized'], d['confidence']
        if c >= FLOOR: seqdets[seq].append((pid, x, y))
        if c >= OP and not on_camera_rig(y) and not beyond_range_gate(y, GATE): sendable.append((pid, x, y, c))

rows = []
for pid, x, y, c in sendable:
    seq = meta[pid][3]
    hit = {q for q, qx, qy in seqdets[seq] if wrapdx(qx, x) <= TOL and abs(qy - y) <= TOL} | {pid}
    if len(hit) < K: continue
    pts = [meta[q] for q in hit]
    span = max(dist_m(a, b) for a in pts for b in pts)
    turn = turn_span([m[2] for m in pts])
    if span >= SPAN_M and turn >= TURN_DEG:
        rows.append(dict(pano_id=pid, sequence_id=seq, rig=meta[pid][4], x=round(x, 4), y=round(y, 4), conf=round(c, 3),
                         n_panos=len(hit), span_m=round(span), turn_deg=round(turn), template=f"{seq}:{round(x, 2)}:{round(y, 2)}"))
with open(out, 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ['pano_id']); w.writeheader(); w.writerows(rows)
tpl = collections.Counter(r['template'] for r in rows)
rigs = collections.Counter(r['rig'] for r in rows)
print(f"{run}: panos {len(meta)}, sendable {len(sendable)}, candidates {len(rows)} ({100*len(rows)/max(1,len(sendable)):.1f}%), "
      f"templates {len(tpl)}, sequences {len({r['sequence_id'] for r in rows})}; by rig {dict(rigs.most_common(5))}")
