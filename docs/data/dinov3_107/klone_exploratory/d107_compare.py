"""Exploratory read of RampNet#107: A1 (DINOv3-ConvNeXt) epochs 1-4 vs Run A epochs 1-8.

Reuses the #82 / #263 statistics (aug_finetune_82, benchmark_power_135): P/R/F1 at 0.30 and
0.55, max-F1, and pano-level paired cluster bootstrap contrasts stratified by split.
Usage: python d107_compare.py <repo> <cache_root> <out.json>
"""
import json
import os
import sys

REPO, ROOT, OUT = sys.argv[1:4]
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts", "analysis"))
import numpy as np  # noqa: E402
from rampnet.detection_eval import radius_sq_for  # noqa: E402
from operating_point_curve import read_cache  # noqa: E402
import aug_finetune_82 as af  # noqa: E402
import benchmark_power_135 as bp  # noqa: E402
from miss_decomposition import US_SPLITS  # noqa: E402

SPLITS = ("annapolis", "bayonne", "bend", "budapest_district5", "clovis", "gainesville",
          "juneau", "laurens_gsv", "laurens_mapillary", "manual_gold", "morgantown",
          "paterson", "richmond", "sao_paulo")
LABELS = [f"a1_e{n}" for n in range(1, 6)] + [f"runa_e{n}" for n in range(1, 9)]
POOLS = {
    "all 14": SPLITS,
    "open-rig 4": ("laurens_mapillary", "bayonne", "juneau", "budapest_district5"),
    "GSV tier": ("bend", "paterson", "gainesville"),
    "US pooled": tuple(US_SPLITS),
    "manual_gold": ("manual_gold",),
}
rsq = radius_sq_for()
data = {}
for lab in LABELS:
    for c in SPLITS:
        panos, meta = read_cache(os.path.join(ROOT, lab, f"{c}.json"))
        assert meta.get("model") == f"dinov3_107_{lab}", (lab, c, meta.get("model"))
        assert not meta.get("fp16"), (lab, c)
        data[(lab, c)] = sorted(panos, key=lambda d: d["pano"])
# Same panos per split across all labels (paired contrasts need it).
for c in SPLITS:
    ref = [p["pano"] for p in data[(LABELS[0], c)]]
    for lab in LABELS[1:]:
        assert [p["pano"] for p in data[(lab, c)]] == ref, (lab, c)
scored = {k: af._scored(k[1], v, rsq) for k, v in data.items()}


def point(lab, members):
    s = bp.stack([scored[(lab, c)] for c in members]) if len(members) > 1 else scored[(lab, members[0])]
    out = {}
    for t in af.THRESHOLDS:
        p, r, f, mf = (float(x[0]) for x in bp.metrics(s, np.ones((1, len(s.pids))), t))
        out[f"{t:.2f}"] = {"P": round(p, 4), "R": round(r, 4), "F1": round(f, 4)}
        out["maxF1"] = round(mf, 4)
    return out


pairs = [(f"a1_e{n} - runa_e{n}", f"a1_e{n}", f"a1_e{n}".replace("a1", "runa")) for n in range(1, 6)]
pairs += [(f"a1_e{n} - runa_e5", f"a1_e{n}", "runa_e5") for n in (1, 3)]
rep = {"points": {}, "contrasts": {}, "per_split_f1_030": {}}
for name, members in POOLS.items():
    rep["points"][name] = {lab: point(lab, members) for lab in LABELS}
    rep["contrasts"][name] = af.contrasts_for(scored, members, pairs)
for c in SPLITS:
    rep["per_split_f1_030"][c] = {lab: point(lab, (c,))["0.30"]["F1"] for lab in LABELS}
with open(OUT, "w") as f:
    json.dump(rep, f, indent=1)

for name in POOLS:
    print(f"\n== {name}")
    print(f"{'label':9} {'F1@.30':>7} {'F1@.55':>7} {'maxF1':>7} {'P@.30':>6} {'R@.30':>6}")
    for lab in LABELS:
        d = rep["points"][name][lab]
        print(f"{lab:9} {d['0.30']['F1']:7.4f} {d['0.55']['F1']:7.4f} {d['maxF1']:7.4f} "
              f"{d['0.30']['P']:6.3f} {d['0.30']['R']:6.3f}")
    for pn, v in rep["contrasts"][name].items():
        a, b = v["0.30"]["f1"], v["0.30"].get("max_f1")
        print(f"  {pn:18} dF1@.30 {a['observed']:+.4f} [{a['ci_lo']:+.4f},{a['ci_hi']:+.4f}]"
              + (f"  dmaxF1 {b['observed']:+.4f} [{b['ci_lo']:+.4f},{b['ci_hi']:+.4f}]" if b else ""))
print("\n== per split F1@0.30 (a1_e3 vs runa_e3 / runa_e5)")
for c in SPLITS:
    d = rep["per_split_f1_030"][c]
    print(f"{c:20} a1_e3 {d['a1_e3']:.3f}  runa_e3 {d['runa_e3']:.3f}  runa_e5 {d['runa_e5']:.3f}  "
          f"best a1 {max(d[f'a1_e{n}'] for n in range(1,6)):.3f}  best runa1-5 {max(d[f'runa_e{n}'] for n in range(1,6)):.3f}")
