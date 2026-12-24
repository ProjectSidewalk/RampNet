"""RampNet#107: place A1 and Run A against the 9-seed spread of the 1-epoch ConvNeXt V2 recipe
(#51/#135 Campaign B, docs/data/seed_variance_51_135/rampnet_s1..s9) on the splits those caches
cover. Same extract protocol (score floor 0.05, min distance 10, fp32, no TTA) and the same
pooled micro F1 as d107_compare.py.
The five splits those committed caches lack (bayonne, budapest_district5, juneau, laurens_gsv,
laurens_mapillary) were scored on 2026-11-24 from the same best.pth files by the same call
(klone jobs 43517395-403) into <seedvar_root>/rampnet_s<i>_best/.
Usage: python d107_seed_spread.py <repo> <d107_cache_root> <seedvar_root> <out.json>
"""
import json
import os
import sys

REPO, ROOT, SV_ROOT, OUT = sys.argv[1:5]
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts", "analysis"))
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402
from rampnet.detection_eval import radius_sq_for  # noqa: E402
from operating_point_curve import read_cache  # noqa: E402
import aug_finetune_82 as af  # noqa: E402
import benchmark_power_135 as bp  # noqa: E402

SEED_ROOT = os.path.join(REPO, "docs", "data", "seed_variance_51_135")
SEEDS = [f"rampnet_s{i}" for i in range(1, 10)]
A1_SEEDS = ["a1_e1", "a1s1_e1", "a1s2_e1"]  # seed 42 (main run, epoch 1), seeds 1 and 2 (one-epoch replicates)
OURS = ["a1_e1", "a1s1_e1", "a1s2_e1", "a1_e2", "a1_e3", "a1_e4", "a1_e5", "runa_e1", "runa_e3", "runa_e5"]
from miss_decomposition import US_SPLITS  # noqa: E402
ALL14 = ("annapolis", "bayonne", "bend", "budapest_district5", "clovis", "gainesville",
         "juneau", "laurens_gsv", "laurens_mapillary", "manual_gold", "morgantown",
         "paterson", "richmond", "sao_paulo")
NEW5 = {"bayonne", "budapest_district5", "juneau", "laurens_gsv", "laurens_mapillary"}
POOLS = {
    "all 14": ALL14,
    "open-rig 4 (laurens_mapillary bayonne juneau budapest_district5)":
        ("laurens_mapillary", "bayonne", "juneau", "budapest_district5"),
    "US pooled (miss_decomposition.US_SPLITS)": tuple(US_SPLITS),
    "US7 (richmond bend clovis morgantown annapolis paterson gainesville)":
        ("richmond", "bend", "clovis", "morgantown", "annapolis", "paterson", "gainesville"),
    "GSV tier (bend paterson gainesville)": ("bend", "paterson", "gainesville"),
    "manual_gold": ("manual_gold",),
}
SPLITS = sorted({c for m in POOLS.values() for c in m})
rsq = radius_sq_for()


def load(root, lab, c):
    panos, meta = read_cache(os.path.join(root, lab, f"{c}.json"))
    assert meta["score_floor"] == 0.05 and meta["min_distance"] == 10, (lab, c)
    assert not meta.get("fp16") and not meta.get("tta"), (lab, c)
    return sorted(panos, key=lambda d: d["pano"])


data = {}
for c in SPLITS:
    for lab in SEEDS:
        data[(lab, c)] = (load(SV_ROOT, f"{lab}_best", c) if c in NEW5
                          else load(SEED_ROOT, lab, c))
    for lab in OURS:
        data[(lab, c)] = load(ROOT, lab, c)
    ref = [p["pano"] for p in data[(SEEDS[0], c)]]
    for lab in SEEDS + OURS:
        assert [p["pano"] for p in data[(lab, c)]] == ref, (lab, c)
scored = {k: af._scored(k[1], v, rsq) for k, v in data.items()}


def f1(lab, members, t):
    s = bp.stack([scored[(lab, c)] for c in members]) if len(members) > 1 else scored[(lab, members[0])]
    p, r, f, mf = (float(x[0]) for x in bp.metrics(s, np.ones((1, len(s.pids))), t))
    return f, mf


rep = {}
for name, members in POOLS.items():
    ent = {}
    for t in (0.30, 0.55):
        seeds = np.array([f1(lab, members, t)[0] for lab in SEEDS])
        mf = np.array([f1(lab, members, t)[1] for lab in SEEDS])
        mu, sd = seeds.mean(), seeds.std(ddof=1)
        a1 = np.array([f1(lab, members, t)[0] for lab in A1_SEEDS])
        w = stats.ttest_ind(a1, seeds, equal_var=False)
        a1_block = {"f1": [round(x, 4) for x in a1], "mean": round(a1.mean(), 4),
                    "sd": round(a1.std(ddof=1), 4), "min": round(a1.min(), 4),
                    "gap_vs_seed_mean": round(a1.mean() - mu, 4),
                    "welch_t": round(float(w.statistic), 2), "welch_p": round(float(w.pvalue), 4),
                    "mannwhitney_p": round(float(stats.mannwhitneyu(a1, seeds, alternative="two-sided").pvalue), 4),
                    "n_a1_above_seed_max": int((a1 > seeds.max()).sum())}
        ent[f"{t:.2f}"] = {"a1_seeds": a1_block,
            "seed_f1": [round(x, 4) for x in seeds], "seed_mean": round(mu, 4),
            "seed_sd": round(sd, 4), "seed_min": round(seeds.min(), 4), "seed_max": round(seeds.max(), 4),
            "seed_maxf1_mean": round(mf.mean(), 4), "seed_maxf1_sd": round(mf.std(ddof=1), 4),
            "ours": {lab: {"f1": round(f1(lab, members, t)[0], 4),
                           "z_vs_seed_mean": round((f1(lab, members, t)[0] - mu) / sd, 2)}
                     for lab in OURS}}
    rep[name] = ent
with open(OUT, "w") as f:
    json.dump(rep, f, indent=1)
for name, ent in rep.items():
    e = ent["0.30"]
    print(f"\n== {name}  F1@0.30")
    print(f"  ConvNeXt V2 1-epoch, 9 seeds: mean {e['seed_mean']:.4f}  SD {e['seed_sd']:.4f}  "
          f"range [{e['seed_min']:.4f}, {e['seed_max']:.4f}]")
    a = e["a1_seeds"]
    print(f"  DINOv3 A1 1-epoch, 3 seeds (42,1,2): {a['f1']}  mean {a['mean']:.4f}  SD {a['sd']:.4f}  "
          f"gap {a['gap_vs_seed_mean']:+.4f}  Welch t {a['welch_t']:+.2f} p {a['welch_p']:.4f}  "
          f"MWU p {a['mannwhitney_p']:.4f}  above V2 max {a['n_a1_above_seed_max']}/3")
    for lab, v in e["ours"].items():
        print(f"  {lab:8} {v['f1']:.4f}  z {v['z_vs_seed_mean']:+.2f}")
