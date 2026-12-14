"""Read the DINOv3-ConvNeXt backbone arm (#107) from the committed per-checkpoint caches.

The arm (A1) is the Stage 2 recipe with one thing changed on purpose, the timm backbone:
``convnext_base.dinov3_lvd1689m`` instead of the released
``convnextv2_base.fcmae_ft_in22k_in1k_384``. It trained five epochs at seed 42, plus two
one-epoch replicates at seeds 1 and 2. It is read against:

* **Run A** (#84), the same recipe on the ConvNeXt V2 backbone, seed 42, epochs 1-8: the
  comparison the issue specified in advance, epoch for epoch, per split, F1 at 0.30;
* **ten one-epoch ConvNeXt V2 runs**: the nine seeds of #51/#135 Campaign B and Run A at epoch 1
  (the learning rate is constant, so epoch 1 of a longer run is a one-epoch run);
* **the released checkpoint**, which is one hand-picked one-epoch draw of the V2 recipe.

Inputs, all committed, all written by ``operating_point_curve.py extract`` (score floor 0.05,
min distance 10, fp32, no TTA):

* ``docs/data/dinov3_107/caches/<label>/`` -- A1 e1-e5, its two one-epoch seeds and Run A
  e1-e8 on all 14 reviewed splits (klone);
* ``docs/data/seed_variance_51_135/rampnet_s<i>/`` -- the nine V2 seeds on nine splits
  (makelab2) and ``docs/data/dinov3_107/caches_seedvar/rampnet_s<i>_best/`` on the other five
  (klone). ``caches_x1lite/`` re-scores seeds 1 and 2 on klone to show the two can be mixed;
* ``analysis_out/control_arm_263/caches/released/`` -- the released checkpoint (klone).

The statistics are imported, not re-implemented: ``aug_finetune_82`` (paired pano bootstrap,
2,000 draws, rng seed 82), ``benchmark_power_135`` (micro-averaged pooling and metrics),
``operating_point_parity_51`` and ``seed_variance_read_51_135`` (the parity protocol).

This script supersedes the two exploratory scripts in
``docs/data/dinov3_107/klone_exploratory/`` (``d107_compare.py``, ``d107_seed_spread.py``),
which are kept as run. Its first build reproduced every cell the two share.

    python scripts/analysis/dinov3_107.py                  # build: results.json / .md / CSVs
    python scripts/analysis/dinov3_107.py --check          # exit 1 if any of them is stale
    python scripts/analysis/dinov3_107.py figures          # docs/figures/dinov3_107/*.png, .svg
    python scripts/analysis/dinov3_107.py figures --examples --panos <laurens_mapillary panos>
"""
import argparse
import csv
import glob
import hashlib
import io
import itertools
import json
import os
import random
import re
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

from rampnet.detection_eval import radius_sq_for  # noqa: E402
import operating_point_curve as opc  # noqa: E402
import aug_finetune_82 as af  # noqa: E402
import benchmark_power_135 as bp  # noqa: E402
import control_arm_263 as c263  # noqa: E402
import operating_point_parity_51 as op51  # noqa: E402
import seed_variance_read_51_135 as sv  # noqa: E402
import stage2_epoch_curve  # noqa: E402

DATA = os.path.join(REPO, "docs", "data", "dinov3_107")
FIG_DIR = os.path.join(REPO, "docs", "figures", "dinov3_107")
RESULTS = os.path.join(DATA, "results.json")
RESULTS_MD = os.path.join(DATA, "results.md")
RELEASED_DIR = os.path.join(c263.CACHE_ROOT, "released")

SPLITS = c263.SPLITS
#: The five splits the makelab2 V2 caches lack; scored on klone for this issue.
NEW5 = ("bayonne", "budapest_district5", "juneau", "laurens_gsv", "laurens_mapillary")
NINE = tuple(c for c in SPLITS if c not in NEW5)
#: The four splits whose op_cache was written after the #132 extractor fix (f4c71c82).
POST_FIX = ("bayonne", "juneau", "laurens_gsv", "laurens_mapillary")

V2 = tuple(f"v2_s{i}" for i in range(1, 10))
V2_10 = V2 + ("runa_e1",)                       # the comparison group of every one-epoch number
DINO = ("a1_e1", "a1s1_e1", "a1s2_e1")          # one-epoch DINOv3 runs: seeds 42, 1, 2
DINO_SEEDS = (42, 1, 2)
A1_EPOCHS = tuple(f"a1_e{n}" for n in range(1, 6))
RUNA_EPOCHS = tuple(f"runa_e{n}" for n in range(1, 9))
KLONE_LABELS = A1_EPOCHS + DINO[1:] + RUNA_EPOCHS
LABELS = KLONE_LABELS + V2 + ("released",)
ONE_EPOCH_LABELS = DINO + V2_10 + ("released",)
LABEL_NAMES = {**{f"v2_s{i}": f"V2 s{i}" for i in range(1, 10)}, "runa_e1": "Run A e1",
               "released": "released",
               **{lab: f"DINOv3 s{s}" for lab, s in zip(DINO, DINO_SEEDS)}}
THRESHOLDS = af.THRESHOLDS                      # 0.30 and 0.55
DEV = sv.DEFAULT_DEV                            # sao_paulo, the parity protocol's dev split
STEPS_PER_EPOCH = 9378                          # 150,063 training panos at global batch 16
#: F1 at a fixed threshold, at each run's own best threshold, at the one it picks on sao_paulo.
READS = ("0.30", "max_f1", "sao_selected", "0.55")
READ_NAMES = {"0.30": "F1 at 0.30", "max_f1": "max-F1", "0.55": "F1 at 0.55",
              "sao_selected": "F1 at the threshold chosen on sao_paulo"}

_P263 = {k.split(" (")[0]: v for k, v in c263.POOLS.items()}
OPEN4 = _P263["open-rig 4"]
GSV = _P263["GSV tier"]
LAURENS = ("laurens_gsv", "laurens_mapillary")
#: name -> (members, where the pool was defined). Every pool is micro-averaged over panos.
POOLS = {
    "all 14": (SPLITS, "control_arm_263.SPLITS"),
    "all 14 minus manual_gold": (tuple(c for c in SPLITS if c != "manual_gold"),
                                 "added at write-up, 2026-12-09"),
    "all 14 minus Laurens": (tuple(c for c in SPLITS if c not in LAURENS),
                             "added at write-up, 2026-12-09"),
    "all 14 minus manual_gold minus Laurens": (
        tuple(c for c in SPLITS if c not in LAURENS + ("manual_gold",)),
        "added after the second critique, 2026-12-13"),
    "open-rig 4": (OPEN4, "control_arm_263.POOLS, 2026-10-22"),
    "open-rig 4 minus laurens_mapillary": (tuple(c for c in OPEN4 if c != "laurens_mapillary"),
                                           "leave-one-out, 2026-12-09"),
    "open-rig 3": (_P263["open-rig 3"], "control_arm_263.POOLS, 2026-10-22"),
    "GSV tier": (GSV, "control_arm_263.POOLS, 2026-10-22"),
    "GSV 4": (GSV + ("laurens_gsv",), "added at write-up, 2026-12-09"),
    "US pooled": (_P263["US pooled basis"], "control_arm_263.POOLS, 2026-10-22"),
    "US7": (tuple(op51.POOLED_SPLITS), "operating_point_parity_51.POOLED_SPLITS, 2026-09-01"),
    "manual_gold": (("manual_gold",), "control_arm_263.POOLS, 2026-10-22"),
}
#: The unweighted mean of the 14 per-split values: no split outweighs another, where manual_gold
#: is 51% of the ramps of "all 14".
SPLIT_MEAN = "split mean (14)"
SUMMARIES = ("all 14", SPLIT_MEAN)
MEMBERS = {**{c: (c,) for c in SPLITS}, **{n: m for n, (m, _) in POOLS.items()}}
NAMES = tuple(MEMBERS) + (SPLIT_MEAN,)
POOL_NAMES = SUMMARIES + tuple(n for n in POOLS if n != "all 14")
LEAVE_ONE_OUT = ("all 14", "all 14 minus manual_gold", "all 14 minus Laurens",
                 "all 14 minus manual_gold minus Laurens", "open-rig 4",
                 "open-rig 4 minus laurens_mapillary", "open-rig 3", "GSV tier", "GSV 4")
#: Imagery source of each split (``records.jsonl`` ``pano.source``; manual_gold is GSV).
SOURCE = {"annapolis": "Mapillary", "bayonne": "Panoramax", "bend": "GSV",
          "budapest_district5": "Mapillary", "clovis": "Mapillary", "gainesville": "GSV",
          "juneau": "Mapillary", "laurens_gsv": "GSV", "laurens_mapillary": "Mapillary",
          "manual_gold": "GSV", "morgantown": "Mapillary", "paterson": "GSV",
          "richmond": "Mapillary", "sao_paulo": "GSV"}

#: Paired contrasts: A1 epoch n against Run A epoch n, then each arm's lowest-validation-loss
#: epoch within five (A1 e3, Run A e5).
PAIRS = [(f"a1_e{n} - runa_e{n}", f"a1_e{n}", f"runa_e{n}") for n in range(1, 6)]
PAIRS += [("a1_e3 - runa_e5", "a1_e3", "runa_e5")]
SEED_PAIRS = [("seed 42", "a1_e1", "runa_e1"), ("seed 1", "a1s1_e1", "v2_s1"),
              ("seed 2", "a1s2_e1", "v2_s2")]
FIGURE_POOLS = SUMMARIES + ("all 14 minus manual_gold", "open-rig 4", "GSV tier", "manual_gold")
CURVE_POOLS = SUMMARIES + ("open-rig 4", "GSV tier")
EXAMPLE_SPLIT = "laurens_mapillary"
EXAMPLE_SEED = 107
EXAMPLE_MAX = 12
rnd = af.rnd


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def cache_path(label, split):
    """The committed cache of one checkpoint on one split.

    >>> os.path.relpath(cache_path("v2_s3", "bend"), REPO).replace(os.sep, "/")
    'docs/data/seed_variance_51_135/rampnet_s3/bend.json'
    """
    if label == "released":
        return os.path.join(RELEASED_DIR, f"{split}.json")
    if label in V2:
        i = label[len("v2_s"):]
        if split in NEW5:
            return os.path.join(DATA, "caches_seedvar", f"rampnet_s{i}_best", f"{split}.json")
        return os.path.join(sv.DATA, f"rampnet_s{i}", f"{split}.json")
    return os.path.join(DATA, "caches", label, f"{split}.json")


def load_one(path):
    """One cache's panos, sorted by id, after checking it came from the frozen extract call."""
    panos, meta = opc.read_cache(path)
    if meta["score_floor"] != 0.05 or meta["min_distance"] != 10:
        raise SystemExit(f"{path}: not the frozen extract call: {meta}")
    if meta.get("fp16") or meta.get("tta"):
        raise SystemExit(f"{path}: fp16 or TTA cache: {meta}")
    return sorted(panos, key=lambda d: d["pano"])


def gt_digest(panos):
    """sha256 over the ground truth a cache embeds, independent of pano order."""
    gt = {p["pano"]: opc._gt_to_json(p["gt"]) for p in panos}
    return hashlib.sha256(json.dumps(gt, sort_keys=True).encode()).hexdigest()


def load(labels=LABELS, splits=SPLITS):
    """``{(label, split): panos}``. Refuses a split whose labels differ in panos or GT."""
    data = {}
    for c in splits:
        digests = set()
        for lab in labels:
            data[(lab, c)] = load_one(cache_path(lab, c))
            digests.add(gt_digest(data[(lab, c)]))
        if len(digests) != 1:
            raise SystemExit(f"{c}: the caches do not embed one ground truth: {digests}")
    return data


def score_all(data):
    """``{(label, split): Scored}`` through the frozen matcher."""
    rsq = radius_sq_for()
    return {k: af._scored(k[1], v, rsq) for k, v in data.items()}


def stacked(scored, label, members):
    """One checkpoint's ``Scored`` over ``members``, pooled by pano."""
    parts = [scored[(label, c)] for c in members]
    return bp.stack(parts) if len(parts) > 1 else parts[0]


def point(scored, label, members, threshold):
    """``(precision, recall, F1, max-F1)`` of one checkpoint over ``members``, unrounded."""
    s = stacked(scored, label, members)
    return tuple(float(x[0]) for x in bp.metrics(s, np.ones((1, len(s.pids))), threshold))


# --------------------------------------------------------------------------- #
# every checkpoint on every split and pool
# --------------------------------------------------------------------------- #
def best_threshold(s):
    """The confidence that gives a checkpoint its max-F1 on ``s`` (ties go to the higher one).

    ``benchmark_power_135.max_f1`` returns the value without the threshold; this walks the same
    curve, and ``cell`` asserts that the two agree.
    """
    order = np.argsort(-s.conf, kind="stable")
    conf, tp = s.conf[order], s.is_tp[order]
    end = np.append(conf[:-1] > conf[1:], True)       # a threshold cannot split equal scores
    precision = (np.cumsum(tp) / np.arange(1, len(conf) + 1))[end]
    recall = (np.cumsum(tp & s.recall_ok[s.det_pano[order]]) / s.n_gt.sum())[end]
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(conf[end][int(np.argmax(f1))])


def selected_threshold(scored, label):
    """The threshold a checkpoint selects on sao_paulo, over the parity protocol's 0.05 grid."""
    sweep = {t: {"f1": point(scored, label, (DEV,), t)[2]} for t in op51.rampnet_grid()}
    return op51.select_threshold({DEV: sweep}, DEV)


def cell(scored, label, members, selected):
    """One checkpoint on one split or pool: F1 under each of ``READS``, P and R at 0.30, and the
    threshold, P and R at max-F1. Unrounded."""
    p, r, f1, max_f1 = point(scored, label, members, 0.30)
    t = best_threshold(stacked(scored, label, members))
    at_best = point(scored, label, members, t)
    assert abs(at_best[2] - max_f1) < 1e-12, (label, members, at_best[2], max_f1)
    return {"0.30": f1, "max_f1": max_f1,
            "sao_selected": point(scored, label, members, selected)[2],
            "0.55": point(scored, label, members, 0.55)[2], "precision": p, "recall": r,
            "max_f1_threshold": t, "max_f1_precision": at_best[0], "max_f1_recall": at_best[1]}


def checkpoints(scored, labels):
    """``{label: {"selected_threshold", "cells": {split, pool or split mean: cell}}}``, unrounded.
    Every one-epoch, epoch-curve and released-checkpoint number is read from here."""
    out = {}
    for lab in labels:
        t = selected_threshold(scored, lab)
        cells = {n: cell(scored, lab, m, t) for n, m in MEMBERS.items()}
        cells[SPLIT_MEAN] = {k: float(np.mean([cells[c][k] for c in SPLITS]))
                             for k in READS + ("precision", "recall")}
        out[lab] = {"selected_threshold": t, "cells": cells}
    return out


def rounded(x):
    """Every float in a nested structure to four decimals, the precision the doc prints."""
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rounded(v) for v in x]
    return rnd(x) if isinstance(x, (float, np.floating)) else x


# --------------------------------------------------------------------------- #
# the one-epoch read: three DINOv3 seeds against ten V2 runs
# --------------------------------------------------------------------------- #
def stats(values):
    return {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)),
            "min": min(values), "max": max(values)}


def one_epoch(ck, name, read):
    """The one-epoch runs on one split or pool under one read.

    The V2 group is ten runs: the nine seeds and Run A at epoch 1. The learning rate is constant
    in every run (``audits``), so epoch 1 of a longer run is a one-epoch run, and leaving Run A
    out while keeping A1's epoch 1 in would be lopsided. The nine alone are kept beside it because
    ``docs/seed_variance_51_135.md`` reports them.
    """
    v2, dino = ([ck[lab]["cells"][name][read] for lab in labs] for labs in (V2_10, DINO))
    nine, released = v2[:len(V2)], ck["released"]["cells"][name][read]
    ten_s, nine_s, dino_s = stats(v2), stats(nine), stats(dino)
    return {
        "v2": {"per_run": v2, **ten_s}, "v2_nine_seeds": nine_s,
        "dinov3": {"per_seed": dino, **dino_s}, "released": released,
        "gap": dino_s["mean"] - ten_s["mean"], "gap_vs_nine": dino_s["mean"] - nine_s["mean"],
        # Seed 42 prompted the other two seeds, so its value was selected; these two were not.
        "gap_later_two_seeds": float(np.mean(dino[1:])) - ten_s["mean"],
        "n_above_v2_max": sum(x > ten_s["max"] for x in dino),
        "n_above_nine_max": sum(x > nine_s["max"] for x in dino),
        "sds_above_the_nine_mean": {
            "released": (released - nine_s["mean"]) / nine_s["sd"],
            "runa_e1": (v2[-1] - nine_s["mean"]) / nine_s["sd"]},
        "dinov3_mean_minus_released": dino_s["mean"] - released,
        "n_dinov3_above_released": sum(x > released for x in dino)}


def pooled_sd_interval(a, b, conf=0.95):
    """Equal-variance t interval of ``mean(b) - mean(a)``. Descriptive: the summaries were chosen
    after the runs were read."""
    df = len(a) + len(b) - 2
    var = ((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / df
    half = sv.t_quantile(0.5 + conf / 2, df) * float(np.sqrt(var * (1 / len(a) + 1 / len(b))))
    gap = float(np.mean(b) - np.mean(a))
    return [gap - half, gap + half]


def summary_intervals(ck):
    out = {}
    for name in SUMMARIES:
        out[name] = {}
        for read in READS:
            v2, dino = ([ck[lab]["cells"][name][read] for lab in labs] for labs in (V2_10, DINO))
            out[name][read] = pooled_sd_interval(v2, dino)
    return out


def seed_matched(ck):
    """DINOv3 seed s minus V2 seed s (seed 42 is Run A epoch 1), point differences. A pair shares
    the sample order only: not head initialisation, flips, GPU, data copy or topology."""
    return {n: {seed: {r: ck[a]["cells"][n][r] - ck[b]["cells"][n][r] for r in ("0.30", "max_f1")}
                for seed, a, b in SEED_PAIRS} for n in NAMES}


def one_epoch_pr(ck):
    """Mean precision and recall at 0.30 of the ten V2 runs and the three DINOv3 runs."""
    out = {}
    for n in NAMES:
        out[n] = {}
        for k in ("precision", "recall"):
            v2, dino = (float(np.mean([ck[lab]["cells"][n][k] for lab in labs]))
                        for labs in (V2_10, DINO))
            out[n][k] = {"v2_mean": v2, "dinov3_mean": dino, "gap": dino - v2}
    return out


def epoch_gaps(ck):
    """A1 epoch n minus Run A epoch n, point differences at 0.30 and max-F1."""
    return {p: {str(n): {r: ck[f"a1_e{n}"]["cells"][p][r] - ck[f"runa_e{n}"]["cells"][p][r]
                         for r in ("0.30", "max_f1")} for n in range(1, 6)} for p in NAMES}


def five_epochs(ck):
    """A1 epoch 5 minus Run A epoch 5, one run per arm, with the single-seed band.

    The band is ``t * sqrt(2) * SD`` of the nine one-epoch V2 seeds on the same split or pool, with
    ``t`` the 97.5% quantile on 8 degrees of freedom: the 95% prediction interval for the
    difference between two new seeds. It assumes that both arms have that seed SD and that it
    does not change between one epoch and five; neither was measured. Run A is not in it: it is
    one side of the difference.
    """
    t, out = sv.t_quantile(0.975, len(V2) - 1), {}
    for n in NAMES:
        out[n] = {}
        for r in ("0.30", "max_f1"):
            a, b = (ck[lab]["cells"][n][r] for lab in ("a1_e5", "runa_e5"))
            band = t * 2 ** 0.5 * stats([ck[lab]["cells"][n][r] for lab in V2])["sd"]
            out[n][r] = {"dinov3": a, "v2": b, "diff": a - b, "seed_band": band,
                         "outside_band": abs(a - b) > band}
    return out


def per_split_counts(one, five):
    """The sentences under Tables A and B: on how many splits, and which."""
    out = {"n_splits": len(SPLITS), "n_cells_of_the_band": 2 * len(NAMES)}
    for r in ("0.30", "max_f1"):
        out[r] = {
            "one_epoch_dinov3_mean_not_above_v2_mean": [c for c in SPLITS if one[c][r]["gap"] <= 0],
            "one_epoch_all_three_above_v2_max": [c for c in SPLITS
                                                 if one[c][r]["n_above_v2_max"] == 3],
            "five_epochs_n_splits_dinov3_ahead": sum(five[c][r]["diff"] > 0 for c in SPLITS),
            "five_epochs_outside_band": [n for n in NAMES if five[n][r]["outside_band"]]}
    return out


# --------------------------------------------------------------------------- #
# parity protocol, audits, determinism, provenance
# --------------------------------------------------------------------------- #
def parity_protocol(ck):
    """US7 macro F1 at the threshold each run selects on sao_paulo, the scale of
    ``docs/seed_variance_51_135.md``. The V2 seeds go through the same code as the DINOv3 ones
    and must give that study's published mean and s_B to four decimals."""
    runs = {lab: {"threshold": ck[lab]["selected_threshold"],
                  "macro_f1": float(np.mean([ck[lab]["cells"][c]["sao_selected"]
                                             for c in op51.POOLED_SPLITS]))}
            for lab in V2_10 + DINO + ("released",)}
    v2, dino = (stats([runs[lab]["macro_f1"] for lab in labs]) for labs in (V2, DINO))
    with open(sv.OUT_JSON, encoding="utf-8") as f:
        published = json.load(f)["statistics_a2"]
    if (rnd(v2["mean"]), rnd(v2["sd"])) != (rnd(published["mean_b"]), rnd(published["s_B"])):
        raise SystemExit(f"parity protocol: the nine V2 seeds give {v2}, not the published values")
    return {"dev_split": DEV, "runs": runs, "v2_nine_seeds": v2, "dinov3": dino}


def audits():
    """Three facts the reading depends on, from the committed logs: the LR never changed, A1's
    epoch 5 resumed where it stopped, and which epoch had each arm's lowest validation loss."""
    def lines(path, *starts):
        with open(path, encoding="utf-8") as f:
            return [ln.strip() for ln in f if ln.startswith(starts)]

    logs = {"a1": "dinov3_107_43407603", "a1s1": "dinov3_107_43527574",
            "a1s2": "dinov3_107_43527575"}
    paths = {k: os.path.join(DATA, "trainlogs", f"{v}.out.txt") for k, v in logs.items()}
    for path in sorted(glob.glob(os.path.join(sv.DATA, "klone_slurm_out", "seedvar_*.out"))):
        paths["v2 " + os.path.basename(path)] = path
    val_loss = stage2_epoch_curve.read_curve(stage2_epoch_curve.RUN_A_EVENTS)
    (resumed,) = lines(paths["a1"], "Resumed training")
    (epoch, step, batch) = map(int, re.findall(r"\d+", resumed))
    assert step == epoch * STEPS_PER_EPOCH + batch, resumed
    return {"lr_schedule_line": {k: sorted(set(lines(p, "LR schedule"))) for k, p in paths.items()},
            "a1_epoch_5_resume": resumed, "a1_steps_per_epoch": STEPS_PER_EPOCH,
            "a1_last_checkpoint": lines(paths["a1"], "Saved epoch checkpoint"),
            "runa_val_loss_by_epoch": {str(k): rnd(v, 8) for k, v in val_loss.items()},
            "runa_lowest_val_loss_epoch": min(val_loss, key=val_loss.get)}


def released_hosts(data):
    """The released checkpoint on two hosts: ``op_cache`` (makelab2) against klone."""
    out = {}
    for c in SPLITS:
        mk = {p["pano"]: p["preds"] for p in
              load_one(os.path.join(opc.REPO, "analysis_out", "op_cache", f"{c}.json"))}
        kl = {p["pano"]: p["preds"] for p in data[("released", c)]}
        same = [k for k in mk if len(mk[k]) == len(kl[k])]
        diffs = [np.abs(np.array(mk[k], float) - np.array(kl[k], float)).max()
                 for k in same if mk[k]]
        ent = {"n_panos": len(mk), "panos_same_peak_count": len(same),
               "max_abs_diff_where_counts_match": rnd(max(diffs), 6),
               "op_cache_written_after_extractor_fix": c in POST_FIX}
        for t in THRESHOLDS:
            ent[f"peaks_at_{t:.2f}"] = {
                name: sum(p[2] >= t for preds in d.values() for p in preds)
                for name, d in (("makelab2", mk), ("klone", kl))}
        out[c] = ent
    return out


def x1lite(data):
    """V2 seeds 1 and 2 re-scored on klone: are tp / fp / fn at 0.30 and 0.55 identical to the
    makelab2 caches on all nine splits? (The rule: ``x1lite/PASS_RULE.txt``.) Max-F1, which the
    rule did not name, is reported too."""
    rsq, same, diff, max_f1 = radius_sq_for(), 0, {}, []
    for s in (1, 2):
        pooled = {"klone": [], "makelab2": []}
        for c in NINE:
            kl = load_one(os.path.join(DATA, "caches_x1lite", f"rampnet_s{s}_best", f"{c}.json"))
            mk = data[(f"v2_s{s}", c)]
            pooled["klone"] += kl
            pooled["makelab2"] += mk
            for t in THRESHOLDS:
                a, b = (opc._score_at(d, t, rsq) for d in (kl, mk))
                same += (a.tp, a.fp, a.fn) == (b.tp, b.fp, b.fn)
            a, b = (bp.metrics(af._scored(c, d, rsq), np.ones((1, len(d))), 0.30)[3][0]
                    for d in (kl, mk))
            max_f1.append(abs(a - b))
        f1 = {k: opc._score_at(v, 0.30, rsq).f1 for k, v in pooled.items()}
        diff[f"seed {s}"] = rnd(f1["klone"] - f1["makelab2"], 6)
    total = 2 * len(NINE) * len(THRESHOLDS)
    return {"comparisons": total, "identical": same, "pooled_f1_diff_klone_minus_makelab2": diff,
            "largest_max_f1_diff_on_a_split": rnd(max(max_f1), 6),
            "pass": same == total and all(abs(d) <= 0.0005 for d in diff.values())}


def score_jobs():
    """``{label: {split: {job, gpu}}}`` read from the klone scoring logs.

    ``extract`` skips a split that already has a cache, so the first job that finished a split
    is the one that wrote it (the first submission scored annapolis only: its comma-separated
    split list was cut by ``sbatch --export``).
    """
    out = {}
    for path in sorted(glob.glob(os.path.join(DATA, "scorelogs", "d107_*.out.txt")),
                       key=lambda p: int(re.search(r"_(\d+)\.out", p).group(1))):
        with open(path, encoding="utf-8") as f:
            text = f.read()
        if "_x1_" in os.path.basename(path) or "exit=0" not in text:
            continue
        label = re.sub(r"rampnet_(s\d)_best", r"v2_\1", re.search(r"labels: (\S+)", text).group(1))
        job = re.search(r"job (\d+)", text).group(1)
        gpu = re.search(r"gpu: NVIDIA (\w+)", text).group(1)
        for c in re.search(r"splits: (\S+)", text).group(1).split(","):
            out.setdefault(label, {}).setdefault(c, {"job": job, "gpu": gpu})
    return out


def provenance():
    """Checkpoint hash, scoring jobs and GPU type of every label."""
    with open(os.path.join(DATA, "ckpt_SHA256SUMS.txt"), encoding="utf-8") as f:
        sums = {name[:-len(".pth")]: sha for sha, name in (ln.split() for ln in f if ln.strip())}
    for env in ("env_2026-09-15.txt", "env_amend2_2026-09-17.txt"):
        with open(os.path.join(sv.DATA, env), encoding="utf-8") as f:
            for sha, i in re.findall(r"^([0-9a-f]{64})  rampnet_s(\d)_best\.pth", f.read(), re.M):
                sums[f"v2_s{i}"] = sha
    jobs, out = score_jobs(), {}
    for lab in KLONE_LABELS + V2:
        out[lab] = {"sha256": sums[lab],
                    "klone_jobs": sorted({v["job"] for v in jobs[lab].values()}),
                    "gpu_by_split": {c: jobs[lab][c]["gpu"] if c in jobs[lab]
                                     else "A40 (makelab2)" for c in SPLITS}}
    return out


# --------------------------------------------------------------------------- #
# which ramps: the example sheets and their count table
# --------------------------------------------------------------------------- #
def found_table(scored, split):
    """``{(pano, gt index): (n DINOv3 seeds, n V2 seeds)}`` that find each ramp at 0.30.

    "Found" is the frozen matcher's: a detection at 0.30 or above was paired with the ramp.
    Panos whose missed-ramp check is not confirmed carry no recall and are left out.
    """
    ref = scored[(DINO[0], split)]
    keys = [(pid, k) for pid, n in zip(ref.pids, ref.n_gt) for k in range(int(n))]
    hits = {lab: scored[(lab, split)].hit_gt >= 0.30 for lab in DINO + V2}
    return {key: (int(sum(hits[lab][i] for lab in DINO)), int(sum(hits[lab][i] for lab in V2)))
            for i, key in enumerate(keys)}


def found_cells(found):
    """The count of ramps in every (DINOv3 found by 0-3) x (V2 found by 0-9) cell."""
    cells = [[0] * (len(V2) + 1) for _ in range(len(DINO) + 1)]
    for d, v in found.values():
        cells[d][v] += 1
    return cells


def counts(data, split):
    """True and false positives at 0.30 of every one-epoch run: the sheets show recall only."""
    out = {}
    for lab in ONE_EPOCH_LABELS:
        m = opc._score_at(data[(lab, split)], 0.30, radius_sq_for())
        out[lab] = {"tp": int(m.tp), "fp": int(m.fp)}
    return out


def example_rows(found, data):
    """The ramps on the two contact sheets: every DINOv3 seed and at most one V2 seed finds
    it; or at least eight V2 seeds and no DINOv3 seed. Over ``EXAMPLE_MAX``, a seeded sample."""
    with open(os.path.join(REPO, "benchmark", EXAMPLE_SPLIT, "imagery_manifest.json"),
              encoding="utf-8") as f:
        manifest = json.load(f)["panos"]
    gts = {p["pano"]: p["gt"].gt_points for p in data[(DINO[0], EXAMPLE_SPLIT)]}
    rows, qualify = [], {}
    for sheet, rule in (("dinov3_only", lambda d, v: d == 3 and v <= 1),
                        ("v2_only", lambda d, v: v >= 8 and d == 0)):
        keys = sorted(k for k, (d, v) in found.items() if rule(d, v))
        qualify[sheet] = len(keys)
        if len(keys) > EXAMPLE_MAX:
            keys = sorted(random.Random(EXAMPLE_SEED).sample(keys, EXAMPLE_MAX))
        for n, (pid, k) in enumerate(keys, 1):
            x, y = gts[pid][k]
            rows.append({"sheet": sheet, "crop": n, "pano": pid, "gt_index": k,
                         "x": rnd(x, 6), "y": rnd(y, 6), "dinov3_found": found[(pid, k)][0],
                         "v2_found": found[(pid, k)][1], "pano_sha256": manifest[pid]["sha256"]})
    return rows, qualify


# --------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------- #
def names_block(data, scored):
    """Size, provenance and manual_gold's weight of every pool; size, imagery source and ground
    truth digest of every split."""
    n_gt = {c: int(scored[("released", c)].n_gt.sum()) for c in SPLITS}
    n_panos = {c: len(data[("released", c)]) for c in SPLITS}
    splits = {c: {"source": SOURCE[c], "n_panos": n_panos[c], "n_gt": n_gt[c],
                  "gt_digest": gt_digest(data[("released", c)])} for c in SPLITS}
    pools = {}
    for name, (members, source) in POOLS.items():
        panos, gt = (sum(d[c] for c in members) for d in (n_panos, n_gt))
        mg = "manual_gold" in members
        pools[name] = {"members": list(members), "n_panos": panos, "n_gt": gt, "defined": source,
                       "manual_gold_share_of_panos": rnd(mg * n_panos["manual_gold"] / panos),
                       "manual_gold_share_of_gt": rnd(mg * n_gt["manual_gold"] / gt)}
    return splits, pools


def point_estimates(data, scored):
    """Everything but the bootstrap intervals: seconds, so the test suite recomputes it all."""
    ck = checkpoints(scored, LABELS)
    one = {n: {r: one_epoch(ck, n, r) for r in READS} for n in NAMES}
    five = five_epochs(ck)
    top_dropped = c263.subset({k: v for k, v in data.items() if k[0] in ONE_EPOCH_LABELS},
                              "unbiased")
    ck_u = checkpoints(score_all(top_dropped), ONE_EPOCH_LABELS)
    splits, pools = names_block(data, scored)
    found = found_table(scored, EXAMPLE_SPLIT)
    rows, qualify = example_rows(found, data)
    rep = {
        "protocol": {
            "bootstrap_draws": af.N_REPS, "bootstrap_seed": af.SEED,
            "bootstrap": "pano-level paired bootstrap, stratified by split; panos are resampled, "
                         "training seeds are not",
            "pooling": "micro-averaged over panos (benchmark_power_135.stack); 'split mean (14)' "
                       "is the unweighted mean of the 14 per-split values",
            "v2_one_epoch_runs": list(V2_10), "dinov3_one_epoch_runs": list(DINO)},
        "splits": splits, "pools": pools,
        "one_epoch": one, "summary_intervals": summary_intervals(ck),
        "one_epoch_pr": one_epoch_pr(ck), "seed_matched": seed_matched(ck),
        "epoch_gaps": epoch_gaps(ck), "five_epochs": five,
        "per_split_counts": per_split_counts(one, five),
        "leave_one_out": {n: {r: {"gap": one[n][r]["gap"],
                                  "n_above_v2_max": one[n][r]["n_above_v2_max"]}
                              for r in ("0.30", "max_f1")} for n in LEAVE_ONE_OUT},
        "unbiased": {n: {r: one_epoch(ck_u, n, r) for r in ("0.30", "max_f1")} for n in NAMES},
        "checkpoints": ck, "parity_protocol": parity_protocol(ck)}
    return {**rounded(rep), "audits": audits(),
            "determinism": {"released_hosts": released_hosts(data), "x1lite": x1lite(data)},
            "provenance": provenance(),
            "found_by": {"split": EXAMPLE_SPLIT, "n_gt": len(found), "cells": found_cells(found),
                         "rows": "DINOv3 seeds that find the ramp, 0-3",
                         "columns": "V2 seeds that find the ramp, 0-9", "qualify": qualify,
                         "counts_at_0.30": counts(data, EXAMPLE_SPLIT), "examples": rows}}


def intervals(scored):
    """The paired pano bootstraps: epoch 5 per split, every epoch pair per pool. This is nearly
    all of the run time."""
    out = {c: af.contrasts_for(scored, (c,), [PAIRS[4]]) for c in SPLITS if c not in POOLS}
    out.update({n: af.contrasts_for(scored, m, PAIRS) for n, (m, _) in POOLS.items()})
    return {"paired": out}


def build():
    """Every number the write-up uses, from the committed caches (a few minutes, CPU)."""
    data = load()
    scored = score_all(data)
    return json.loads(json.dumps({**point_estimates(data, scored), **intervals(scored)}))


# --------------------------------------------------------------------------- #
# markdown and CSVs
# --------------------------------------------------------------------------- #
def s4(x):
    return f"{x:+.4f}"


def f4s(xs):
    return " / ".join(f"{x:.4f}" for x in xs)


def table(header, rows):
    """Markdown table lines, the first column left-aligned and the rest right-aligned."""
    return (["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
            + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def gap_n(o):
    return f"{s4(o['gap'])} ({o['n_above_v2_max']} of 3)"


def one_epoch_table(block, names, read, first="pool"):
    return table([first, "V2 mean (SD), 10 runs", "V2 max", "DINOv3 seeds 42 / 1 / 2",
                  "gap of means", "DINOv3 above V2 max"],
                 [[n, f"{o['v2']['mean']:.4f} ({o['v2']['sd']:.4f})", f"{o['v2']['max']:.4f}",
                   f4s(o["dinov3"]["per_seed"]), s4(o["gap"]), f"{o['n_above_v2_max']} of 3"]
                  for n in names for o in [block[n][read]]])


def doc_tables(rep):
    """``{title: table lines}`` of the tables the write-up carries; a test compares them with the
    document line by line."""
    one, ck, five = rep["one_epoch"], rep["checkpoints"], rep["five_epochs"]
    T = {}
    T["Pools"] = table(
        ["pool", "splits", "panos", "GT ramps", "manual_gold share of GT"],
        [[n, len(p["members"]), f"{p['n_panos']:,}", f"{p['n_gt']:,}",
          f"{100 * p['manual_gold_share_of_gt']:.0f}%"] for n, p in rep["pools"].items()])
    rows = []
    for n in SPLITS + SUMMARIES + ("open-rig 4", "GSV tier", "GSV 4"):
        a, b = (ck[lab]["cells"][n] for lab in ("a1_e5", "runa_e5"))
        ci = rep["paired"].get(n, {}).get(PAIRS[4][0])
        rows.append([f"{n} ({SOURCE[n]})" if n in SOURCE else n,
                     *(f"{x['precision']:.3f} / {x['recall']:.3f} / {x['0.30']:.4f}"
                       for x in (a, b)), s4(five[n]["0.30"]["diff"]),
                     "[{ci_lo:+.4f}, {ci_hi:+.4f}]".format(**ci["0.30"]["f1"]) if ci else "-",
                     f"{five[n]['0.30']['seed_band']:.4f}", s4(five[n]["max_f1"]["diff"]),
                     f"{five[n]['max_f1']['seed_band']:.4f}"])
    T["Table A. Five epochs, epoch 5 against epoch 5"] = table(
        ["split or pool", "DINOv3 P / R / F1 at 0.30", "ConvNeXt V2 P / R / F1 at 0.30", "dF1",
         "95%, panos only", "single-seed band +/-", "d max-F1", "its band +/-"], rows)
    T["Table B. One epoch, per split"] = table(
        ["split", "V2 mean (SD), 10 runs", "V2 max", "DINOv3 seeds 42 / 1 / 2", "gap of means",
         "DINOv3 above V2 max", "gap at max-F1"],
        [[f"{c} ({SOURCE[c]})", f"{o['v2']['mean']:.4f} ({o['v2']['sd']:.4f})",
          f"{o['v2']['max']:.4f}", f4s(o["dinov3"]["per_seed"]), s4(o["gap"]),
          f"{o['n_above_v2_max']} of 3", gap_n(one[c]["max_f1"])]
         for c in SPLITS for o in [one[c]["0.30"]]])
    T["Table C. One epoch, summaries and pools, F1 at 0.30"] = one_epoch_table(
        one, POOL_NAMES, "0.30")
    T["Table D. Four ways of setting the threshold"] = table(
        ["pool", "0.30", "max-F1", "chosen on sao_paulo", "0.55"],
        [[n] + [gap_n(one[n][r]) for r in READS]
         for n in SUMMARIES + ("open-rig 4", "GSV tier", "US7", "manual_gold")])
    T["Table E. Same-seed pairs"] = table(
        ["pool"] + [f"{seed}: 0.30, max-F1" for seed, _, _ in SEED_PAIRS],
        [[n] + [", ".join(s4(rep["seed_matched"][n][seed][r]) for r in ("0.30", "max_f1"))
                for seed, _, _ in SEED_PAIRS]
         for n in SUMMARIES + ("open-rig 4", "GSV tier", "US7", "manual_gold")])
    T["Table F. One epoch, precision and recall at 0.30"] = table(
        ["pool", "V2 P, 10 runs", "DINOv3 P", "dP", "V2 R, 10 runs", "DINOv3 R", "dR"],
        [[n, *(x for k in ("precision", "recall") for o in [rep["one_epoch_pr"][n][k]]
               for x in (f"{o['v2_mean']:.4f}", f"{o['dinov3_mean']:.4f}", s4(o["gap"])))]
         for n in SUMMARIES + ("open-rig 4", "GSV tier", "US7", "manual_gold")])
    T["Table G. What each group of splits contributes"] = table(
        ["pool", "gap at 0.30", "gap at max-F1", "at 0.30, seeds 1 and 2 only"],
        [[n, gap_n(one[n]["0.30"]), gap_n(one[n]["max_f1"]),
          s4(one[n]["0.30"]["gap_later_two_seeds"])] for n in LEAVE_ONE_OUT])
    T["Table H. Against the released checkpoint"] = table(
        ["pool", "released", "released, SDs above the nine V2 seeds", "DINOv3 mean",
         "DINOv3 minus released", "DINOv3 seeds above it", "minus released, max-F1"],
        [[n, f"{o['released']:.4f}", f"{o['sds_above_the_nine_mean']['released']:+.2f}",
          f"{o['dinov3']['mean']:.4f}", s4(o["dinov3_mean_minus_released"]),
          f"{o['n_dinov3_above_released']} of 3",
          s4(one[n]["max_f1"]["dinov3_mean_minus_released"])]
         for n in POOL_NAMES for o in [one[n]["0.30"]]])
    T["Table I. Epoch by epoch, DINOv3 minus ConvNeXt V2"] = table(
        ["pool"] + [f"e{n}: 0.30, max-F1" for n in range(1, 6)],
        [[p] + [", ".join(s4(rep["epoch_gaps"][p][str(n)][r]) for r in ("0.30", "max_f1"))
                for n in range(1, 6)]
         for p in SUMMARIES + ("open-rig 4", "GSV tier", "manual_gold")])
    pp = rep["parity_protocol"]
    T["Table J. Parity protocol"] = table(
        ["run", "threshold chosen on sao_paulo", "US7 macro F1"],
        [[lab, f"{v['threshold']:.2f}", f"{v['macro_f1']:.4f}"] for lab, v in pp["runs"].items()]
        + [["nine V2 seeds, mean (SD)", "-",
            f"{pp['v2_nine_seeds']['mean']:.4f} ({pp['v2_nine_seeds']['sd']:.4f})"],
           ["three DINOv3 seeds, mean (SD)", "-",
            f"{pp['dinov3']['mean']:.4f} ({pp['dinov3']['sd']:.4f})"]])
    T["Table K. The released checkpoint on two hosts"] = table(
        ["split", "panos", "same peak count", "peaks >= 0.30, makelab2 / klone",
         "peaks >= 0.55, makelab2 / klone", "makelab2 cache written after the extractor fix"],
        [[c, o["n_panos"], o["panos_same_peak_count"],
          *(f"{o[k]['makelab2']} / {o[k]['klone']}" for k in ("peaks_at_0.30", "peaks_at_0.55")),
          "yes" if o["op_cache_written_after_extractor_fix"] else "no"]
         for c, o in rep["determinism"]["released_hosts"].items()])
    fb = rep["found_by"]
    T["Table L. laurens_mapillary: how many runs find each ramp"] = table(
        ["found by"] + [f"V2 {v} of 9" for v in range(10)],
        [[f"DINOv3 {d} of 3"] + row for d, row in enumerate(fb["cells"])])
    T["Table M. laurens_mapillary: true and false positives at 0.30"] = table(
        ["count"] + [LABEL_NAMES[lab] for lab in fb["counts_at_0.30"]],
        [[k.upper()] + [v[k] for v in fb["counts_at_0.30"].values()] for k in ("tp", "fp")])
    return T


def markdown(rep):
    """The document's tables first, then the full grids it does not carry."""
    L = ["# #107: DINOv3-ConvNeXt backbone arm, tables", "",
         "Generated by `scripts/analysis/dinov3_107.py`; do not edit by hand. F1 at confidence "
         "0.30 unless a table says otherwise. `(n of 3)` is the number of DINOv3 seeds above the "
         "highest of the ten V2 runs.", ""]
    for title, lines in doc_tables(rep).items():
        L += [f"## {title}", "", *lines, ""]
    ck = rep["checkpoints"]
    L += ["# Full grids", ""]
    for r in READS[1:]:
        L += [f"## One epoch, {READ_NAMES[r]}", "", *one_epoch_table(rep["one_epoch"],
                                                                     POOL_NAMES, r), ""]
    for r in ("0.30", "max_f1"):
        L += [f"## One epoch without each split's `top` panos, {READ_NAMES[r]}", "",
              *one_epoch_table(rep["unbiased"], POOL_NAMES, r), ""]
    L += ["## Summary gaps with the equal-variance 95% interval (descriptive)", "",
          *table(["summary"] + [READ_NAMES[r] for r in READS],
                 [[n] + [f"{s4(rep['one_epoch'][n][r]['gap'])} "
                         f"[{s4(o[r][0])}, {s4(o[r][1])}]" for r in READS]
                  for n, o in rep["summary_intervals"].items()]), ""]
    for r in READS[:3]:
        L += [f"## Epoch curve, {READ_NAMES[r]} (seed 42, one run per arm)", "",
              *table(["pool"] + [f"A1 e{n}" for n in range(1, 6)]
                     + [f"Run A e{n}" for n in range(1, 9)],
                     [[n] + [f"{ck[lab]['cells'][n][r]:.4f}" for lab in A1_EPOCHS + RUNA_EPOCHS]
                      for n in POOL_NAMES]), ""]
    L += ["## Paired epoch contrasts, F1 at 0.30 [95%, panos only]", "",
          *table(["pool"] + [p[0] for p in PAIRS],
                 [[n] + [af._fmt(rep["paired"][n][p[0]]["0.30"]["f1"]) for p in PAIRS]
                  for n in POOLS]), "",
          "## Every checkpoint on all 14", "",
          *table(["checkpoint", "P / R / F1 at 0.30", "max-F1 (its threshold, P / R)",
                  "threshold chosen on sao_paulo", "F1 there", "split mean at 0.30",
                  "split mean, max-F1"],
                 [[lab, f"{o['precision']:.3f} / {o['recall']:.3f} / {o['0.30']:.4f}",
                   f"{o['max_f1']:.4f} ({o['max_f1_threshold']:.2f}, "
                   f"{o['max_f1_precision']:.3f} / {o['max_f1_recall']:.3f})",
                   f"{ck[lab]['selected_threshold']:.2f}", f"{o['sao_selected']:.4f}",
                   f"{ck[lab]['cells'][SPLIT_MEAN]['0.30']:.4f}",
                   f"{ck[lab]['cells'][SPLIT_MEAN]['max_f1']:.4f}"]
                  for lab in LABELS for o in [ck[lab]["cells"]["all 14"]]]), ""]
    return "\n".join(L)


def csv_text(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def one_csv(o):
    return {**dict(zip(V2_10, o["v2"]["per_run"])),
            "v2_mean": o["v2"]["mean"], "v2_sd": o["v2"]["sd"], "v2_max": o["v2"]["max"],
            "released": o["released"],
            **{f"dinov3_s{s}": x for s, x in zip(DINO_SEEDS, o["dinov3"]["per_seed"])},
            "dinov3_mean": o["dinov3"]["mean"], "gap": o["gap"],
            "n_above_v2_max": o["n_above_v2_max"]}


def figure_csvs(rep):
    """``{file name: text}``: the plotted values, one CSV per figure."""
    order = sorted(SPLITS, key=lambda c: (("Mapillary", "Panoramax", "GSV").index(SOURCE[c]), c))
    per_split = []
    for c in order:
        d, five = rep["paired"][c][PAIRS[4][0]]["0.30"]["f1"], rep["five_epochs"][c]
        per_split.append({"split": c, "source": SOURCE[c], "n_panos": rep["splits"][c]["n_panos"],
                          **one_csv(rep["one_epoch"][c]["0.30"]), "e5_diff": d["observed"],
                          "e5_ci_lo": d["ci_lo"], "e5_ci_hi": d["ci_hi"],
                          "e5_seed_band": five["0.30"]["seed_band"],
                          "e5_diff_max_f1": five["max_f1"]["diff"],
                          "e5_seed_band_max_f1": five["max_f1"]["seed_band"]})
    pools = [{"pool": n, "read": r, **one_csv(rep["one_epoch"][n][r])}
             for n in FIGURE_POOLS for r in ("0.30", "max_f1")]
    curve = [{"pool": n, "arm": arm, "epoch": e,
              **{r: rep["checkpoints"][lab]["cells"][n][r] for r in ("0.30", "max_f1")}}
             for n in CURVE_POOLS for arm, labs in (("DINOv3", A1_EPOCHS),
                                                    ("ConvNeXt V2", RUNA_EPOCHS))
             for e, lab in enumerate(labs, 1)]
    return {"figure_per_split.csv": csv_text(per_split),
            "figure_one_epoch_pools.csv": csv_text(pools),
            "figure_epoch_curve.csv": csv_text(curve),
            "figure_examples.csv": csv_text(rep["found_by"]["examples"])}


def read_text(path):
    with open(path, encoding="utf-8", newline="") as f:
        return f.read()


def outputs(rep):
    """``{path: text}`` of every file ``build`` writes and ``--check`` compares."""
    out = {RESULTS: json.dumps(rep, indent=1) + "\n", RESULTS_MD: markdown(rep)}
    out.update({os.path.join(DATA, k): v for k, v in figure_csvs(rep).items()})
    return out


def cmd_build(args):
    out = outputs(build())
    if args.check:
        stale = [os.path.relpath(p, REPO) for p, text in out.items()
                 if not os.path.exists(p) or read_text(p) != text]
        print("dinov3_107: STALE: " + ", ".join(stale) if stale else
              f"dinov3_107: {len(out)} files up to date (results.json, results.md, figure CSVs)")
        return 1 if stale else 0
    for p, text in out.items():
        with open(p, "w", encoding="utf-8", newline="") as f:
            f.write(text)
    print(out[RESULTS_MD])
    return 0


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
BLUE, VERMILLION, INK, MUTED, GRID = "#0072B2", "#D55E00", "#1f2328", "#57606a", "#e8e8e8"


def _plt():
    """matplotlib, imported here only, set up for byte-stable output."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "svg.hashsalt": "dinov3_107", "font.size": 9, "font.family": "DejaVu Sans",
        "axes.edgecolor": "#c8ccd0", "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0})
    return plt


def _save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, f"{name}.png"), dpi=200, metadata={"Software": None})
    fig.savefig(os.path.join(FIG_DIR, f"{name}.svg"), metadata={"Date": None})
    print(f"wrote docs/figures/dinov3_107/{name}.png, .svg")


def _marks():
    """One mark per kind of run, the same in every figure: shape and fill carry it, not colour
    alone."""
    return {
        "v2": dict(marker="o", mfc="white", mec=BLUE, ms=6, mew=1.4, ls="none"),
        "dinov3": dict(marker="^", mfc=VERMILLION, mec="white", ms=8.5, mew=0.8, ls="none"),
        "runa_e1": dict(marker="D", mfc="white", mec=BLUE, ms=6, mew=1.4, ls="none"),
        "released": dict(marker="s", mfc="white", mec=INK, ms=6.5, mew=1.4, ls="none")}


def fig_per_split(rep):
    """Per split: the one-epoch runs (left) and the five-epoch difference (right)."""
    plt = _plt()
    from matplotlib.lines import Line2D
    mk = _marks()
    groups = [(src, [c for c in SPLITS if SOURCE[c] == src])
              for src in ("Mapillary", "Panoramax", "GSV")]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 7.4), sharey=True,
                                 gridspec_kw={"width_ratios": [1.7, 1], "wspace": 0.06})
    y, ticks, names = 0.0, [], []
    for src, members in groups:
        ax.text(-0.012, y - 0.05, src, transform=ax.get_yaxis_transform(), fontsize=9,
                fontweight="bold", va="center", ha="right")
        for c in members:
            y += 1
            o = rep["one_epoch"][c]["0.30"]
            ax.plot([o["v2"]["min"], o["v2"]["max"]], [y, y], color=BLUE, alpha=0.28, lw=8,
                    solid_capstyle="butt", zorder=2)
            ax.plot([o["v2"]["mean"]] * 2, [y - 0.27, y + 0.27], color=BLUE, lw=2.2, zorder=3)
            # Above and below the row, so that no marker hides another.
            ax.plot(o["released"], y - 0.34, zorder=4, **{**mk["released"], "ms": 5})
            ax.plot(o["v2"]["per_run"][-1], y + 0.34, zorder=4, **{**mk["runa_e1"], "ms": 4.6})
            ax.plot(o["dinov3"]["per_seed"], [y] * 3, zorder=5, **mk["dinov3"])
            d = rep["paired"][c][PAIRS[4][0]]["0.30"]["f1"]
            band = rep["five_epochs"][c]["0.30"]["seed_band"]
            bx.plot([-band, band], [y, y], color=BLUE, alpha=0.16, lw=14, solid_capstyle="butt",
                    zorder=1)
            bx.plot([d["ci_lo"], d["ci_hi"]], [y, y], color=VERMILLION, lw=1.8, zorder=3)
            bx.plot(d["observed"], y, zorder=4, **mk["dinov3"])
            bx.text(1.0, y, f"{d['observed']:+.3f}", transform=bx.get_yaxis_transform(),
                    va="center", ha="right", fontsize=8, color=MUTED)
            ticks.append(y)
            names.append(f"{c} ({rep['splits'][c]['n_panos']})")
        y += 1.15
    ax.set_yticks(ticks, names)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_ylim(y - 0.6, -0.5)
    for a in (ax, bx):
        a.grid(axis="y", visible=False)
    bx.axvline(0, color=MUTED, lw=1, zorder=1)
    bx.set_xlim(-0.155, 0.205)
    ax.set_xlabel("F1 at confidence 0.30")
    bx.set_xlabel("F1 at 0.30, DINOv3 minus ConvNeXt V2")
    ax.set_title("After one epoch: 3 DINOv3 runs, 10 ConvNeXt V2 runs", loc="left", fontsize=10)
    bx.set_title("After five epochs: one run each", loc="left", fontsize=10)
    handles = [Line2D([], [], label="DINOv3, one seed", **mk["dinov3"]),
               Line2D([], [], color=BLUE, alpha=0.28, lw=8, label="ConvNeXt V2, range of 10 runs"),
               Line2D([], [], color=BLUE, marker="|", ms=11, mew=2.2, ls="none",
                      label="their mean"),
               Line2D([], [], label="Run A at epoch 1, one of the 10", **mk["runa_e1"]),
               Line2D([], [], label="released checkpoint", **mk["released"]),
               Line2D([], [], color=VERMILLION, lw=1.8,
                      label="right: 95% interval, these two runs, panos resampled"),
               Line2D([], [], color=BLUE, alpha=0.16, lw=12,
                      label="right: 95% band for two V2 seeds (one-epoch runs)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8,
               handletextpad=1.4)
    fig.subplots_adjust(left=0.20, right=0.985, top=0.95, bottom=0.155)
    _save(fig, "per_split")


def fig_pools(rep):
    """Every one-epoch run on six summaries, at 0.30 and at its own best threshold. The panels
    share one y span, so 0.01 F1 is the same height everywhere."""
    plt = _plt()
    from matplotlib.lines import Line2D
    mk, span = _marks(), 0.095
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.2))
    for ax, name in zip(axes.flat, FIGURE_POOLS):
        reads = [rep["one_epoch"][name][r] for r in ("0.30", "max_f1")]
        every = [x for o in reads
                 for x in o["v2"]["per_run"] + o["dinov3"]["per_seed"] + [o["released"]]]
        mid = (min(every) + max(every)) / 2
        ax.set_ylim(mid - span / 2, mid + span / 2)
        ax.set_xlim(-0.6, 3.95)
        for x0, o in zip((0, 2.3), reads):
            ax.plot([x0 - 0.42, x0 + 0.42], [o["v2"]["mean"]] * 2, color=BLUE, lw=2, zorder=2)
            ax.plot([x0 + (i - 4) * 0.085 for i in range(9)], o["v2"]["per_run"][:9], zorder=3,
                    **mk["v2"])
            ax.plot(x0 + 0.5, o["v2"]["per_run"][9], zorder=3, **mk["runa_e1"])
            ax.plot([x0 + 0.82, x0 + 1.0, x0 + 1.18], o["dinov3"]["per_seed"], zorder=4,
                    **mk["dinov3"])
            ax.plot(x0 + 1.45, o["released"], zorder=3, **mk["released"])
        ax.axvline(1.67, color=GRID, lw=0.8)
        ax.set_xticks([0.5, 2.8], ["at 0.30", "at its best threshold"])
        ax.tick_params(axis="x", labelcolor=INK)
        ax.grid(axis="x", visible=False)
        ax.yaxis.set_major_locator(plt.MultipleLocator(0.02))
        ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.2f"))
        ax.set_title(f"{name}\n", loc="left", fontsize=9.5, fontweight="bold")
        ax.text(0, 1.025, f"DINOv3 minus V2, means: {reads[0]['gap']:+.3f}, "
                          f"{reads[1]['gap']:+.3f}", transform=ax.transAxes, fontsize=8,
                color=MUTED)
    handles = [Line2D([], [], label="DINOv3, seeds 42, 1, 2", **mk["dinov3"]),
               Line2D([], [], label="ConvNeXt V2, seeds 1 to 9", **mk["v2"]),
               Line2D([], [], label="ConvNeXt V2, Run A at epoch 1", **mk["runa_e1"]),
               Line2D([], [], color=BLUE, lw=2, label="mean of the ten V2 runs"),
               Line2D([], [], label="released checkpoint", **mk["released"])]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=8.5)
    fig.supylabel("F1 (every panel spans the same range)", fontsize=9, x=0.008)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.93, bottom=0.095, hspace=0.34, wspace=0.2)
    _save(fig, "one_epoch_pools")


def fig_epoch_curve(rep):
    """F1 against training epoch for the two seed-42 runs, at 0.30 and at the best threshold."""
    plt = _plt()
    from matplotlib.lines import Line2D
    mk, span = _marks(), 0.15
    fig, axes = plt.subplots(1, 4, figsize=(11, 4.1))
    for ax, name in zip(axes, CURVE_POOLS):
        every = []
        for labs, colour, kind in ((RUNA_EPOCHS, BLUE, "v2"), (A1_EPOCHS, VERMILLION, "dinov3")):
            for read, style in (("max_f1", "--"), ("0.30", "-")):
                ys = [rep["checkpoints"][lab]["cells"][name][read] for lab in labs]
                every += ys
                ax.plot(range(1, len(ys) + 1), ys, color=colour, lw=2 if style == "-" else 1.3,
                        ls=style, zorder=3)
                if read == "0.30":
                    ax.plot(range(1, len(ys) + 1), ys, zorder=4, **mk[kind])
        mid = (min(every) + max(every)) / 2
        ax.set_ylim(mid - span / 2, mid + span / 2)
        ax.set_xlim(0.5, 8.4)
        ax.set_xticks(range(1, 9))
        ax.yaxis.set_major_locator(plt.MultipleLocator(0.02))
        ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.2f"))
        ax.grid(axis="x", visible=False)
        ax.set_title(name, loc="left", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("epoch")
    axes[0].set_ylabel("F1")
    handles = [Line2D([], [], color=VERMILLION, lw=2, marker="^", ms=8.5, mec="white",
                      label="DINOv3 (A1), at 0.30"),
               Line2D([], [], color=VERMILLION, lw=1.3, ls="--", label="DINOv3, best threshold"),
               Line2D([], [], color=BLUE, lw=2, marker="o", mfc="white", mew=1.4, ms=6,
                      label="ConvNeXt V2 (Run A), at 0.30"),
               Line2D([], [], color=BLUE, lw=1.3, ls="--",
                      label="ConvNeXt V2, best threshold")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.subplots_adjust(left=0.062, right=0.99, top=0.92, bottom=0.23, wspace=0.24)
    _save(fig, "epoch_curve")


def crop(img, x, y, fov_deg=26.0, size=300):
    """A square window of an equirect around normalized ``(x, y)``, wrapping at the seam, with a
    ring on the ramp."""
    from PIL import Image, ImageDraw
    w, h = img.size
    half = int(round(w * fov_deg / 360 / 2))
    cx, cy = int(x * w), int(y * h)
    top = min(max(cy - half, 0), h - 2 * half)
    cols = np.arange(cx - half, cx + half) % w
    tile = Image.fromarray(np.asarray(img)[top:top + 2 * half][:, cols]).resize((size, size),
                                                                                Image.LANCZOS)
    u, v, r, draw = size / 2, (cy - top) / (2 * half) * size, 0.13 * size, ImageDraw.Draw(tile)
    for pad, colour in ((1.5, "black"), (0, "white")):
        box = (u - r - pad, v - r - pad, u + r + pad, v + r + pad)
        draw.ellipse(box, outline=colour, width=2 if colour == "white" else 5)
    return tile


def contact_sheet(rows, panos, path, cols=4, size=300, strip=24):
    """Numbered crops, each captioned with how many runs of each backbone found the ramp."""
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.load_default(size=15)
    n_rows = -(-len(rows) // cols)
    sheet = Image.new("RGB", (min(cols, len(rows)) * (size + 6) + 6,
                              n_rows * (size + strip + 6) + 6), "white")
    draw = ImageDraw.Draw(sheet)
    for i, r in enumerate(rows):
        (src,) = glob.glob(os.path.join(panos, glob.escape(r["pano"]) + ".*"))
        with open(src, "rb") as f:
            blob = f.read()
        if hashlib.sha256(blob).hexdigest() != r["pano_sha256"]:
            raise SystemExit(f"{src}: not the pano in imagery_manifest.json")
        tile = crop(Image.open(io.BytesIO(blob)).convert("RGB"), r["x"], r["y"], size=size)
        x, y = 6 + (i % cols) * (size + 6), 6 + (i // cols) * (size + strip + 6)
        sheet.paste(tile, (x, y + strip))
        draw.text((x + 2, y + 3), f"{r['crop']}. DINOv3 {r['dinov3_found']} of 3,  "
                                  f"V2 {r['v2_found']} of 9", fill=INK, font=font)
    sheet.save(path, quality=88)
    print(f"wrote {os.path.relpath(path, REPO)}")


def cmd_figures(args):
    """Draw every figure from the committed results.json."""
    rep = json.loads(read_text(RESULTS))
    for draw in (fig_per_split, fig_pools, fig_epoch_curve):
        draw(rep)
    if not args.examples:
        return 0
    if not args.panos:
        print("example sheets skipped: they need --panos, the laurens_mapillary panoramas")
        return 0
    for sheet in ("dinov3_only", "v2_only"):
        rows = [r for r in rep["found_by"]["examples"] if r["sheet"] == sheet]
        contact_sheet(rows, args.panos, os.path.join(FIG_DIR, f"examples_{sheet}.jpg"))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", nargs="?", choices=("build", "figures"), default="build")
    ap.add_argument("--check", action="store_true",
                    help="rebuild everything and exit 1 if a committed output differs")
    ap.add_argument("--examples", action="store_true", help="figures: also the example sheets")
    ap.add_argument("--panos", help="figures: folder with the laurens_mapillary panoramas")
    args = ap.parse_args(argv)
    if args.check and args.command != "build":
        ap.error("--check goes with build")
    return (cmd_figures if args.command == "figures" else cmd_build)(args)


if __name__ == "__main__":
    sys.exit(main())
