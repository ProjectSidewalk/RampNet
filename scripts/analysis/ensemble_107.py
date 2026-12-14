"""Do the ConvNeXt V2 and DINOv3 arms err differently, and which second member is better? (#107)

Exploratory, CPU only. Every rule here is fixed by the frozen plan, committed verbatim as
``docs/data/ensemble_107/PLAN_FROZEN.md`` before any fused number was computed; section numbers
below are that file's. Two endpoints on pair max-F1, raw-mean fusion of two peak lists:

* ``D_div`` = mean(VD) - (mean(VV) + mean(DD)) / 2   (Q1: do the arms make different errors?)
* ``D_mix`` = mean(VD) - mean(DD)                    (Q2: is a V or another D the better partner?)

D = three one-epoch DINOv3 seeds, V = nine one-epoch ConvNeXt V2 seeds. The letters A / B / N / I
are computed by :func:`decide` from section 6.

Usage::

    python scripts/analysis/ensemble_107.py gates     # section 8 gates 1-5; prints no pair score
    python scripts/analysis/ensemble_107.py           # gates, then results.json/.md and the CSVs
    python scripts/analysis/ensemble_107.py --check   # rebuild in memory, compare bytes
    python scripts/analysis/ensemble_107.py figures   # docs/figures/ensemble_107/ from results.json

The pair fusion on its own::

    >>> fuse([(0.5, 0.5, 0.75)], [(0.5, 0.5, 0.25)])        # linked: mean, at the higher's position
    [(0.5, 0.5, 0.5)]
    >>> fuse([(0.5, 0.5, 0.75)], [])                        # alone: half the score
    [(0.5, 0.5, 0.375)]
"""
import argparse
import csv
import datetime
import hashlib
import io
import itertools
import json
import math
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import benchmark_power_135 as bp  # noqa: E402
from aug_finetune_82 import N_REPS, SEED, _scored  # noqa: E402
from control_arm_263 import POOLS as CA_POOLS  # noqa: E402
from control_arm_263 import SPLITS  # noqa: E402
from operating_point_curve import read_cache  # noqa: E402
from rampnet.detection_eval import (  # noqa: E402
    PANO_SCALE_X, PANO_SCALE_Y, _is_true, radius_sq_for)
from rampnet.geometry import dist_sq  # noqa: E402
from rampnet.metrics import greedy_match  # noqa: E402

OUT_DIR = os.path.join(REPO, "docs", "data", "ensemble_107")
FIG_DIR = os.path.join(REPO, "docs", "figures", "ensemble_107")
PLAN_SHA256 = "3fd346fff159f7e4d38ddf1dac7a45f73ffa2d15286ec6766841cb0b840cc64e"

# --- section 2: members, families, pools ------------------------------------------------------
D = ("a1_e1", "a1s1_e1", "a1s2_e1")
V = tuple(f"rampnet_s{i}" for i in range(1, 10))
MEMBERS = D + V
PLACEBO, RELEASED = "runa_e1", "released"
LABELS = MEMBERS + (PLACEBO, RELEASED)
#: Cross pairs that share a seed number, and so a sample order: printed beside the VD family.
SEED_MATCHED = (("a1s1_e1", "rampnet_s1"), ("a1s2_e1", "rampnet_s2"))


def families(d=D, v=V):
    """{"VV", "VD", "DD"} -> list of pairs, for any subset of the seeds (leave-one-out)."""
    return {"VV": list(itertools.combinations(v, 2)),
            "VD": [(a, b) for a in d for b in v if (a, b) not in SEED_MATCHED],
            "DD": list(itertools.combinations(d, 2))}


FAMILY_PAIRS = [p for f in families().values() for p in f]                       # 64
SIDE = {"seed-matched VD": list(SEED_MATCHED),
        "released+D": [(a, RELEASED) for a in D],
        "runa_e1+V": [(b, PLACEBO) for b in V],
        "runa_e1+D": [("a1s1_e1", PLACEBO), ("a1s2_e1", PLACEBO)]}
ALL_PAIRS = FAMILY_PAIRS + [p for f in SIDE.values() for p in f]

_OPEN4 = next(m for n, m in CA_POOLS.items() if n.startswith("open-rig 4"))
ALL14, OPEN4, GOLD, OTHER9 = "all 14", "open-rig 4", "manual_gold", "other 9"
#: Splits inside every pool stay in SPLITS order (section 4).
POOLS = {ALL14: SPLITS,
         OPEN4: tuple(c for c in SPLITS if c in _OPEN4),
         GOLD: ("manual_gold",),
         OTHER9: tuple(c for c in SPLITS if c not in _OPEN4 and c != "manual_gold")}

# --- sections 3, 4, 6: constants ----------------------------------------------------------------
R_F = 13.0
R = math.sqrt(radius_sq_for())                      # the scorer's match radius, 22.528 px
SCORE_FLOOR = 0.05
BAR = 0.005
NULL_FLOOR = {ALL14: 0.001, OPEN4: 0.006, GOLD: 0.001, OTHER9: 0.001}
CHUNK = 500
WORKERS = 4
SENSITIVITY = {"r_f = R/2 (11.264 px)": (R / 2, "mean"), "r_f = R (22.528 px)": (R, "mean"),
               "rule U (max)": (R_F, "max")}

# --- section 8, gate 1 and gate 3 ---------------------------------------------------------------
GATE1 = {"a1_e1": 0.8626, "a1s1_e1": 0.8589, "a1s2_e1": 0.8625, RELEASED: 0.8501, PLACEBO: 0.8508,
         "V mean": 0.8432, "V sd": 0.0051, "V max": 0.8512, "n_panos": 2539, "n_gt": 7627}
DINO_BRANCH = "origin/exp/dinov3-convnext-107"
#: (files, sha256 of the sorted "<git blob id>  <path>" lines) of the files taken from it.
COPIED_BLOBS = (101, "1a33debbc15ad30a2dc49b5b788e482578755756637605a4e4bbaae8c5c9f776")


def rnd(v, nd=10):
    """The stored value. Ten digits, because the tables and figures print 3 or 4 of them: five
    rounded twice (5922 / 7627 = 0.776452 was stored as 0.77645 and printed as 0.7764)."""
    return None if v is None or not math.isfinite(v) else round(float(v), nd) + 0.0


def name_of(pair):
    return "+".join(pair)


# ---------------------------------------------------------------------------------------------- #
# Section 3: fusion of a pair
# ---------------------------------------------------------------------------------------------- #
def fuse(a, b, r_f=R_F, rule="mean"):
    """Fuse two peak lists ``[(x, y, score)]`` (normalized) into one.

    Links are every cross pair closer than ``r_f`` px in the 1024 x 512 frame (seam-wrapped),
    accepted nearest first, each peak in at most one. A linked pair becomes one peak at the
    higher-scoring member's position (tie: ``a``'s); ``rule`` "mean" scores it ``(s_a + s_b) / 2``
    and an unlinked peak ``s / 2``, "max" scores them ``max(s_a, s_b)`` and ``s``.
    Use :func:`fuse_labelled` so that the member order is fixed by label.
    """
    a = [p for p in a if p[2] >= SCORE_FLOOR]
    b = [p for p in b if p[2] >= SCORE_FLOOR]
    links = []
    for i, (ax, ay, sa) in enumerate(a):
        for j, (bx, by, sb) in enumerate(b):
            d2 = dist_sq(ax, ay, bx, by, PANO_SCALE_X, PANO_SCALE_Y, True)
            if d2 < r_f * r_f:
                # The plan's key is (distance, -max score, x_a, y_a). b's position is appended
                # because one a-peak can sit exactly between two b-peaks of lower score.
                links.append((d2, -max(sa, sb), ax, ay, bx, by, i, j))
    mate, used = {}, set()
    for *_, i, j in sorted(links):
        if i not in mate and j not in used:
            mate[i] = j
            used.add(j)
    alone = 0.5 if rule == "mean" else 1.0
    out = []
    for i, (ax, ay, sa) in enumerate(a):
        if i not in mate:
            out.append((ax, ay, sa * alone))
            continue
        bx, by, sb = b[mate[i]]
        x, y = (ax, ay) if sa >= sb else (bx, by)
        out.append((x, y, (sa + sb) / 2 if rule == "mean" else max(sa, sb)))
    out += [(x, y, s * alone) for j, (x, y, s) in enumerate(b) if j not in used]
    return out


def fuse_labelled(label_a, a, label_b, b, r_f=R_F, rule="mean"):
    """:func:`fuse` with the members put in label order, so swapping them changes nothing."""
    return fuse(a, b, r_f, rule) if label_a <= label_b else fuse(b, a, r_f, rule)


def fuse_split(data, pair, split, r_f=R_F, rule="mean"):
    """Fused pano dicts of one pair on one split, with gate 4 asserted on every list."""
    out = []
    for pa, pb in zip(data[(pair[0], split)], data[(pair[1], split)]):
        assert pa["pano"] == pb["pano"]
        f = fuse_labelled(pair[0], pa["preds"], pair[1], pb["preds"], r_f, rule)
        na, nb = len(pa["preds"]), len(pb["preds"])
        assert max(na, nb) <= len(f) <= na + nb, (pair, split, pa["pano"], "gate 4: length")
        assert all(math.isfinite(p[2]) for p in f), (pair, split, pa["pano"], "gate 4: finite")
        out.append({"pano": pa["pano"], "preds": f, "gt": pa["gt"]})
    return out


# ---------------------------------------------------------------------------------------------- #
# Scoring helpers (the repo scorer, unchanged)
# ---------------------------------------------------------------------------------------------- #
def max_f1(s):
    ones = np.ones((1, len(s.pids)))
    return float(bp.max_f1(s, ones, ones @ s.n_gt)[0])


def f1_at(s, t):
    return float(bp.metrics(s, np.ones((1, len(s.pids))), t)[2][0])


def best_threshold(s):
    """The highest threshold at which ``s`` reaches its max-F1."""
    ts = np.unique(s.conf)[::-1]

    def at_or_above(c):
        return len(c) - np.searchsorted(np.sort(c), ts)
    p = at_or_above(s.conf[s.is_tp]) / at_or_above(s.conf)
    r = at_or_above(s.conf[s.is_tp & s.recall_ok[s.det_pano]]) / s.n_gt.sum()
    t = float(ts[int(np.argmax(bp._f1(p, r)))])
    assert abs(f1_at(s, t) - max_f1(s)) < 1e-9
    return t


def cut_for_hits(s, k):
    """The highest threshold at which ``s`` finds at least ``k`` ramps, or None if it never does."""
    h = np.sort(s.hit_gt)[::-1]
    return float(h[k - 1]) if 1 <= k <= len(h) and np.isfinite(h[k - 1]) else None


def endpoints(value, d=D, v=V):
    """``(D_div, D_mix)`` from {pair: scalar or array}, over the seeds ``d`` and ``v``."""
    m = {k: np.mean([value[p] for p in ps], axis=0) for k, ps in families(d, v).items()}
    return m["VD"] - (m["VV"] + m["DD"]) / 2, m["VD"] - m["DD"]


def leave_one_out(value):
    """Both endpoints with each D seed, then each V seed, left out in turn."""
    out = {"D_div": {}, "D_mix": {}}
    for drop in MEMBERS:
        e = endpoints(value, [x for x in D if x != drop], [x for x in V if x != drop])
        for k, x in zip(("D_div", "D_mix"), e):
            out[k][drop] = float(x)
    return out


def bootstrap(stacked, sizes, n_reps=N_REPS):
    """{pair: max-F1 per draw}; one stratified weight matrix shared by every pair (section 4)."""
    rng = np.random.default_rng(SEED)
    draws = {p: [] for p in FAMILY_PAIRS}
    with ThreadPoolExecutor(WORKERS) as ex:
        for done in range(0, n_reps, CHUNK):
            w = bp.bootstrap_weights(rng, sizes, min(CHUNK, n_reps - done))
            got = ex.map(lambda p: bp.max_f1(stacked[p], w, w @ stacked[p].n_gt), FAMILY_PAIRS)
            for p, x in zip(FAMILY_PAIRS, got):
                draws[p].append(x)
    return {p: np.concatenate(x) for p, x in draws.items()}


def pool_endpoints(stacked, f1, sizes, n_reps=N_REPS):
    """{"D_div" | "D_mix": observed, pano interval and leave-one-out values}, unrounded."""
    loo, draws, ends = leave_one_out(f1), bootstrap(stacked, sizes, n_reps), {}
    for k, o, dr in zip(("D_div", "D_mix"), endpoints(f1), endpoints(draws)):
        lo, hi = np.percentile(dr, [2.5, 97.5])
        ends[k] = {"observed": float(o), "ci_lo": float(lo), "ci_hi": float(hi),
                   "loo_d": [loo[k][m] for m in D], "loo_v": [loo[k][m] for m in V]}
    return ends


# ---------------------------------------------------------------------------------------------- #
# Section 6: the outcome table
# ---------------------------------------------------------------------------------------------- #
SENTENCES = {
    "A": "At one epoch and equal weight, a V+D pair beat two DINOv3 seeds on this benchmark.",
    "B": "Cross-arm pairs gained more from pairing than same-arm pairs; a mixed pair was not "
         "shown to beat two DINOv3 seeds.",
    "N": "Cross-arm pairs were no more complementary than same-arm seed pairs, to within 0.005 F1.",
    "I": "This benchmark and these 12 checkpoints do not settle it."}
NEXT = {"B": "No next step.", "N": "The question closes.", "I": "No next step."}


def decide(div, mix, floor, placebo_inside, sensitivity=None, gold_mix=None):
    """The section 6 letter for one pool.

    ``div`` and ``mix`` are ``{"observed", "ci_lo", "ci_hi", "loo_d": [3 values]}``, unrounded.
    ``sensitivity`` is ``{row: (D_div, D_mix)}`` and is passed for the all-14 pool only;
    ``gold_mix`` is ``D_mix`` on manual_gold, which decides what an A proposes.
    """
    cond = {"A": {"D_mix >= 0.005": mix["observed"] >= BAR,
                  "interval above 0": mix["ci_lo"] > 0,
                  "D_mix > 0 in all 3 leave-one-D-out": min(mix["loo_d"]) > 0},
            "B": {"D_div >= 0.005": div["observed"] >= BAR,
                  f"interval above {floor}": div["ci_lo"] > floor,
                  "D_div > 0 in all 3 leave-one-D-out": min(div["loo_d"]) > 0},
            "N": {"interval below 0.005": div["ci_hi"] < BAR,
                  "D_div < 0.005 in all 3 leave-one-D-out": max(div["loo_d"]) < BAR}}
    notes = []
    letter = next((k for k in "ABN" if all(cond[k].values())), "I")
    if letter == "B" and not placebo_inside:
        letter = "I"
        notes.append("B's other conditions hold, but the placebo is outside the VV range")
    cond["B"]["placebo inside the VV range"] = bool(placebo_inside)
    before = letter
    for row, (s_div, s_mix) in (sensitivity or {}).items():
        void = {"A": s_mix <= 0 or abs(s_mix - mix["observed"]) > BAR,
                "B": s_div <= 0 or abs(s_div - div["observed"]) > BAR,
                "N": s_div >= BAR, "I": False}[before]
        if void:
            letter = "I"
            notes.append(f"{before} voided by the sensitivity row {row}")
    sentence, nxt = SENTENCES[letter], NEXT.get(letter)
    if letter == "A":
        if gold_mix is not None and gold_mix > 0:
            nxt = "Propose a GPU pilot to the PI."
        else:
            sentence += " The gain may come from ground truth anchored on the V2 model."
            nxt = "Propose nothing."
    return {"letter": letter, "letter_before_sensitivity": before, "sentence": sentence,
            "next": nxt, "notes": notes, "conditions": cond}


# ---------------------------------------------------------------------------------------------- #
# Inputs and gates
# ---------------------------------------------------------------------------------------------- #
def cache_path(label, split):
    """Repo-relative path of one member's cache on one split."""
    if label == RELEASED:
        return f"analysis_out/control_arm_263/caches/released/{split}.json"
    if label in V:
        p = f"docs/data/dinov3_107/caches_seedvar/{label}_best/{split}.json"
        return p if os.path.exists(os.path.join(REPO, p)) else \
            f"docs/data/seed_variance_51_135/{label}/{split}.json"
    return f"docs/data/dinov3_107/caches/{label}/{split}.json"


def input_paths():
    out = [cache_path(lab, c) for lab in LABELS for c in SPLITS]
    return sorted(out + [f"benchmark/{c}/verdicts.json" for c in SPLITS if c != "manual_gold"])


def _bytes(rel):
    with open(os.path.join(REPO, rel), "rb") as f:
        return f.read()


def load():
    """{(label, split): [pano dict]} sorted by pano id, the scorer's own order."""
    return {(lab, c): sorted(read_cache(os.path.join(REPO, cache_path(lab, c)))[0],
                             key=lambda p: p["pano"]) for lab in LABELS for c in SPLITS}


def load_origins():
    """{split: {pano: number of confirmed detections}}: ``build_ground_truth`` puts those first
    in ``gt_points`` and the reviewer's marks after them. manual_gold has no such split."""
    out = {}
    for c in SPLITS:
        if c != "manual_gold":
            v = json.loads(_bytes(f"benchmark/{c}/verdicts.json").decode("utf-8"))["panos"]
            out[c] = {pid: sum(map(_is_true, e["dets"])) for pid, e in v.items()}
    return out


def gate_singles(stacked):
    """Gate 1, from the stacked all-14 singles."""
    f = {lab: f1_at(stacked[lab], 0.30) for lab in LABELS}
    vs = [f[x] for x in V]
    got = {lab: f[lab] for lab in D + (RELEASED, PLACEBO)}
    got.update({"V mean": np.mean(vs), "V sd": np.std(vs, ddof=1), "V max": max(vs)})
    got = {k: round(float(x), 4) for k, x in got.items()}
    got.update(n_panos=len(stacked[D[0]].pids), n_gt=int(stacked[D[0]].n_gt.sum()))
    assert got == GATE1, f"gate 1: {got} != {GATE1}"
    return got


def gate_same_gt(data):
    """Gate 2: pano ids and embedded GT identical across the 14 labels on every split."""
    for c in SPLITS:
        ref = [(p["pano"], p["gt"]) for p in data[(LABELS[0], c)]]
        for lab in LABELS[1:]:
            assert [(p["pano"], p["gt"]) for p in data[(lab, c)]] == ref, f"gate 2: {lab} {c}"


def gate_blobs():
    """Gate 3: the copied files are the DINOv3 branch's blobs (re-read from it when fetched)."""
    lines = []
    for p in input_paths():
        if p.startswith("docs/data/dinov3_107/"):
            raw = _bytes(p)
            blob = hashlib.sha1(b"blob %d" % len(raw) + bytes(1) + raw).hexdigest()
            lines.append(f"{blob}  {p}")
    got = (len(lines), hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest())
    assert got == COPIED_BLOBS, f"gate 3: {got} != {COPIED_BLOBS}"
    ls = subprocess.run(["git", "ls-tree", "-r", DINO_BRANCH, "docs/data/dinov3_107/"], cwd=REPO,
                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if ls.returncode == 0:
        theirs = {x.split("\t")[1]: x.split()[2] for x in ls.stdout.decode().splitlines()}
        assert all(theirs.get(x[42:]) == x[:40] for x in lines), f"gate 3: {DINO_BRANCH} moved"
        return "compared with the branch"
    return "compared with the pinned digest (branch not fetched)"


def same_scored(a, b):
    return a.pids == b.pids and all(
        np.array_equal(getattr(a, k), getattr(b, k))
        for k in ("conf", "is_tp", "det_pano", "n_gt", "recall_ok", "hit_gt", "gt_x"))


def gate_copy(data, singles):
    """Gate 5: a model paired with itself reproduces its own Scored arrays, both rules."""
    for lab, c in itertools.product(LABELS, SPLITS):
        for rule in ("mean", "max"):
            s = _scored(c, fuse_split(data, (lab, lab), c, rule=rule), radius_sq_for())
            assert same_scored(s, singles[(lab, c)]), f"gate 5: {lab} {c} {rule}"


def gate_lists(data):
    """Gate 4 on every list the study will score; :func:`fuse_split` asserts it."""
    for pair, c in itertools.product(ALL_PAIRS, SPLITS):
        fuse_split(data, pair, c)
    for (r_f, rule), pair, c in itertools.product(SENSITIVITY.values(), FAMILY_PAIRS, SPLITS):
        fuse_split(data, pair, c, r_f, rule)


def run_gates(data, singles, stacked):
    """Gates 1 to 5, plus the plan's hash. Raises on the first failure; prints no pair score."""
    assert hashlib.sha256(_bytes("docs/data/ensemble_107/PLAN_FROZEN.md")).hexdigest() == \
        PLAN_SHA256, "the frozen plan was edited"
    g1 = gate_singles(stacked)
    gate_same_gt(data)
    print(f"  gate 3: {gate_blobs()}")
    gate_lists(data)
    gate_copy(data, singles)
    return {"1 single-model F1 at 0.30, all 14": g1,
            "2 pano ids and GT identical across 14 labels": True,
            "3 copied files": {"n": COPIED_BLOBS[0], "blob_list_sha256": COPIED_BLOBS[1]},
            "4 fused lists finite and within length bounds": True,
            "5 copy reproduces itself under the mean and U": True}


# ---------------------------------------------------------------------------------------------- #
# Section 5: explanatory reads
# ---------------------------------------------------------------------------------------------- #
def rstar_cuts(stacked):
    """(hits at R*, {label: threshold}): R* is the lowest member recall at raw 0.30."""
    k = min(int((stacked[m].hit_gt >= 0.30).sum()) for m in MEMBERS)
    cuts = {lab: cut_for_hits(stacked[lab], k) for lab in MEMBERS + (PLACEBO,)}
    assert all(t is not None for t in cuts.values()), "a model never reaches R*"
    return k, cuts


def joint_miss(stacked, cuts):
    """{pair: P(both miss) / (P(a misses) P(b misses))} for the family and placebo pairs."""
    miss = {lab: stacked[lab].hit_gt < t for lab, t in cuts.items()}
    return {(a, b): float((miss[a] & miss[b]).mean() / (miss[a].mean() * miss[b].mean()))
            for a, b in FAMILY_PAIRS + SIDE["runa_e1+V"]}


def placebo_read(jm):
    """(mean of the 9 placebo ratios, lowest VV, highest VV, inside?)."""
    vv = [jm[p] for p in families()["VV"]]
    m = float(np.mean([jm[p] for p in SIDE["runa_e1+V"]]))
    return m, min(vv), max(vv), min(vv) <= m <= max(vv)


def threshold_move(stacked, f1):
    """Section 5's "ensemble against a threshold move" line for DD, VD and released+D."""
    out = {}
    for fam, pairs in (("DD", families()["DD"]), ("VD", families()["VD"]),
                       ("released+D", SIDE["released+D"])):
        move, best, skipped = [], [], 0
        for p in pairs:
            ref = max(p, key=lambda lab: f1[lab])
            best.append(f1[p] - f1[ref])
            hits = int((stacked[p].hit_gt >= best_threshold(stacked[p])).sum())
            t = cut_for_hits(stacked[ref], hits)
            if t is None:
                skipped += 1
            else:
                move.append(f1[p] - f1_at(stacked[ref], t))
        m = float(np.mean(move)) if move else None
        out[fam] = {"minus_reference_at_matched_recall": rnd(m),
                    "above_0": None if m is None else m > 0, "n_pairs": len(pairs),
                    "n_unreachable": skipped, "minus_reference_max_f1": rnd(np.mean(best))}
    return out


ORIGINS = ("confirmed V2 detection", "reviewer mark", "manual_gold")


def gt_rows(data, origins, splits):
    """One (split, pano, index, x, y, origin) per recall-counted GT, in ``Scored.hit_gt`` order."""
    rows = []
    for c in splits:
        for p in data[(D[0], c)]:
            if p["gt"].fn_confirmed:
                for i, (x, y) in enumerate(p["gt"].gt_points):
                    o = ORIGINS[2] if c == "manual_gold" else \
                        ORIGINS[0] if i < origins[c][p["pano"]] else ORIGINS[1]
                    rows.append((c, p["pano"], i, x, y, o))
    return rows


def found_counts(stacked, cuts):
    """(k of 9 V, j of 3 D) that find each GT ramp at their R* thresholds."""
    return tuple(np.sum([stacked[m].hit_gt >= cuts[m] for m in fam], axis=0) for fam in (V, D))


def found_by_k(rows, kv, kd):
    """{origin: 10 x 4 table of GT counts}, rows k of 9 V, columns j of 3 D."""
    org = np.array([r[5] for r in rows])
    return {o: [[int(((kv == k) & (kd == j) & (org == o)).sum()) for j in range(4)]
                for k in range(10)] for o in ORIGINS if (org == o).any()}


def unmatched_peaks(pano, t, rsq):
    """Peaks at or above ``t`` that are neither matched nor in an ignore zone."""
    preds = sorted((p for p in pano["preds"] if p[2] >= t), key=lambda p: -p[2])
    got = greedy_match([p[:2] for p in preds], pano["gt"].gt_points, rsq, PANO_SCALE_X,
                       PANO_SCALE_Y, True)
    return [p for p, (k, _) in zip(preds, got) if k < 0 and not any(
        dist_sq(*p[:2], *q, PANO_SCALE_X, PANO_SCALE_Y, True) < rsq
        for q in pano["gt"].ignore_points)]


def near(p, q):
    return dist_sq(p[0], p[1], q[0], q[1], PANO_SCALE_X, PANO_SCALE_Y, True) < R_F ** 2


def audit_lists(data, rows, kv, kd, cuts, stacked):
    """The three CSV bodies of section 5. "No V peak" means none at the 0.05 cache floor."""
    head = ("pano", "gt_index", "x", "y", "gt_origin", "n_v_found", "n_d_found")
    gt = [(f"{c}/{pid}", i, rnd(x, 6), rnd(y, 6), o, int(a), int(b))
          for (c, pid, i, x, y, o), a, b in zip(rows, kv, kd)]
    d_only = [g for g in gt if g[5] == 0 and g[6] >= 2]
    v_only = [g for g in gt if g[6] == 0 and g[5] >= 2]
    rsq, peaks, count = radius_sq_for(), [], dict.fromkeys(D, 0)
    for c in SPLITS:
        for i, p in enumerate(data[(D[0], c)]):
            un = {m: unmatched_peaks(data[(m, c)][i], cuts[m], rsq) for m in D}
            for m in D:
                count[m] += len(un[m])
            left = sorted(((m, q) for m in D for q in un[m]), key=lambda t: (-t[1][2], t[0]))
            v_peaks = [q for m in V for q in data[(m, c)][i]["preds"]]
            while left:
                _, q = left[0]
                seeds = sorted({m for m, z in left if near(z, q)})
                left = [t for t in left if not near(t[1], q)]
                if len(seeds) >= 2 and not any(near(q, z) for z in v_peaks):
                    peaks.append((f"{c}/{p['pano']}", rnd(q[0], 6), rnd(q[1], 6), len(seeds),
                                  " ".join(seeds), rnd(q[2])))
    for m in D:         # the position-keeping matcher agrees with the scorer's counts
        s = stacked[m]
        assert count[m] == int((~s.is_tp & (s.conf >= cuts[m])).sum()), m
    return {"audit_gt_missed_by_all_v.csv": (head, d_only),
            "audit_gt_missed_by_all_d.csv": (head, v_only),
            "audit_unmatched_d_peaks.csv":
                (("pano", "x", "y", "n_d", "d_seeds", "max_score"), peaks)}


# ---------------------------------------------------------------------------------------------- #
# Build
# ---------------------------------------------------------------------------------------------- #
def analyse(data, origins, n_reps=N_REPS, gate=None, log=lambda s: None):
    """``(results dict, {csv name: (header, rows)})`` from loaded caches.

    ``gate(data, singles, stacked all-14 singles)`` runs before any pair is scored.
    """
    rsq = radius_sq_for()
    table = {(lab, c): _scored(c, data[(lab, c)], rsq) for lab in LABELS for c in SPLITS}

    def stack(key, splits):
        return bp.stack([table[(key, c)] for c in splits])

    gates = gate(data, dict(table), {lab: stack(lab, SPLITS) for lab in LABELS}) if gate else None
    log("gates passed" if gate else "no gates (synthetic input)")
    for p, c in itertools.product(ALL_PAIRS, SPLITS):
        table[(p, c)] = _scored(c, fuse_split(data, p, c), rsq)
    log("pairs fused and scored")

    sens = {}
    for row, (r_f, rule) in SENSITIVITY.items():
        val = {p: max_f1(bp.stack([_scored(c, fuse_split(data, p, c, r_f, rule), rsq)
                                   for c in SPLITS])) for p in FAMILY_PAIRS}
        sens[row] = tuple(float(x) for x in endpoints(val))
    log("sensitivity rows done")

    pools, raw, csvs = {}, {}, {}
    fig_pairs, fig_ends, fig_miss = [], [], []
    for pool, splits in POOLS.items():
        st = {k: stack(k, splits) for k in LABELS + tuple(ALL_PAIRS)}
        f1 = {k: max_f1(s) for k, s in st.items()}
        ends = pool_endpoints(st, f1, [len(data[(D[0], c)]) for c in splits], n_reps)
        hits, cuts = rstar_cuts(st)
        jm = joint_miss(st, cuts)
        p_mean, p_lo, p_hi, inside = placebo_read(jm)
        raw[pool] = {"ends": ends, "inside": inside}

        fam = {}
        for name, pairs in {**families(), **SIDE}.items():
            x = [f1[p] for p in pairs]
            fam[name] = {"n_pairs": len(x), "mean": rnd(np.mean(x)), "min": rnd(min(x)),
                         "max": rnd(max(x))}
            fig_pairs += [(pool, name, name_of(p), rnd(f1[p])) for p in pairs]
        for name, labs in (("single V", V), ("single D", D), ("single released", (RELEASED,)),
                           ("single runa_e1", (PLACEBO,))):
            fig_pairs += [(pool, name, lab, rnd(f1[lab])) for lab in labs]
        miss = {}
        for name, pairs in {**families(), "runa_e1+V": SIDE["runa_e1+V"]}.items():
            x = [jm[p] for p in pairs]
            miss[name] = {"mean": rnd(np.mean(x)), "min": rnd(min(x)), "max": rnd(max(x))}
            fig_miss += [(pool, name, name_of(p), rnd(jm[p])) for p in pairs]
        for k, e in ends.items():
            fig_ends.append((pool, k) + tuple(map(rnd, (e["observed"], e["ci_lo"], e["ci_hi"],
                                                        *e["loo_d"]))))
        n_gt = int(st[D[0]].n_gt.sum())
        released_d = np.mean([f1[p] for p in SIDE["released+D"]])
        single_d = np.mean([f1[m] for m in D])
        entry = {"splits": list(splits), "n_panos": len(st[D[0]].pids), "n_gt": n_gt,
                 "singles_max_f1": {lab: rnd(f1[lab]) for lab in LABELS},
                 "singles_f1_at_030": {lab: rnd(f1_at(st[lab], 0.30)) for lab in LABELS},
                 "single_D_mean": rnd(single_d),
                 "single_V_mean": rnd(np.mean([f1[m] for m in V])),
                 "pair_max_f1": {name_of(p): rnd(f1[p]) for p in ALL_PAIRS},
                 "families": fam,
                 "released+D_minus_DD":
                     rnd(released_d - np.mean([f1[p] for p in families()["DD"]])),
                 "released+D_minus_single_D": rnd(released_d - single_d),
                 "endpoints": {k: {"observed": rnd(e["observed"]), "ci_lo": rnd(e["ci_lo"]),
                                   "ci_hi": rnd(e["ci_hi"]),
                                   "leave_one_d_out": dict(zip(D, map(rnd, e["loo_d"]))),
                                   "leave_one_v_out": dict(zip(V, map(rnd, e["loo_v"])))}
                               for k, e in ends.items()},
                 "r_star": rnd(hits / n_gt),
                 "r_star_thresholds": {lab: rnd(t) for lab, t in cuts.items()},
                 "joint_miss_ratio": miss,
                 "placebo": {"mean": rnd(p_mean), "vv_range": [rnd(p_lo), rnd(p_hi)],
                             "inside": inside},
                 "threshold_move": threshold_move(st, f1)}
        if pool in (ALL14, OPEN4):
            rows = gt_rows(data, origins, splits)
            kv, kd = found_counts(st, cuts)
            assert len(rows) == len(kv)
            entry["found_by_k"] = found_by_k(rows, kv, kd)
            if pool == ALL14:
                csvs.update(audit_lists(data, rows, kv, kd, cuts, st))
        pools[pool] = entry
        log(f"{pool} done")
    for pool in POOLS:
        e = raw[pool]["ends"]
        pools[pool]["outcome"] = decide(
            e["D_div"], e["D_mix"], NULL_FLOOR[pool], raw[pool]["inside"],
            sens if pool == ALL14 else None, raw[GOLD]["ends"]["D_mix"]["observed"])
    csvs["figure_pairs.csv"] = (("pool", "family", "pair", "max_f1"), fig_pairs)
    csvs["figure_endpoints.csv"] = (("pool", "endpoint", "observed", "ci_lo", "ci_hi")
                                    + tuple(f"without_{m}" for m in D), fig_ends)
    csvs["figure_joint_miss.csv"] = (("pool", "family", "pair", "ratio"), fig_miss)
    base = raw[ALL14]["ends"]
    rep = {"protocol": {"plan": "docs/data/ensemble_107/PLAN_FROZEN.md",
                        "plan_sha256": PLAN_SHA256, "r_f_px": R_F, "score_floor": SCORE_FLOOR,
                        "bar": BAR, "null_floor": NULL_FLOOR, "n_reps": n_reps, "seed": SEED,
                        "D": list(D), "V": list(V),
                        "excluded_seed_matched": [name_of(p) for p in SEED_MATCHED]},
           "gates": gates,
           "outcome": {"pool": ALL14, **pools[ALL14]["outcome"]},
           "sensitivity_all_14": {row: {"D_div": rnd(a), "D_mix": rnd(b),
                                        "D_div_moved": rnd(a - base["D_div"]["observed"]),
                                        "D_mix_moved": rnd(b - base["D_mix"]["observed"])}
                                  for row, (a, b) in sens.items()},
           "pools": pools}
    return rep, csvs


def _pm(x, nd=4):
    return "n/a" if x is None else f"{x:+.{nd}f}"


def render_md(rep):
    """results.md: the tables docs/ensemble_107.md quotes."""
    ps, o = rep["pools"], rep["outcome"]
    L = ["# Ensemble study of the two arms (#107): generated tables", "",
         "Written by `scripts/analysis/ensemble_107.py`; do not edit. D = DINOv3 one-epoch seeds, "
         "V = ConvNeXt V2 one-epoch seeds. Values are pair max-F1 unless a table says otherwise.",
         "", f"**All-14 outcome: {o['letter']}.** {o['sentence']} {o['next']}", "",
         "## Endpoints and outcome", "",
         "| pool | panos / GT | VV (36) | VD (25) | DD (3) | D_div [95% pano interval] | "
         "D_mix [95% pano interval] | outcome |", "|---|---|---|---|---|---|---|---|"]
    for pool, e in ps.items():
        f, en = e["families"], e["endpoints"]
        ci = [f"{_pm(x['observed'])} [{_pm(x['ci_lo'])}, {_pm(x['ci_hi'])}]"
              for x in (en["D_div"], en["D_mix"])]
        L.append(f"| {pool} | {e['n_panos']:,} / {e['n_gt']:,} | {f['VV']['mean']:.4f} | "
                 f"{f['VD']['mean']:.4f} | {f['DD']['mean']:.4f} | {ci[0]} | {ci[1]} | "
                 f"{e['outcome']['letter']} |")
    L += ["", "All 14 is the result. The other three pools are three extra chances at a letter.", "",
          "| pool | outcome | sentence | notes |", "|---|---|---|---|"]
    L += [f"| {p} | {e['outcome']['letter']} | {e['outcome']['sentence']} {e['outcome']['next']} | "
          f"{'; '.join(e['outcome']['notes']) or 'none'} |" for p, e in ps.items()]
    L += ["", "## Gain of a pair over its own members", "",
          "Mean over pairs of the pair's max-F1 minus that of its stronger member, then minus the "
          "average of its two members. Post hoc, from the values in `results.json`.", "",
          "| pool | V+V, over the stronger | V+D, over the stronger | D+D, over the stronger | "
          "V+V, over the average | V+D, over the average | D+D, over the average |",
          "|---|---|---|---|---|---|---|"]
    for pool, e in ps.items():
        one, two = e["singles_max_f1"], e["pair_max_f1"]
        L.append(f"| {pool} | " + " | ".join(
            _pm(np.mean([two[name_of(p)] - ref([one[p[0]], one[p[1]]]) for p in families()[k]]))
            for ref in (max, np.mean) for k in ("VV", "VD", "DD")) + " |")
    L += ["", "## Seed consistency", "",
          "| pool | endpoint | " + " | ".join(f"without {m}" for m in D)
          + " | nine leave-one-V-out values (min to max) |", "|---|---|---|---|---|---|"]
    for pool, e in ps.items():
        for k, x in e["endpoints"].items():
            v = list(x["leave_one_v_out"].values())
            L.append(f"| {pool} | {k} | " + " | ".join(_pm(y) for y in x["leave_one_d_out"].values())
                     + f" | {_pm(min(v))} to {_pm(max(v))} |")
    en = ps[ALL14]["endpoints"]
    L += ["", "## Sensitivity rows (all 14, point estimates)", "",
          "| row | D_div | moved | D_mix | moved |", "|---|---|---|---|---|",
          f"| primary: r_f = 13 px, raw mean | {_pm(en['D_div']['observed'])} | | "
          f"{_pm(en['D_mix']['observed'])} | |"]
    L += [f"| {r} | {_pm(x['D_div'])} | {_pm(x['D_div_moved'])} | {_pm(x['D_mix'])} | "
          f"{_pm(x['D_mix_moved'])} |" for r, x in rep["sensitivity_all_14"].items()]
    L += ["", "## Joint-miss ratio at matched recall, and the placebo", "",
          "| pool | R* | VV mean (range) | VD mean (range) | DD mean (range) | "
          "placebo runa_e1+V mean | inside the VV range |", "|---|---|---|---|---|---|---|"]
    for pool, e in ps.items():
        m = e["joint_miss_ratio"]
        L.append(f"| {pool} | {e['r_star']:.4f} | " + " | ".join(
            f"{m[k]['mean']:.3f} ({m[k]['min']:.3f} to {m[k]['max']:.3f})"
            for k in ("VV", "VD", "DD"))
            + f" | {e['placebo']['mean']:.3f} | {'yes' if e['placebo']['inside'] else 'no'} |")
    L += ["", "## Side rows", "",
          "| pool | single V mean | single D mean | released | seed-matched VD (2) | "
          "released+D (3) | minus DD | minus single D | runa_e1+V (9) | runa_e1+D (2) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for pool, e in ps.items():
        f = e["families"]
        L.append(f"| {pool} | {e['single_V_mean']:.4f} | {e['single_D_mean']:.4f} | "
                 f"{e['singles_max_f1'][RELEASED]:.4f} | {f['seed-matched VD']['mean']:.4f} | "
                 f"{f['released+D']['mean']:.4f} | {_pm(e['released+D_minus_DD'])} | "
                 f"{_pm(e['released+D_minus_single_D'])} | {f['runa_e1+V']['mean']:.4f} | "
                 f"{f['runa_e1+D']['mean']:.4f} |")
    L += ["", "## Ensemble against a threshold move", "",
          "Mean over pairs of the pair's max-F1 minus its stronger member's F1 at the highest "
          "threshold reaching the pair's recall; beside it, minus that member's own max-F1.", "",
          "| pool | pairs | minus the member at matched recall | above 0 | pairs left out | "
          "minus the member's max-F1 |", "|---|---|---|---|---|---|"]
    for pool, e in ps.items():
        for fam, x in e["threshold_move"].items():
            yes = {True: "yes", False: "no", None: "n/a"}[x["above_0"]]
            L.append(f"| {pool} | {fam} | {_pm(x['minus_reference_at_matched_recall'])} | {yes} | "
                     f"{x['n_unreachable']} of {x['n_pairs']} | "
                     f"{_pm(x['minus_reference_max_f1'])} |")
    L += ["", "## Found by k of 9 V and j of 3 D, at each model's R* threshold", "",
          "The D-only and V-only counts are not comparable: 3 models against 9."]
    for pool in (ALL14, OPEN4):
        for org, t in ps[pool]["found_by_k"].items():
            L += ["", f"**{pool}, {org}** ({sum(map(sum, t)):,} GT ramps)", "",
                  "| V seeds that find it | 0 of 3 D | 1 of 3 D | 2 of 3 D | 3 of 3 D |",
                  "|---|---|---|---|---|"]
            L += [f"| {k} of 9 | " + " | ".join(str(n) for n in r) + " |" for k, r in enumerate(t)]
    return "\n".join(L) + "\n"


def to_csv(header, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue()


def outputs(rep, csvs):
    """{file name: text} of everything --check compares."""
    out = {"results.json": json.dumps(rep, indent=1) + "\n", "results.md": render_md(rep)}
    out.update({k: to_csv(*x) for k, x in csvs.items()})
    # LF-normalized, so an autocrlf=true clone of the files without a -text rule still matches.
    out["INPUTS_SHA256SUMS"] = "".join(
        f"{hashlib.sha256(_bytes(p).replace(bytes([13, 10]), bytes([10]))).hexdigest()}  {p}\n"
        for p in input_paths())
    return out


# ---------------------------------------------------------------------------------------------- #
# Figures (section 9)
# ---------------------------------------------------------------------------------------------- #
#: Okabe-Ito; the marker shape repeats the colour's meaning.
STYLE = {"V": ("#0072B2", "o"), "VD": ("#D55E00", "D"), "D": ("#009E73", "^"),
         "other": ("#555555", "s")}


def _read_csv(src, name):
    with open(os.path.join(src, name), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _strip(ax, x, values, style, jitter=0.17):
    """Every value as a dot, spread sideways in a fixed shuffle, with the mean as a black bar."""
    col, mk = STYLE[style]
    n = len(values)
    off = np.zeros(n) if n == 1 else \
        np.random.default_rng(0).permutation(np.linspace(-jitter, jitter, n))
    ax.scatter(x + off, values, s=24, c=col, marker=mk, linewidths=0.5, edgecolors="white",
               zorder=3)
    ax.hlines(np.mean(values), x - 0.32, x + 0.32, color="black", lw=1.6, zorder=4)


def figures(src=OUT_DIR, fig_dir=FIG_DIR):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "svg.hashsalt": "ensemble_107", "svg.fonttype": "none",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True})
    os.makedirs(fig_dir, exist_ok=True)
    with open(os.path.join(src, "results.json"), encoding="utf-8") as f:
        rep = json.load(f)

    def save(fig, name):
        for ext in ("png", "svg"):
            buf = io.BytesIO()
            fig.savefig(buf, format=ext, dpi=170, facecolor="white",
                        metadata={"Date": None} if ext == "svg" else None)
            with open(os.path.join(fig_dir, f"{name}.{ext}"), "wb") as f:
                f.write(buf.getvalue())
        plt.close(fig)

    pairs = _read_csv(src, "figure_pairs.csv")
    cols = [("single V", "V alone", "V"), ("single D", "D alone", "D"), ("VV", "V+V", "V"),
            ("VD", "V+D", "VD"), ("DD", "D+D", "D"), ("seed-matched VD", "V+D, same seed", "VD"),
            ("released+D", "released+D", "other")]
    got = {p: [[float(r["max_f1"]) for r in pairs if r["pool"] == p and r["family"] == c[0]]
               for c in cols] for p in POOLS}
    span = 1.12 * max(max(map(max, v)) - min(map(min, v)) for v in got.values())
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 4.6), layout="constrained")
    for ax, (pool, vals) in zip(axes, got.items()):
        for i, (v, c) in enumerate(zip(vals, cols)):
            _strip(ax, i, v, c[2])
        mid = (max(map(max, vals)) + min(map(min, vals))) / 2
        ax.set_ylim(mid - span / 2, mid + span / 2)          # one scale, shifted per pool
        ax.set_xticks(range(len(cols)), [c[1] for c in cols], rotation=50, ha="right",
                      rotation_mode="anchor")
        ax.axvline(1.5, color="#bbbbbb", lw=0.8)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{pool} (outcome {rep['pools'][pool]['outcome']['letter']})", fontsize=10)
    axes[0].set_ylabel("max-F1 (bar: family mean)")
    save(fig, "pair_max_f1")

    miss, ends = _read_csv(src, "figure_joint_miss.csv"), _read_csv(src, "figure_endpoints.csv")
    fig, axes = plt.subplots(2, 4, figsize=(12.5, 7.4), layout="constrained")
    for ax, pool in zip(axes[0], POOLS):
        for i, (fam, st) in enumerate((("VV", "V"), ("VD", "VD"), ("DD", "D"),
                                       ("runa_e1+V", "other"))):
            _strip(ax, i, [float(r["ratio"]) for r in miss
                           if r["pool"] == pool and r["family"] == fam], st)
        ax.axhspan(*rep["pools"][pool]["placebo"]["vv_range"], color="#0072B2", alpha=0.08, lw=0)
        ax.set_xticks(range(4), ["V+V", "V+D", "D+D", "placebo:\nrun A+V"])
        ax.grid(axis="x", visible=False)
        ax.set_title(pool, fontsize=10)
    axes[0][0].set_ylabel("joint-miss ratio at matched recall\n(shaded: range of V+V)")
    for ax, pool in zip(axes[1], POOLS):        # one scale; the ratios above have their own
        ax.sharey(axes[1][0])
        for i, (k, st) in enumerate((("D_div", "other"), ("D_mix", "VD"))):
            r = next(q for q in ends if q["pool"] == pool and q["endpoint"] == k)
            o, lo, hi = (float(r[c]) for c in ("observed", "ci_lo", "ci_hi"))
            col, mk = STYLE[st]
            ax.vlines(i, lo, hi, color=col, lw=2)
            ax.scatter([i], [o], s=52, c=col, marker=mk, edgecolors="white", zorder=4)
            ax.scatter([i + 0.2] * 3, [float(r[f"without_{m}"]) for m in D], s=24, marker="o",
                       facecolors="none", edgecolors=col, zorder=3)
            ax.annotate(f"{o:+.4f}", (i, hi), xytext=(0, 5), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8.5,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.2})
        ax.axhline(0, color="black", lw=0.8, zorder=1)
        ax.axhline(BAR, color="#555555", lw=0.9, ls="--", zorder=1)
        ax.hlines(rep["protocol"]["null_floor"][pool], -0.3, 0.3, color=STYLE["other"][0], lw=1.4,
                  ls=":", zorder=1)
        ax.set_xlim(-0.65, 1.5)
        ax.set_xticks([0, 1], ["D_div\n(Q1: errors)", "D_mix\n(V+D \u2212 D+D)"])
        ax.grid(axis="x", visible=False)
    axes[1][0].set_ylabel("max-F1 difference (dashed: the 0.005 bar;\n"
                          "dotted: B's floor; circles: one D seed out)")
    save(fig, "joint_miss_and_endpoints")


# ---------------------------------------------------------------------------------------------- #
def provenance(t0):
    """What ran, when; written by ``build`` and not compared by ``--check``."""
    import matplotlib

    def git(*a):
        return subprocess.run(["git", *a], cwd=REPO, stdout=subprocess.PIPE).stdout.decode().strip()
    return {"code_commit": git("rev-parse", "HEAD"),
            "uncommitted_changes_to_code": git("status", "--porcelain", "--", "scripts", "rampnet"),
            "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "seconds": round(time.time() - t0, 1), "python": platform.python_version(),
            "numpy": np.__version__, "matplotlib": matplotlib.__version__,
            "platform": platform.platform()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", nargs="?", default="build", choices=("build", "gates", "figures"))
    ap.add_argument("--check", action="store_true",
                    help="rebuild everything in memory and compare bytes with the committed files")
    args = ap.parse_args(argv)
    t0 = time.time()
    if args.cmd == "figures":
        figures()
        return 0
    data = load()
    if args.cmd == "gates":
        sc = {(lab, c): _scored(c, data[(lab, c)], radius_sq_for())
              for lab in LABELS for c in SPLITS}
        run_gates(data, sc, {lab: bp.stack([sc[(lab, c)] for c in SPLITS]) for lab in LABELS})
        print(f"gates 1 to 5 pass ({time.time() - t0:.0f} s)")
        return 0
    rep, csvs = analyse(data, load_origins(), gate=run_gates,
                        log=lambda s: print(f"  [{time.time() - t0:4.0f} s] {s}", flush=True))
    out = outputs(rep, csvs)
    if args.check:
        bad = [k for k, text in out.items()
               if _bytes(f"docs/data/ensemble_107/{k}") != text.encode("utf-8")]
        print("CHECK:", f"FAIL: {', '.join(bad)} differ" if bad else
              f"OK ({len(out)} files reproduce byte for byte)")
        return 1 if bad else 0
    for k, text in out.items():
        with open(os.path.join(OUT_DIR, k), "w", encoding="utf-8", newline="") as f:
            f.write(text)
    with open(os.path.join(OUT_DIR, "provenance.json"), "w", encoding="utf-8", newline="") as f:
        f.write(json.dumps(provenance(t0), indent=1) + "\n")
    print(f"all 14: {rep['outcome']['letter']}. {rep['outcome']['sentence']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
