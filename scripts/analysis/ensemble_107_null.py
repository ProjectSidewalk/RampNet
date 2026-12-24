"""Where the null floors of the #107 ensemble study come from, and a post hoc look at real data.

``D_div`` is not exactly 0 when no arm has errors of its own, because D is the stronger arm. Section 4
of the frozen plan sets the floors (0.001, and 0.006 on open-rig 4) from a reviewer's simulator that
was not committed with the study. This is that simulator, tidied, with the same draws in the same
order: it printed the same 36 rows as the original. That original output is not committed, so the
repo can only show that ``--check`` reproduces the committed CSVs. It touches no real data.

Each world draws latent scores for 3 D and 10 V models on one set of ramps and clutter sites, with the
same error correlation within and across arms, shifts D up by the observed single-model gap, and
computes ``D_div`` as the study does (raw mean, max-F1, 64 pairs). Every site is already matched, so
fusion and radii play no part.

``pseudo_arm`` is post hoc (added in review, 2026-12-14 UTC): the same endpoint with the best three V
seeds of a pool in the place of D, from the committed pair values. There is no second arm there.

Usage::

    python scripts/analysis/ensemble_107_null.py           # about 15 s, 4 processes: writes both CSVs
    python scripts/analysis/ensemble_107_null.py --check   # the same, compared byte for byte
"""
import argparse
import itertools
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(REPO, "docs", "data", "ensemble_107")

WORLDS = 24
FLOOR = -np.log(19)                                     # the 0.05 score floor, as a logit
#: panos, GT, clutter, GT latent (mean, sd), clutter latent (mean, sd), D shift, seed sd of V and D.
#: The last three are in latent sd. Fitted by the plan's reviewer to the V seeds' scores.
POOLS = {"all 14": (2539, 7627, 15000, (5.03, 6.7), (-4.28, 2.16), .083, .0205, .010),
         "open-rig 4": (469, 1147, 4000, (0., 3.87), (-3.97, 1.84), .130, .029, .018)}
WITHIN = (.7, .85, .95)                                 # error correlation, within = across arms
MODELS = ("base", "D hotter", "D sharper", "heavy", "gain in recall only", "gain in precision only")
#: Members 0-2 are D and 3-11 are V; the study leaves out the two seed-matched cross pairs.
D, V = range(3), range(3, 12)
PAIRS = {"VV": list(itertools.combinations(V, 2)),
         "VD": [(d, v) for d in D for v in V if (d, v) not in ((1, 3), (2, 4))],
         "DD": list(itertools.combinations(D, 2))}


def world(rng, pool, within, model):
    """(scores of 13 models at every site, is-GT flags). Ratio 1.00: no arm-specific error."""
    n_pano, n_gt, n_cl, (mg, sg), (mc, sc), shift, sd_v, sd_d = POOLS[pool]
    rng.integers(0, n_pano, n_gt), rng.integers(0, n_pano, n_cl)      # unused; keeps the stream

    def noise(n):
        return rng.standard_t(3, n) / np.sqrt(3) if model == "heavy" else rng.standard_normal(n)
    shared = noise(n_gt), noise(n_cl)
    for _ in "DV":                          # the arm parts, of weight 0 at ratio 1.00: stream only
        noise(n_gt), noise(n_cl)
    out = []
    for is_d, n in ((True, 3), (False, 10)):
        for _ in range(n):
            q = (shift if is_d else 0) + rng.normal(0, sd_d if is_d else sd_v)
            offset = rng.normal(0, .3) + (.7 if is_d and model == "D hotter" else 0)
            slope = 1.8 if is_d and model == "D sharper" else 1.
            qg, qc = {"gain in recall only": (1.9 * q, 0),
                      "gain in precision only": (0, 2.1 * q)}.get(model, (q, q))
            g, c = (np.sqrt(within) * z + np.sqrt(1 - within) * noise(len(z)) for z in shared)
            s = np.r_[mg + sg * (qg + g), mc + sc * (-qc + c)]
            out.append(np.where(s < FLOOR, 0, 1 / (1 + np.exp(-np.clip(slope * s + offset, -40, 40)))))
    return out, np.r_[np.ones(n_gt, bool), np.zeros(n_cl, bool)]


def max_f1(score, is_gt):
    order = np.argsort(-score)[:int(1.9 * is_gt.sum())]
    order = order[score[order] > 0]
    return (2 * np.cumsum(is_gt[order]) / (np.arange(1, len(order) + 1) + is_gt.sum())).max()


def one(args):
    """(D_div, D_mix, single-model gap) of one world."""
    seed, *case = args
    m, y = world(np.random.default_rng(seed), *case)
    f = {k: np.mean([max_f1((m[a] + m[b]) / 2, y) for a, b in ps]) for k, ps in PAIRS.items()}
    single = [max_f1(x, y) for x in m[:12]]
    return (f["VD"] - (f["VV"] + f["DD"]) / 2, f["VD"] - f["DD"],
            np.mean(single[:3]) - np.mean(single[3:]))


def null_offsets():
    rows = ["pool,within_arm_correlation,score_model,D_div_mean,D_div_sd,D_div_max,D_mix_mean,"
            "single_model_gap"]
    with Pool(4) as ex:
        for case in itertools.product(POOLS, WITHIN, MODELS):
            x = np.array(ex.map(one, [(i + 1, *case) for i in range(WORLDS)]))
            m = x.mean(0)
            rows.append(f"{case[0]},{case[1]:.2f},{case[2]},{m[0]:+.4f},{x[:, 0].std(ddof=1):.4f},"
                        f"{x[:, 0].max():+.4f},{m[1]:+.4f},{m[2]:.4f}")
    return "\n".join(rows) + "\n"


def pseudo_arm():
    """``D_div`` with three V seeds playing D, per pool, from ``results.json``."""
    with open(os.path.join(OUT_DIR, "results.json"), encoding="utf-8") as f:
        rep = json.load(f)
    seeds = rep["protocol"]["V"]
    rows = ["pool,pseudo_arm,single_model_gap,D_div,smallest_over_84_groupings,"
            "largest_over_84_groupings"]
    for pool, e in rep["pools"].items():
        single, pair = e["singles_max_f1"], e["pair_max_f1"]

        def div(arm):
            rest = [v for v in seeds if v not in arm]
            vd, vv, dd = (np.mean([pair["+".join(sorted(p))] for p in ps]) for ps in (
                itertools.product(arm, rest), itertools.combinations(rest, 2),
                itertools.combinations(arm, 2)))
            return vd - (vv + dd) / 2
        top = sorted(sorted(seeds, key=lambda v: -single[v])[:3])
        gap = np.mean([single[v] for v in top]) - np.mean([single[v] for v in seeds if v not in top])
        every = [div(arm) for arm in itertools.combinations(seeds, 3)]
        rows.append(f"{pool},{'+'.join(top)},{gap:.4f},{div(top):+.4f},{min(every):+.4f},"
                    f"{max(every):+.4f}")
    return "\n".join(rows) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="compare with the committed CSVs")
    args = ap.parse_args(argv)
    bad = []
    for name, text in (("null_offsets.csv", null_offsets()), ("pseudo_arm.csv", pseudo_arm())):
        path = os.path.join(OUT_DIR, name)
        if args.check:
            with open(path, "rb") as f:
                if f.read() != text.encode("utf-8"):
                    bad.append(name)
        else:
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(text)
    if args.check:
        print("CHECK:", f"FAIL: {', '.join(bad)} differ" if bad else "OK (2 files)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
