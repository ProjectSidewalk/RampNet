"""#107 ensemble study: the pair fusion, the outcome table, and the planted-effect test.

The cases and the planted-effect sizes are section 8 of the frozen plan
(``docs/data/ensemble_107/PLAN_FROZEN.md``); each fusion case fails on a specific wrong
implementation. Synthetic peaks only, except the last test, which reads the committed outputs.
``ensemble_107.py --check`` (in ``check_all.py --all``) is the byte-for-byte rebuild.
"""
import csv
import importlib.util
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts", "analysis"))

import ensemble_107 as e107  # noqa: E402
import ensemble_107_null as null107  # noqa: E402
from rampnet.detection_eval import GroundTruth  # noqa: E402


def px(x, y, s):
    return (x / 1024, y / 512, s)


# ---------------------------------------------------------------------------------------------- #
# Fusion
# ---------------------------------------------------------------------------------------------- #
def test_one_cell_diagonal_links_and_two_cells_do_not():
    assert len(e107.fuse([px(500, 250, 0.8)], [px(509, 259, 0.6)])) == 1      # 12.73 px
    assert len(e107.fuse([px(500, 250, 0.8)], [px(516, 250, 0.6)])) == 2      # 16 px


def test_links_across_the_seam():
    out = e107.fuse([(0.001, 0.5, 0.8)], [(0.999, 0.5, 0.6)])
    assert [p[:2] for p in out] == [(0.001, 0.5)] and out[0][2] == pytest.approx(0.7)


def test_two_ramps_18_px_apart_stay_two_peaks():
    assert len(e107.fuse([px(500, 250, 0.8)], [px(518, 250, 0.8)])) == 2


def test_nearest_link_wins_over_the_higher_score():
    g1, g2 = px(500, 250, 0.90), px(512, 250, 0.60)
    out = e107.fuse([g1, g2], [px(512, 250, 0.80)])
    assert sorted(p[2] for p in out) == pytest.approx([0.45, 0.70])
    assert {p[:2]: p[2] for p in out}[g1[:2]] == pytest.approx(0.45)          # G1 is not linked


def test_unlinked_peak_is_halved_by_the_mean_and_kept_by_rule_u():
    assert e107.fuse([px(500, 250, 0.8)], [])[0][2] == pytest.approx(0.4)
    assert e107.fuse([px(500, 250, 0.8)], [], rule="max")[0][2] == pytest.approx(0.8)


def test_a_linked_peak_takes_the_higher_scoring_position():
    out = e107.fuse([px(500, 250, 0.6)], [px(508, 250, 0.9)])
    assert out == [(508 / 1024, 250 / 512, 0.75)]


def test_an_a_peak_between_two_b_peaks_links_once():
    out = e107.fuse([px(500, 250, 0.9)], [px(492, 250, 0.5), px(510, 250, 0.8)])
    assert sorted(p[2] for p in out) == pytest.approx([0.40, 0.70])           # 8 px beats 10 px


def test_equal_distances_go_to_the_higher_score_then_the_smaller_position():
    a = px(500, 250, 0.6)
    out = e107.fuse([a], [px(492, 250, 0.4), px(508, 250, 0.8)])
    assert sorted(p[2] for p in out) == pytest.approx([0.20, 0.70])           # linked to the 0.8
    left, right = px(492, 250, 0.4), px(508, 250, 0.4)
    for b in ([left, right], [right, left]):
        assert right[:2] + (0.2,) in e107.fuse([a], b)                        # linked to the left b
        assert right[:2] + (0.2,) in e107.fuse(b, [a])                        # ... and the left a


def test_a_score_tie_keeps_the_first_members_position():
    assert e107.fuse([px(500, 250, 0.8)], [px(508, 250, 0.8)]) == [px(500, 250, 0.8)]


def test_the_radius_is_strict_and_peaks_under_the_floor_are_dropped():
    assert len(e107.fuse([px(500, 250, 0.8)], [px(513, 250, 0.8)])) == 2      # exactly 13 px
    low, high = px(500, 250, 0.04), px(500, 250, 0.8)
    assert e107.fuse([low], [high]) == e107.fuse([high], [low]) == [px(500, 250, 0.4)]


def test_swapping_the_labelled_members_changes_nothing():
    """Tests the label order of ``fuse_labelled``, not ``fuse``, which favours ``a`` on ties."""
    rng = np.random.default_rng(3)
    for _ in range(200):
        # an 8-px grid makes distance ties and equal scores common, as in the real caches
        a, b = ([px(*(8 * rng.integers(0, 6, 2)), s) for s in rng.choice((0.2, 0.5, 0.9), 5)]
                for _ in range(2))
        assert e107.fuse_labelled("a", a, "b", b) == e107.fuse_labelled("b", b, "a", a)


def test_a_model_fused_with_itself_is_itself():
    a = [px(500, 250, 0.8), px(508, 250, 1.03), px(40, 100, 0.05)]
    assert e107.fuse(a, a) == a == e107.fuse(a, a, rule="max")


# ---------------------------------------------------------------------------------------------- #
# Outcome table
# ---------------------------------------------------------------------------------------------- #
def end(observed, half=0.002, loo=None):
    return {"observed": observed, "ci_lo": observed - half, "ci_hi": observed + half,
            "loo_d": loo or [observed] * 3}


def letter(div, mix, floor=0.001, placebo=True, **kw):
    return e107.decide(div, mix, floor, placebo, **kw)["letter"]


def test_one_case_per_letter():
    assert letter(end(0.008), end(0.008)) == "A"
    assert letter(end(0.008), end(0.001)) == "B"
    assert letter(end(0.001), end(-0.004)) == "N"
    assert letter(end(0.004), end(-0.004)) == "I"                              # interval spans the bar


def test_the_checks_that_turn_a_letter_into_i():
    assert letter(end(0.008), end(0.001), placebo=False) == "I"                # the placebo cap
    assert letter(end(0.008, loo=[0.01, 0.01, -0.001]), end(0.001)) == "I"     # one seed flips B
    assert letter(end(0.001, loo=[0, 0, 0.006]), end(-0.004)) == "I"           # ... or breaks N
    assert letter(end(0.004), end(0.008, loo=[0.01, 0.01, -0.001])) == "I"     # ... or flips A
    assert letter(end(0.0075), end(0.001), floor=0.006) == "I"                 # the open-rig floor
    assert letter(end(0.0075), end(0.001)) == "B"


def test_the_placebo_does_not_cap_a():
    assert letter(end(0.008), end(0.008), placebo=False) == "A"


def test_sensitivity_rows_void_each_letter_by_its_own_rule():
    a, b, n = (end(0.008), end(0.008)), (end(0.008), end(0.001)), (end(0.001), end(-0.004))
    assert letter(*a, sensitivity={"u": (-1, 0.004)}) == "A"                   # D_div is not A's
    assert letter(*a, sensitivity={"u": (0.008, 0.0)}) == "I"
    assert letter(*a, sensitivity={"u": (0.008, 0.0131)}) == "I"
    assert letter(*b, sensitivity={"u": (0.004, -1)}) == "B"
    assert letter(*b, sensitivity={"u": (0.0029, 0.001)}) == "I"
    assert letter(*n, sensitivity={"u": (-0.001, 1)}) == "N"                   # a sign flip is fine
    assert letter(*n, sensitivity={"u": (0.005, -0.004)}) == "I"


def test_an_a_proposes_a_pilot_only_if_manual_gold_agrees():
    yes = e107.decide(end(0.008), end(0.008), 0.001, True, gold_mix=0.001)
    no = e107.decide(end(0.008), end(0.008), 0.001, True, gold_mix=-0.001)
    assert "pilot" in yes["next"] and no["next"] == "Propose nothing."
    assert "anchored on the V2 model" in no["sentence"]


def test_families_and_pools():
    f = e107.families()
    assert {k: len(v) for k, v in f.items()} == {"VV": 36, "VD": 25, "DD": 3}
    assert {k: len(v) for k, v in e107.POOLS.items()} == {
        "all 14": 14, "open-rig 4": 4, "manual_gold": 1, "other 9": 9}


# ---------------------------------------------------------------------------------------------- #
# The statistics that feed the letter: values worked out by hand
# ---------------------------------------------------------------------------------------------- #
def test_leave_one_out_drops_the_seed():
    value = {p: float("a1_e1" in p) for p in e107.FAMILY_PAIRS}               # a1_e1 pairs score 1
    got = e107.leave_one_out(value)
    assert got["D_div"]["a1_e1"] == got["D_mix"]["a1_e1"] == 0
    # without a1s1_e1: VD = 9 of 17 pairs (one seed-matched pair is out), DD = 1 of 1, VV = 0
    assert got["D_mix"]["a1s1_e1"] == pytest.approx(9 / 17 - 1)
    assert got["D_div"]["a1s1_e1"] == pytest.approx(9 / 17 - 1 / 2)
    # without rampnet_s9: VD = 8 of 22, DD = 2 of 3
    assert got["D_mix"]["rampnet_s9"] == pytest.approx(8 / 22 - 2 / 3)


def test_the_interval_is_the_central_95_percent(monkeypatch):
    """VD draws u, VV 0 and DD -u, so D_div = 1.5u and D_mix = 2u: each endpoint has its own draws."""
    u, fam = np.arange(1001) / 1000, e107.families()
    draws = {p: u * (p in fam["VD"]) - u * (p in fam["DD"]) for p in e107.FAMILY_PAIRS}
    monkeypatch.setattr(e107, "bootstrap", lambda *a: draws)
    got = e107.pool_endpoints(None, {p: 0.0 for p in e107.FAMILY_PAIRS}, None)
    for k, scale in (("D_div", 1.5), ("D_mix", 2.0)):
        assert (got[k]["ci_lo"], got[k]["ci_hi"]) == pytest.approx((0.025 * scale, 0.975 * scale))


def test_the_bootstrap_resamples_panos_with_one_stratified_matrix(monkeypatch):
    """Two splits of 3 and 2 panos; the fake scorer returns the weights' value in base 10."""
    monkeypatch.setattr(e107, "CHUNK", 4)
    monkeypatch.setattr(e107.bp, "max_f1", lambda s, w, n: w @ 10.0 ** np.arange(5))
    got = e107.bootstrap({p: SimpleNamespace(n_gt=np.ones(5)) for p in e107.FAMILY_PAIRS},
                         (3, 2), n_reps=10)
    rng = np.random.default_rng(82)
    want = np.concatenate([np.hstack([rng.multinomial(n, [1 / n] * n, size=k) for n in (3, 2)])
                           for k in (4, 4, 2)]) @ 10.0 ** np.arange(5)
    assert len(set(want)) > 3 and all(np.array_equal(x, want) for x in got.values())


def test_rstar_is_the_lowest_member_recall_at_030():
    hit = {lab: np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.1]) for lab in e107.LABELS}
    hit["rampnet_s4"] = np.array([0.9, 0.2, 0.30, 0.4, 0.29, 0.1])            # 3 hits at 0.30
    hit[e107.PLACEBO] = np.array([0.9, 0.8, 0.2, 0.1, 0.1, 0.1])              # 2, not a member
    k, cuts = e107.rstar_cuts({lab: SimpleNamespace(hit_gt=x) for lab, x in hit.items()})
    assert k == 3
    assert (cuts["a1_e1"], cuts["rampnet_s4"], cuts[e107.PLACEBO]) == (0.7, 0.30, 0.2)


def test_joint_miss_is_1_for_independent_misses():
    found = {lab: [1, 1, 0, 0] for lab in e107.MEMBERS + (e107.PLACEBO,)}
    found["a1_e1"] = [1, 0, 1, 0]
    jm = e107.joint_miss({lab: SimpleNamespace(hit_gt=np.array(x)) for lab, x in found.items()},
                         {lab: 1 for lab in found})
    assert jm[("a1_e1", "rampnet_s1")] == 1                                   # 1/4 over 1/2 x 1/2
    assert jm[("rampnet_s1", "rampnet_s2")] == 2                              # the same misses


def test_the_placebo_is_read_against_the_vv_range():
    vv, vd = e107.families()["VV"], e107.families()["VD"]
    jm = {**dict(zip(vv, np.linspace(3, 4, len(vv)))), **{p: 2.0 for p in vd}}
    for value, inside in ((2.5, False), (3.5, True), (4.5, False)):
        jm.update({p: value for p in e107.SIDE["runa_e1+V"]})
        assert e107.placebo_read(jm) == (value, 3, 4, inside)
    jm.update(dict(zip(e107.SIDE["runa_e1+V"], [3.2] * 8 + [4.1])))         # mean 3.3, median 3.2
    assert e107.placebo_read(jm)[0] == pytest.approx(3.3)


# ---------------------------------------------------------------------------------------------- #
# Synthetic world
# ---------------------------------------------------------------------------------------------- #
def synthetic(ratio, n_gt, n_clutter, n_panos, seed, within=0.85):
    """Caches for the 14 labels with a known cross/within-arm error correlation ``ratio``.

    Adapted from the plan reviewer's simulator. Each site's logit is a shared, an arm and a seed
    part; ``within`` is the correlation of two seeds of one arm and ``within * ratio`` that of two
    arms. D is shifted up by 0.8, the all-splits gap, and seeds vary as measured. The placebo and
    ``released`` are two more V draws. Sites sit 64 px apart, so every link is at distance 0.
    """
    rng = np.random.default_rng(seed)
    site_pano = np.r_[rng.integers(0, n_panos, n_gt), rng.integers(0, n_panos, n_clutter)]
    xy = np.zeros((len(site_pano), 2))
    for i in range(n_panos):
        at = np.flatnonzero(site_pano == i)
        slot = rng.permutation(16 * 8)[:len(at)]
        xy[at] = np.c_[(slot % 16) * 64 + 32, (slot // 16) * 64 + 32] / (1024, 512)
    cross = within * ratio
    zg, zc = rng.standard_normal(n_gt), rng.standard_normal(n_clutter)
    split_of = np.arange(n_panos) % len(e107.SPLITS)
    data = {}
    for arm, shift, sd in ((e107.D, 0.8, 0.10),
                           (e107.V + (e107.PLACEBO, e107.RELEASED), 0.0, 0.19)):
        bg, bc = rng.standard_normal(n_gt), rng.standard_normal(n_clutter)
        for lab in arm:
            q = shift + rng.normal(0, sd)

            def latent(z, b):
                return (np.sqrt(cross) * z + np.sqrt(within - cross) * b
                        + np.sqrt(1 - within) * rng.standard_normal(len(z)))
            logit = np.r_[8 + q + 9.1 * latent(zg, bg), -4.77 - 0.28 * q + 2.55 * latent(zc, bc)]
            score = 1 / (1 + np.exp(-np.clip(logit, -30, 30)))
            preds = [[] for _ in range(n_panos)]
            for k in np.flatnonzero(score >= 0.05):
                preds[site_pano[k]].append((xy[k, 0], xy[k, 1], float(score[k])))
            for i, c in enumerate(e107.SPLITS):
                data[(lab, c)] = [{"pano": f"p{j:05d}", "preds": preds[j]}
                                  for j in np.flatnonzero(split_of == i)]
    gts = [GroundTruth([], [], True) for _ in range(n_panos)]
    for k in range(n_gt):
        gts[site_pano[k]].gt_points.append(tuple(xy[k]))
    for panos in data.values():
        for p in panos:
            p["gt"] = gts[int(p["pano"][1:])]
    return data


@pytest.mark.parametrize("ratio", (1.00, 0.80))
def test_planted_effect(ratio):
    """Section 8: the tolerances and the letters are the plan's. The size is a quarter of it, to keep
    CI short; ``ENSEMBLE_107_FULL=1`` runs the plan's size, which also passes. The letters are read
    before the sensitivity rows, which the plan's power table also left out."""
    k = 1 if os.environ.get("ENSEMBLE_107_FULL") else 4
    data = synthetic(ratio, n_gt=7600 // k, n_clutter=15000 // k, n_panos=2500 // k, seed=107)
    pairs = e107.FAMILY_PAIRS
    rsq = e107.radius_sq_for()
    st = {p: e107.bp.stack([e107._scored(c, e107.fuse_split(data, p, c), rsq)
                            for c in e107.SPLITS]) for p in pairs}
    f1 = {p: e107.max_f1(s) for p, s in st.items()}
    sizes = [len(data[("a1_e1", c)]) for c in e107.SPLITS]
    ends = e107.pool_endpoints(st, f1, sizes, n_reps=200)
    singles = {lab: e107.bp.stack([e107._scored(c, data[(lab, c)], rsq) for c in e107.SPLITS])
               for lab in e107.LABELS}
    inside = e107.placebo_read(e107.joint_miss(singles, e107.rstar_cuts(singles)[1]))[3]
    got = e107.decide(ends["D_div"], ends["D_mix"], 0.001, inside)
    print(ratio, ends, inside, got["letter"])
    if ratio == 1.00:
        assert abs(ends["D_div"]["observed"]) < 0.003
        assert got["letter"] == "N"
    else:
        assert ends["D_div"]["observed"] > 0.010
        assert got["letter"] in "AB"


def test_the_whole_build_runs_on_a_small_world(tmp_path):
    """Tables, CSVs and (if matplotlib is installed; CI has none) figures render from
    synthetic caches, so a bug there shows before the real run."""
    data = synthetic(0.8, n_gt=560, n_clutter=1200, n_panos=140, seed=1)
    origins = {c: {p["pano"]: 1 for p in data[("a1_e1", c)]} for c in e107.SPLITS}
    rep, csvs = e107.analyse(data, origins, n_reps=20)
    out = e107.outputs(rep, csvs)
    assert {"results.md", "figure_pairs.csv", "audit_unmatched_d_peaks.csv"} <= set(out)
    t = rep["pools"]["all 14"]["found_by_k"]
    assert sum(n for o in t.values() for row in o for n in row) == 560
    for k, text in out.items():
        (tmp_path / k).write_text(text, encoding="utf-8", newline="")
    if importlib.util.find_spec("matplotlib"):
        e107.figures(str(tmp_path), str(tmp_path / "fig"))
        assert len(list((tmp_path / "fig").iterdir())) == 4


# ---------------------------------------------------------------------------------------------- #
# The committed outputs
# ---------------------------------------------------------------------------------------------- #
def test_printed_values_are_rounded_once():
    assert f"{e107.rnd(5922 / 7627):.4f}" == "0.7765"
    assert e107._pm(e107.rnd(0.007546707764)) == "+0.0075"                    # 5 digits gave +0.0076

    def floats(x):
        if isinstance(x, float):
            yield x
        for y in x.values() if isinstance(x, dict) else x if isinstance(x, list) else ():
            yield from floats(y)
    with open(os.path.join(e107.OUT_DIR, "results.json"), encoding="utf-8") as f:
        rep = json.load(f)
    stored = list(floats([rep["pools"], rep["sensitivity_all_14"]]))
    # a stored value that ends exactly on a half is one that an earlier rounding may have moved
    assert len(stored) > 500 and not [x for x in stored for k in (1e3, 1e4)
                                      if abs(x * k % 1 - 0.5) < 1e-7]


def test_committed_letters_endpoints_and_doc_tables_follow_from_the_committed_numbers():
    """The cheap half of ``--check`` (4 minutes, in ``check_all.py --all``)."""
    with open(os.path.join(e107.OUT_DIR, "results.json"), encoding="utf-8") as f:
        rep = json.load(f)
    sens = {k: (x["D_div"], x["D_mix"]) for k, x in rep["sensitivity_all_14"].items()}
    for pool, p in rep["pools"].items():
        value = {pair: p["pair_max_f1"][e107.name_of(pair)] for pair in e107.FAMILY_PAIRS}
        ends = {k: dict(x, loo_d=list(x["leave_one_d_out"].values()))
                for k, x in p["endpoints"].items()}
        for k, x in zip(("D_div", "D_mix"), e107.endpoints(value)):
            assert x == pytest.approx(ends[k]["observed"], abs=1e-9), (pool, k)
        got = e107.decide(ends["D_div"], ends["D_mix"], e107.NULL_FLOOR[pool],
                          p["placebo"]["inside"], sens if pool == e107.ALL14 else None,
                          rep["pools"][e107.GOLD]["endpoints"]["D_mix"]["observed"])
        assert got == p["outcome"], pool
    md = e107.render_md(rep)
    with open(os.path.join(e107.OUT_DIR, "results.md"), encoding="utf-8") as f:
        assert f.read() == md
    with open(os.path.join(REPO, "docs", "ensemble_107.md"), encoding="utf-8") as f:
        doc = [x for x in f.read().splitlines()
               if x.startswith(tuple(f"| {pool} |" for pool in e107.POOLS))]
    with open(os.path.join(e107.OUT_DIR, "pseudo_arm.csv"), encoding="utf-8") as f:
        pseudo = {f"| {' | '.join(x.split(','))} |" for x in f.read().splitlines()}
    assert len(doc) == 44 and set(doc) <= set(md.splitlines()) | pseudo


def test_the_committed_null_offsets_and_pseudo_arm_are_the_quoted_ones():
    """The simulator itself is ``ensemble_107_null.py --check``, which ``check_all.py --ci`` runs."""
    assert null107.pseudo_arm() == _read("pseudo_arm.csv")
    top = {}
    for x in csv.DictReader(_read("null_offsets.csv").splitlines()):
        top[x["pool"]] = max(top.get(x["pool"], -1), float(x["D_div_mean"]))
    assert top == {"all 14": 0.0022, "open-rig 4": 0.0050}


def _read(name):
    with open(os.path.join(e107.OUT_DIR, name), encoding="utf-8", newline="") as f:
        return f.read()
