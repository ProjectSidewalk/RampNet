"""The pre-registered Rio Linda validator read (#258): fixed classes, rules, byte-exact output."""
import collections
import hashlib
import os
import re
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "analysis"))

import rolled_curb_validator_258 as rc  # noqa: E402
import validator_score_258 as vs  # noqa: E402

TABLE = rc.load(rc.DIR, "detections.json")
ROWS = TABLE["candidates"]
with open(os.path.join(rc.DIR, "PLAN_FROZEN.md"), "rb") as _f:
    PLAN = _f.read()


def synthetic(cut):
    """Scorer output whose "validator" is RampNet's own score with a cut at ``cut``."""
    return {"rows": [{"index": i, "pano": r["pano"], "x": r["x"], "y": r["y"],
                      "p_correct": r["score"], "pred": "correct" if r["score"] >= cut else "incorrect",
                      "depth_m": 10.0, "crop_half": 600} for i, r in enumerate(ROWS)]}


def test_classes_and_rolled_ids_are_the_plans():
    assert hashlib.sha256(PLAN).hexdigest() == rc.PLAN_SHA256
    assert collections.Counter(r["class"] for r in ROWS) == {
        "TRUE": 109, "ROLLED": 20, "OTHER_FALSE": 15, "UNSURE": 4}
    text = PLAN.decode("utf-8")
    listed = text[text.index("- **ROLLED (20):**"):text.index("It means \"rolled corners")]
    ids, pano = set(), None
    for p, i in re.findall(r"(\d{15,})?\[(\d+)\]", listed):
        pano = p or pano
        ids.add((pano, int(i)))
    assert len(ids) == 20
    assert {(r["pano"], r["index"]) for r in ROWS if r["class"] == "ROLLED"} == ids


def test_strata_and_sensitivity_sizes():
    k = rc.stratum_of([r["score"] for r in ROWS])
    cls = np.array([r["class"] for r in ROWS])
    assert [int((k[cls == "TRUE"] == j).sum()) for j in range(3)] == [24, 29, 56]
    assert [int((k[cls == "ROLLED"] == j).sum()) for j in range(3)] == [11, 7, 2]
    assert rc.stratum_of([0.55, 0.65, 0.80, 1.0]).tolist() == [0, 1, 2, 2]
    dropped = [r for r in ROWS if r["flags"]["rolled_note"] and r["class"] == "TRUE"]
    assert (len(dropped), len({r["pano"] for r in dropped})) == (10, 9)
    moved = collections.Counter(r["class"] for r in ROWS if r["flags"]["relabel"])
    assert moved == {"TRUE": 5, "OTHER_FALSE": 1}
    text = PLAN.decode("utf-8")
    listed = text[text.index("(ii) Relabel to ROLLED:"):text.index("104 TRUE vs 26 ROLLED")]
    ids = {(p, int(i)) for p, i in re.findall(r"(\d{15,})\[(\d+)\]", listed)}
    assert {(r["pano"], r["index"]) for r in ROWS if r["flags"]["relabel"]} == ids
    assert {(p, i) for p, ix in rc.RELABEL.items() for i in ix} == ids


def test_table_matches_the_source_blobs():
    """The build-side rules (note regex, relabel ids, unsure handling), when the commit is here."""
    if rc.source_blob("verdicts.json") is None:
        pytest.skip("PR #309's commit is not in this clone")
    assert rc.main(["--verify-source"]) == 0


def test_stratified_auc_weights_by_rolled_and_drops_empty_strata():
    v = np.array([.9, .1, .5, .2, .8, .3, .4, .6, .7])
    pos = np.array([1, 0, 1, 0, 0, 1, 1, 0, 0], bool)
    stratum = np.array([0, 0, 1, 1, 1, 2, 2, 3, 3])  # dropped: 2 has no negative, 3 no positive
    # stratum 0: AUC 1.0, one negative; stratum 1: AUC 0.5, two negatives
    assert rc.stratified_auc(v, pos, stratum) == pytest.approx((1 * 1.0 + 2 * 0.5) / 3)
    assert np.isnan(rc.stratified_auc(v[5:], pos[5:], stratum[5:]))


def test_interval_leaves_out_undefined_draws_and_counts_them():
    data = rc.Data(rc.join(TABLE, synthetic(0.6)))
    point, ci, undefined = data.interval(lambda idx: 1.0 if idx[0] % 2 else float("nan"))
    assert ci == [1, 1] and 0 < undefined < rc.B


def test_matched_threshold_ties_go_to_the_higher_threshold():
    s = np.array([.60, .62, .70, .75, .80])
    true = np.array([1, 0, 1, 0, 1], bool)
    # two TRUE kept anywhere in (.60, .70]: the highest such threshold is .70
    assert rc.matched_threshold(s, true, 2) == .70
    assert rc.matched_threshold(s, true, 0) > .80
    # kept counts 3 and 1 are equally near 2 when .70 is doubled away: take the higher threshold
    assert rc.matched_threshold(np.array([.6, .7, .7, .8]), np.ones(4, bool), 2) == .80


@pytest.mark.parametrize("s_ci,d,d_ci,row", [
    ((.55, .80), 5, (1, 9), "gate_worth_designing"), ((.55, .80), 4, (1, 9), "no_gate"),
    ((.55, .80), 6, (0, 9), "no_gate"), ((.55, .69), 9, (5, 9), "no_added_separation"),
    ((.40, .69), 0, (0, 0), "no_added_separation"), ((.50, .70), 9, (5, 9), "inconclusive")])
def test_outcome_rows(s_ci, d, d_ci, row):
    assert rc.outcome_row(s_ci, d, d_ci) == row


def test_outcome_needs_both_sensitivities_and_quotes_the_plan():
    assert rc.outcome("no_gate", ["no_gate", "no_gate"]) == "no_gate"
    assert rc.outcome("no_gate", ["no_gate", "inconclusive"]) == "label_dependent"
    for sentence in rc.OUTCOMES.values():
        assert f'"{sentence}"' in PLAN.decode("utf-8")


def test_a_validator_that_copies_rampnet_gains_nothing(monkeypatch):
    """End to end on fake scores: equal AUCs, and D = 0 in every draw."""
    monkeypatch.setattr(rc, "B", 50)
    out = rc.analyse(TABLE, synthetic(0.6))
    raw = out["descriptive"]["raw_auc_true_vs_rolled"]
    assert raw["validator"] == raw["rampnet"] == pytest.approx(0.767, abs=5e-4)
    assert raw["validator_minus_rampnet_ci"] == [0, 0]
    assert out["primary"]["D"] == 0 and out["primary"]["D_ci"] == [0, 0]
    n = {k: v["n"] for k, v in out["sensitivities"].items()}
    assert (n["i_drop_true_on_rolled_note_panos"]["TRUE"],
            n["i_drop_true_on_rolled_note_panos"]["ROLLED"]) == (99, 20)
    assert (n["ii_relabel_doubtful_to_rolled"]["TRUE"],
            n["ii_relabel_doubtful_to_rolled"]["ROLLED"]) == (104, 26)


def test_scorer_reads_the_committed_candidates_by_default():
    assert vs.load_candidates("laurens_mapillary") == rc.load(
        rc.V258, "candidates", "laurens_mapillary.json")
    assert vs.CAND_DIR == os.path.join(rc.V258, "candidates")


def test_reproduction_gate_passes():
    name = "laurens_mapillary.json"
    g = rc.gate(rc.load(rc.V258, "candidates", name), rc.load(rc.V258, "validator_scores", name),
                rc.load(rc.DIR, "gate", name))
    assert g["passed"] and g["pred_same_at_055"] == g["n_rows_at_055"] == 111
    assert g["auc_at_055"]["n"] == 108               # the 111 less 3 rows labelled ignored


def toy_gate(shift=None, flip=(), crop=None):
    """``gate`` on 374 toy rows (the first 111 at RampNet >= 0.55, alternating tp / fp): local
    scores are the reference moved by ``shift`` (logits), ``flip`` (pred) and ``crop`` (half-size)."""
    logit = np.linspace(-3, 3, 374)
    logit[:111] = np.linspace(-3, 3, 111)
    cand = {"candidates": [{"score": 0.6 if i < 111 else 0.2, "label": "tp" if i % 2 else "fp"}
                           for i in range(374)]}

    def scores(x, flipped, half):
        rows = [{"pano": "p", "x": i, "y": 0, "p_correct": 1 / (1 + np.exp(-x[i])),
                 "pred": "incorrect" if i in flipped else "correct",
                 "crop_half": half.get(i, 1000)} for i in range(374)]
        return {"rows": rows, "run": {"gpu": None, "versions": None}}

    return rc.gate(cand, scores(logit, (), {}),
                   scores(logit + (0 if shift is None else shift), flip, crop or {}))["passed"]


def _shift(rows, by):
    s = np.zeros(374)
    s[rows] = by
    return s


_HI = np.arange(111)


def _swap(n):
    """Shifts that reorder ``n`` adjacent (tp, fp) pairs, each moving the AUC by 1 / (55 * 56):
    30 pairs move it by 0.0097 and 31 by 0.0101."""
    return _shift(np.arange(1, 2 * n + 1), np.tile([.049, -.049], n))


@pytest.mark.parametrize("inside,outside", [
    # each pair straddles one of the plan's section 6 bounds and stays well inside the others
    (dict(flip=range(200, 203)), dict(flip=range(200, 204))),             # pred on >= 99% of 374
    (dict(flip=(0,)), dict(flip=(0, 1))),                                 # pred on >= 110 of 111
    (dict(shift=_shift(_HI, .049)), dict(shift=_shift(_HI, .051))),       # median |d logit| 0.05
    (dict(shift=_shift([50, 60], .54)), dict(shift=_shift([50, 60], .57))),   # 99th percentile 0.5
    (dict(shift=_swap(30)), dict(shift=_swap(31))),                       # AUC within 0.01
    (dict(crop={i: 1020 for i in range(374)}), dict(crop={i: 1021 for i in range(374)})),   # 2%
    (dict(crop={i: 1100 for i in range(3)}), dict(crop={i: 1100 for i in range(4)})),       # >= 99%
])
def test_each_gate_tolerance_binds(inside, outside):
    assert toy_gate(**inside) and not toy_gate(**outside)


def test_check_is_byte_exact():
    assert rc.main(["--check"]) == 0
    assert rc.load(rc.DIR, "rolled_curb.json")["outcome"]["row"] == "label_dependent"
