"""#107 DINOv3 backbone arm: the committed caches, results and write-up agree.

CPU only, committed inputs only. Everything but the bootstrap intervals is recomputed here
(about 15 s); ``dinov3_107.py --check`` re-derives the intervals too (a few minutes).
"""
import json
import os
import re
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts", "analysis"))
D = pytest.importorskip("dinov3_107")
DOC = os.path.join(REPO, "docs", "dinov3_backbone_107.md")


@pytest.fixture(scope="module")
def rep():
    with open(D.RESULTS, encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def data():
    return D.load()


@pytest.mark.parametrize("split", D.SPLITS)
def test_every_cache_has_the_published_panos_and_ground_truth(split, data):
    """extract scores only the panos on disk, so a short pano directory would give a short cache
    silently. Every checkpoint must carry op_cache's pano set and its ground truth."""
    want = D.gt_digest(D.load_one(os.path.join(REPO, "analysis_out", "op_cache", f"{split}.json")))
    assert all(D.gt_digest(data[(lab, split)]) == want for lab in D.LABELS)


def test_every_point_estimate_rederives(rep, data):
    """Every split, pool, epoch, threshold and provenance field of results.json, without the
    bootstrap: a wrong cache, label or pool changes one of them."""
    got = json.loads(json.dumps(D.point_estimates(data, D.score_all(data))))
    assert got == {k: rep[k] for k in got}


def test_generated_files_match_results_json(rep):
    for path, text in D.outputs(rep).items():
        assert D.read_text(path) == text, path


def test_the_document_carries_the_generated_tables(rep):
    """Every table of ``doc_tables`` is in the write-up under its own title, line for line."""
    doc = D.read_text(DOC)
    for title, lines in D.doc_tables(rep).items():
        assert title in doc and "\n".join(lines) in doc, title


def flat(text):
    """Prose with line breaks and block-quote marks removed."""
    return " ".join(re.sub(r"^> ?", "", text, flags=re.M).split())


def takeaway_facts(rep):
    """Every phrase of the takeaways that carries a measured number, written from results.json."""
    one, five, n = rep["one_epoch"], rep["five_epochs"]["all 14"], rep["per_split_counts"]
    gap = {(p, r): one[p][r]["gap"] for p in one for r in D.READS}
    later = {p: one[p]["0.30"]["gap_later_two_seeds"] for p in one}
    rel = {p: one[p]["0.30"]["dinov3_mean_minus_released"] for p in one}
    pr = rep["one_epoch_pr"]["all 14"]
    return [
        f"ConvNeXt V2 is {five['0.30']['diff']:+.3f} F1 at confidence 0.30 and "
        f"{five['max_f1']['diff']:+.3f} at max-F1",
        f"95% band of +/-{five['0.30']['seed_band']:.3f} for two seeds",
        f"ahead on {n['0.30']['five_epochs_n_splits_dinov3_ahead']} of 14 splits at 0.30 and on "
        f"{n['max_f1']['five_epochs_n_splits_dinov3_ahead']} of 14 at max-F1",
        f"on all 14: {gap['all 14', '0.30']:+.3f} at 0.30, {gap['all 14', 'max_f1']:+.3f} at "
        f"max-F1, {gap['all 14', 'sao_selected']:+.3f} at the threshold",
        f"every split equal weight, the gap is {gap[D.SPLIT_MEAN, '0.30']:+.3f}",
        f"recall ({pr['recall']['v2_mean']:.3f} to {pr['recall']['dinov3_mean']:.3f}) at nearly "
        f"equal precision ({pr['precision']['v2_mean']:.3f} to "
        f"{pr['precision']['dinov3_mean']:.3f})",
        f"laurens_mapillary ({gap['laurens_mapillary', '0.30']:+.2f}), "
        f"laurens_gsv ({gap['laurens_gsv', '0.30']:+.2f}) and "
        f"morgantown ({gap['morgantown', '0.30']:+.2f})",
        f"two later seeds alone give {later['laurens_mapillary']:+.3f} on laurens_mapillary and "
        f"{later['open-rig 4']:+.3f} on the four open-rig splits "
        f"({gap['open-rig 4', '0.30']:+.3f} with all three), and the same "
        f"{later['all 14']:+.3f} on all 14",
        f"Laurens splits the all-14 gap is {gap['all 14 minus Laurens', '0.30']:+.3f}",
        f"three-split GSV tier the gap is {gap['GSV tier', '0.30']:+.3f}",
        f"about {one['all 14']['0.30']['sds_above_the_nine_mean']['released']:.1f} standard "
        "deviations above",
        f"four open-rig splits ({rel['open-rig 4']:+.3f}), on all 14 ({rel['all 14']:+.3f}) and on "
        f"manual_gold ({rel['manual_gold']:+.3f}), and level on the seven US splits "
        f"({rel['US7']:+.3f}) and the GSV tier ({rel['GSV tier']:+.3f})"]


def test_the_takeaways_carry_the_built_numbers(rep):
    """Both ways: each phrase is there, and no decimal number is left that no phrase covers."""
    text = flat(D.read_text(DOC).split("## Key takeaways")[1].split("\n![")[0])
    for fact in takeaway_facts(rep):
        assert text.count(fact) == 1, fact
        text = text.replace(fact, "")
    assert not re.findall(r"\d\.\d+", text)


def test_the_body_quotes_the_built_intervals(rep):
    def pair(p, name, t="0.30"):
        f1 = rep["paired"][p][name][t]["f1"]
        return f"{f1['observed']:+.4f} [{f1['ci_lo']:+.4f}, {f1['ci_hi']:+.4f}]"
    text = flat(D.read_text(DOC))
    ci = {n: f"{rep['one_epoch'][n]['0.30']['gap']:+.4f} [{o['0.30'][0]:+.4f}, {o['0.30'][1]:+.4f}]"
          for n, o in rep["summary_intervals"].items()}
    for fact in (f"on all 14 is {ci['all 14']}, and on the split mean {ci[D.SPLIT_MEAN]}",
                 f"bootstrap gives {pair('all 14', 'a1_e1 - runa_e1')}",
                 f"DINOv3 is {pair('all 14', 'a1_e3 - runa_e5')} ahead on all 14 and "
                 f"{pair('open-rig 4', 'a1_e3 - runa_e5')} on open-rig 4"):
        assert fact in text, fact


def test_what_is_outside_the_single_seed_band(rep):
    """The sentence under Table A: the band is t(8), and one shown entry is outside it."""
    o, sd = rep["five_epochs"]["all 14"]["0.30"], rep["one_epoch"]["all 14"]["0.30"]
    assert o["seed_band"] == pytest.approx(2.306 * 2 ** 0.5 * sd["v2_nine_seeds"]["sd"], abs=2e-4)
    assert rep["per_split_counts"]["0.30"]["five_epochs_outside_band"] == []
    assert rep["per_split_counts"]["max_f1"]["five_epochs_outside_band"] == ["laurens_gsv"]


def test_f1_agrees_with_the_count_based_scorer(rep, data):
    """results.json goes through the bootstrap's arrays (``bp.metrics``). The plain tp / fp / fn
    scorer of ``operating_point_curve`` is a second path to the same F1."""
    for lab in D.ONE_EPOCH_LABELS + ("a1_e5", "runa_e5"):
        panos = [p for c in D.SPLITS for p in data[(lab, c)]]
        f1 = D.opc._score_at(panos, 0.30, D.radius_sq_for()).f1
        assert rep["checkpoints"][lab]["cells"]["all 14"]["0.30"] == pytest.approx(f1, abs=6e-5)


def test_the_two_scoring_hosts_agree(rep):
    """The V2 seeds mix makelab2 and klone caches. Allowed because the released checkpoint gives
    the same peaks on both hosts wherever the extractor was the same, and two V2 seeds re-scored
    on klone give the same counts."""
    det = rep["determinism"]
    for split in D.POST_FIX:
        o = det["released_hosts"][split]
        assert o["panos_same_peak_count"] == o["n_panos"], split
        assert o["max_abs_diff_where_counts_match"] < 1e-4, split
    assert det["x1lite"]["pass"] and det["x1lite"]["identical"] == det["x1lite"]["comparisons"] == 36
