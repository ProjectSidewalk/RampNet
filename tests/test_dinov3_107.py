"""#107 DINOv3 backbone arm: the committed caches, results and write-up agree.

CPU only, committed inputs only. Everything but the bootstrap intervals is recomputed here
(about 15 s); ``dinov3_107.py --check`` re-derives the intervals too (a few minutes).
"""
import json
import os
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
