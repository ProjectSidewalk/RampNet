"""The #276 Neon re-run (docs/vlm_prompt_276_neon.md): the frozen prompts, the pano sets, the
price the cost guard reads, the launcher's guards and the pre-registered reading.

The first block repeats #308's tests of the run-only knobs this branch copies from it
(retry budget, status counts, raw output, --stop-at), on the curb-ramp prompts.

No network and no google-genai calls."""
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts", "model_comparison"))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts", "analysis"))

import compare  # noqa: E402
import detectors  # noqa: E402
from detectors import CONFIDENCE_INSTRUCTION, GeminiDetector  # noqa: E402

R1 = "prompt276-argon-r1"


# --- the knobs copied from #308 --------------------------------------------------

def test_default_target_noun_keeps_the_confidence_instruction_and_key():
    a = GeminiDetector(model_id="gemini-4-neon", confidence=True)
    assert a.prompt.endswith(CONFIDENCE_INSTRUCTION)
    assert detectors.confidence_instruction() == CONFIDENCE_INSTRUCTION


def test_run_only_knobs_stay_out_of_the_signature(tmp_path):
    base = GeminiDetector(model_id="gemini-4-neon", confidence=True, prompt_body=R1)
    other = GeminiDetector(model_id="gemini-4-neon", confidence=True, prompt_body=R1,
                           concurrency=3, raw_out=str(tmp_path / "r.jsonl"),
                           retry_attempts=10, retry_max_delay=120.0,
                           labels={"experiment": "prompt276-neon"})
    assert base.signature() == other.signature()
    notes = other.run_notes()
    assert notes["labels"] == {"experiment": "prompt276-neon"}
    assert "http_status_counts" in notes


def test_retry_options_follow_the_knobs_and_count_statuses():
    pytest.importorskip("google.genai")
    det = GeminiDetector(model_id="gemini-4-neon", use_vertex=True, project="p",
                         retry_attempts=10, retry_max_delay=120.0)
    det._ensure_ready()
    opts = det._http_options
    assert opts.retry_options.attempts == 10 and opts.retry_options.max_delay == 120.0
    hook = opts.client_args["event_hooks"]["response"][0]
    for code in (429, 429, 200):
        hook(type("Resp", (), {"status_code": code})())
    assert det.run_notes()["http_status_counts"] == {"200": 1, "429": 2}


def test_stop_at_must_carry_a_timezone():
    assert compare.parse_stop_at("2026-12-07T03:30:00-08:00").utcoffset() == timedelta(hours=-8)
    with pytest.raises(ValueError):
        compare.parse_stop_at("2026-12-07T03:30:00")


def test_neon_price_row():
    from pricing import PRICING, estimate_cost
    assert PRICING["gemini-4-neon"]["as_of"] == "2026-12-06"
    assert estimate_cost("gemini-4-neon", 1_000_000, 1_000_000) == pytest.approx(18.0)


# --- the frozen prompts -------------------------------------------------------------

#: sha256 of the r1 prompt file as #288 ran it.
R1_SHA256 = "14ce446b6ec261f09114e3b4d149a5435f89675a3714d3d0bf240b9f54085ec9"
#: sha256 of json.dumps(signature, sort_keys=True) for the two Neon arms, pinned before
#: the first scored call: an edit to either prompt fails here.
FROZEN_SIGNATURES = {
    "zs": "a52d51eb57c995648de4688989241356037d78a5e3a5ba13dc9492e26b83f2b1",
    "r1": "20b8a3dd6406902b97b3aa4fb559cb3279dfd87a990ecd8dad94f13cefda657b",
}


def _sig_hex(det):
    return hashlib.sha256(json.dumps(det.signature(), sort_keys=True).encode("utf-8")).hexdigest()


def test_r1_text_is_the_one_288_ran():
    path = os.path.join(REPO_ROOT, "benchmark", "prompt_opt_276", "prompts", R1 + ".txt")
    with open(path, "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == R1_SHA256


@pytest.mark.parametrize("arm", ["zs", "r1"])
def test_the_two_neon_arm_signatures_are_frozen(arm):
    import run_neon_276 as L
    body = L.ARMS[arm]
    det = GeminiDetector(model_id="gemini-4-neon", confidence=True, prompt_body=body)
    assert _sig_hex(det) == FROZEN_SIGNATURES[arm]
    # the same prompt text #288 sent to Argon: only the model differs
    argon = GeminiDetector(model_id="gemini-4-argon", confidence=True, prompt_body=body)
    assert det.prompt == argon.prompt


# --- the pano sets ------------------------------------------------------------------

def test_neon_sets_are_committed_and_regenerate():
    out = subprocess.run([sys.executable, os.path.join(REPO_ROOT, "scripts", "analysis",
                                                       "prompt_opt_276_splits.py"), "--check"],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "neon_sets.json" in out.stdout


def test_neon_sets_shape():
    with open(os.path.join(REPO_ROOT, "benchmark", "prompt_opt_276", "neon_sets.json"),
              encoding="utf-8") as f:
        sets = json.load(f)
    with open(os.path.join(REPO_ROOT, "benchmark", "prompt_opt_276", "sao_paulo_split.json"),
              encoding="utf-8") as f:
        assert sets["pilot"] == json.load(f)["dev_select"][:10]
    for split in ("laurens_mapillary", "bayonne"):
        chunks = [c for c in sets["chunks"] if c["split"] == split]
        assert [p for c in chunks for p in c["panos"]] == sets["order"][split]
        assert all(len(c["panos"]) <= 20 for c in chunks)
    assert len(sets["order"]["laurens_mapillary"]) == 94
    assert len(sets["order"]["bayonne"]) == 125


# --- the launcher -------------------------------------------------------------------

def _row(experiment, cost, bundle="laurens_mapillary", **extra):
    labels = {"experiment": experiment} if experiment else None
    return {"bundle": bundle, "est_cost_usd": cost,
            "run_options": {"labels": labels, **extra}}


def test_spend_counts_only_rows_labelled_for_this_study(tmp_path):
    import run_neon_276 as L
    log = tmp_path / "u.jsonl"
    rows = [_row("prompt276-neon", 1.5), _row("prompt276-neon", 2.0, bundle="crosswalk_x"),
            _row("xwalk-274", 9.0, bundle="laurens_mapillary"), _row(None, 4.0)]
    log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert L.study_spend(str(log)) == pytest.approx(3.5)


def test_cost_guard_projects_the_next_chunk_pair():
    import run_neon_276 as L
    # 40 arm-panos at $0.20 x 1.25 = $10 projected
    assert L.cost_guard(spent=84.0, n_panos=20, rate=0.20, cap=95.0) is None
    assert L.cost_guard(spent=86.0, n_panos=20, rate=0.20, cap=95.0) is not None


def test_pilot_gate_bands():
    import run_neon_276 as L
    ok = {"calls": 120, "max_tokens": 1, "http_429": 1, "malformed": 0, "unparsed": 0,
          "failed_panos": 0, "forbidden": False}
    assert L.pilot_decision(dict(ok, rate=0.09))[0] == "full"
    assert L.pilot_decision(dict(ok, rate=0.12))[0] == "laurens"
    assert L.pilot_decision(dict(ok, rate=0.16))[0] == "stop"
    assert L.pilot_decision(dict(ok, rate=0.05, http_429=2))[0] == "stop"
    assert L.pilot_decision(dict(ok, rate=0.05, max_tokens=2))[0] == "stop"
    assert L.pilot_decision(dict(ok, rate=0.05, unparsed=1))[0] == "stop"
    assert L.pilot_decision(dict(ok, rate=0.05, failed_panos=1))[0] == "stop"
    assert L.pilot_decision(dict(ok, rate=0.05, forbidden=True))[0] == "stop"


def test_units_follow_the_pilot_decision():
    import run_neon_276 as L
    assert L.units_for("full") == ["L1", "L2", "B1", "B2", "L3", "B3"]
    assert L.units_for("laurens") == ["L1", "L2", "L3"]
    assert L.units_for("stop") == []


def test_n1_429_rule_counts_only_chunks_started_after_our_start():
    import run_neon_276 as L
    ours = datetime(2026, 12, 7, 7, 0, tzinfo=timezone.utc)
    recs = [{"start": "2026-12-07T02:11:23+00:00", "calls": 300,
             "http_status_counts": {"200": 300, "429": 54}},       # before us: ignored
            {"start": "2026-12-07T07:30:00+00:00", "calls": 300,
             "http_status_counts": {"200": 300, "429": 3}}]        # 1%: fine
    assert not L.n1_throttled(recs, ours)
    recs.append({"start": "2026-12-07T08:30:00+00:00", "calls": 300,
                 "http_status_counts": {"200": 300, "429": 7}})    # 2.3%
    assert L.n1_throttled(recs, ours)


def test_compare_args_fix_every_knob(tmp_path):
    import run_neon_276 as L
    stop = compare.parse_stop_at("2026-12-07T03:30:00-08:00")
    zs = L.compare_args("zs", "laurens_mapillary", "1", tmp_path / "c.txt", 3, stop,
                        "u.jsonl", str(tmp_path / "bench"))
    r1 = L.compare_args("r1", "laurens_mapillary", "1", tmp_path / "c.txt", 3, stop,
                        "u.jsonl", str(tmp_path / "bench"))
    assert "--prompt-body" not in zs and r1[r1.index("--prompt-body") + 1] == R1
    for cmd in (zs, r1):
        assert cmd[cmd.index("--models") + 1] == "gemini:gemini-4-neon"
        assert "--gemini-confidence" in cmd
        assert cmd[cmd.index("--gemini-concurrency") + 1] == "3"
        assert cmd[cmd.index("--stop-at") + 1] == "2026-12-07T03:30:00-08:00"
        assert "experiment=prompt276-neon" in cmd[cmd.index("--gemini-labels") + 1]
    # fresh cache per run, shared by the two arms of one run
    assert zs[zs.index("--cache-dir") + 1] == r1[r1.index("--cache-dir") + 1]
    other = L.compare_args("zs", "laurens_mapillary", "2", tmp_path / "c.txt", 3, stop,
                           "u.jsonl", str(tmp_path / "bench"))
    assert other[other.index("--cache-dir") + 1] != zs[zs.index("--cache-dir") + 1]


# --- the pre-registered reading -------------------------------------------------------

def _runs(*deltas_cis):
    return [{"delta": d, "ci95": list(ci)} for d, ci in deltas_cis]


def test_288s_three_argon_runs_read_not_confirmed():
    import prompt_276_neon as A
    runs = _runs((0.046, (0.0165, 0.0745)), (0.0166, (-0.012, 0.047)), (0.0189, (-0.013, 0.053)))
    assert A.read_runs(runs, floor=0.0275) == "not confirmed"


def test_a_consistent_gain_reads_confirmed_and_a_loss_reads_harm():
    import prompt_276_neon as A
    gain = _runs((0.06, (0.03, 0.09)), (0.05, (0.02, 0.08)))
    assert A.read_runs(gain, floor=0.02) == "r1 helps Neon"
    assert A.read_runs(gain, floor=0.055) == "not confirmed"         # smallest not above floor
    loss = _runs((-0.06, (-0.09, -0.03)), (-0.05, (-0.08, -0.02)))
    assert A.read_runs(loss, floor=0.02) == "r1 hurts Neon"


def test_one_run_is_no_claim():
    import prompt_276_neon as A
    assert A.read_runs(_runs((0.08, (0.05, 0.11))), floor=0.0) == "no claim"
    assert A.read_runs([], floor=0.0) == "no claim"


def test_a_split_is_complete_only_when_both_arms_cover_it():
    import prompt_276_neon as A
    pids = ["a", "b", "c"]
    assert A.complete({"zs": {"a", "b", "c"}, "r1": {"a", "b", "c"}}, pids)
    assert not A.complete({"zs": {"a", "b", "c"}, "r1": {"a", "b"}}, pids)
    assert A.paired({"zs": {"a", "b", "c"}, "r1": {"a", "c"}}, pids) == ["a", "c"]
