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
import types as pytypes
from pathlib import Path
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


@pytest.fixture
def genai_sdk(monkeypatch):
    """The real google-genai when it is installed; otherwise a stand-in for the few names
    GeminiDetector touches (config classes as plain attribute bags, and a Client that
    records its arguments), so these tests also run in CI, which installs
    requirements-dev.txt and not the SDK. Same fixture as #308's
    tests/test_crosswalk_gemini_legs_274.py (aa0a9439). Returns "real" or "stub"."""
    try:
        from google.genai import types  # noqa: F401
        return "real"
    except ImportError:
        pass

    class _Bag:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    t = pytypes.ModuleType("google.genai.types")
    for name in ("GenerateContentConfig", "ThinkingConfig", "HttpOptions", "HttpRetryOptions",
                 "Part"):
        setattr(t, name, type(name, (_Bag,), {}))
    g = pytypes.ModuleType("google.genai")
    g.types = t
    g.Client = type("Client", (_Bag,), {})
    try:
        import google
    except ImportError:
        google = pytypes.ModuleType("google")
        google.__path__ = []
        monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.genai", g)
    monkeypatch.setitem(sys.modules, "google.genai.types", t)
    monkeypatch.setattr(google, "genai", g, raising=False)
    return "stub"


def test_retry_options_follow_the_knobs_and_count_statuses(genai_sdk):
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


# --- review 1 of PR 310: the rest of #308's knob tests, so main is covered in either ----
# --- merge order (adapted from tests/test_crosswalk_gemini_legs_274.py at 89197189) ------

import threading  # noqa: E402

from detectors import PanoSample  # noqa: E402

NOUN = "marked crosswalk"


def test_target_noun_without_confidence_is_refused():
    with pytest.raises(ValueError):
        GeminiDetector(model_id="gemini-4-neon", target_noun=NOUN)


def test_argon_and_neon_price_rows_are_the_copied_ones():
    from pricing import PRICING
    assert (PRICING["gemini-4-neon"]["input_per_m"], PRICING["gemini-4-neon"]["output_per_m"]) == (3.0, 15.0)
    assert (PRICING["gemini-4-argon"]["input_per_m"], PRICING["gemini-4-argon"]["output_per_m"]) == (4.0, 20.0)


class _FR:
    name = "STOP"


class _Usage:
    prompt_token_count = 1300
    candidates_token_count = 20
    thoughts_token_count = 100
    total_token_count = 1420


class _FlakyModels:
    """One scored box per call, except that the FIRST call for the yaw-120 view raises."""

    def __init__(self):
        self.lock = threading.Lock()
        self.failed_once = False
        self.configs = []

    def generate_content(self, model, contents, config):
        image = contents[0]
        with self.lock:
            self.configs.append(config)
            fail = image.info.get("yaw") == 120 and not self.failed_once
            if fail:
                self.failed_once = True
        if fail:
            raise RuntimeError("429 RESOURCE_EXHAUSTED (fake)")
        cand = type("C", (), {"finish_reason": _FR()})()
        return type("R", (), {
            "candidates": [cand], "parsed": None, "usage_metadata": _Usage(),
            "model_version": "gemini-4-neon-001",
            "text": '[{"box_2d": [400, 200, 600, 400], "label": "curb ramp", "score": 80}]'})()


def _tagged_views(monkeypatch):
    import equirect_tiling
    real = equirect_tiling.equirect_to_perspective

    def tagged(pano, view):
        im = real(pano, view)
        im.info["yaw"] = int(round(view.yaw_deg))
        return im
    monkeypatch.setattr(equirect_tiling, "equirect_to_perspective", tagged)


def _pano(tmp_path, name="p1"):
    from PIL import Image
    path = tmp_path / f"{name}.jpg"
    Image.new("RGB", (256, 128), (90, 90, 90)).save(path)
    return PanoSample(name, str(path), 256, 128, {})


def _raw_det(tmp_path, models):
    det = GeminiDetector(model_id="gemini-4-neon", confidence=True, prompt_body=R1,
                         target_noun=NOUN, concurrency=6,
                         raw_out=str(tmp_path / "raw" / "leg" / "city.jsonl"),
                         labels={"experiment": "prompt276-neon", "arm": "r1"})
    det._client = type("Client", (), {"models": models})()
    return det


def test_raw_out_marks_the_failed_attempt_and_appends_the_retry(tmp_path, monkeypatch, genai_sdk):
    _tagged_views(monkeypatch)
    models = _FlakyModels()
    det = _raw_det(tmp_path, models)
    sample = _pano(tmp_path)
    with pytest.raises(RuntimeError):
        det.detect(sample)
    assert det.detect(sample)
    lines = [json.loads(l) for l in (tmp_path / "raw" / "leg" / "city.jsonl").read_bytes()
             .decode("utf-8").split("\n") if l]
    attempts = {}
    for l in lines:
        attempts.setdefault(l["attempt_id"], []).append(l)
    assert len(attempts) == 2                      # appended, and a new id per attempt
    first, second = [attempts[a] for a in dict.fromkeys(l["attempt_id"] for l in lines)]
    assert len(first) == 6 and all(l["pano_ok"] is False for l in first)
    failed = [l for l in first if l["error"]]
    assert len(failed) == 1 and failed[0]["view_index"] == 2
    assert len(second) == 6 and all(l["pano_ok"] is True for l in second)
    assert second[0]["finish_reason"] == "STOP" and second[0]["thoughts_tokens"] == 100
    assert second[0]["text"].startswith('[{"box_2d"')   # the answer text is kept verbatim
    # the request labels reach every call
    assert all(c.labels == {"experiment": "prompt276-neon", "arm": "r1"} for c in models.configs)


def test_raw_out_is_lf_on_every_platform(tmp_path, monkeypatch, genai_sdk):
    _tagged_views(monkeypatch)
    models = _FlakyModels()
    models.failed_once = True
    _raw_det(tmp_path, models).detect(_pano(tmp_path))
    data = (tmp_path / "raw" / "leg" / "city.jsonl").read_bytes()
    assert b"\r\n" not in data and data.endswith(b"\n")


class _CountingDetector:
    name = "gemini"
    model_id = "fake"

    def __init__(self):
        self.calls = 0
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}

    def signature(self):
        return {"fake": 1}

    def prepare(self):
        pass

    def detect(self, sample):
        self.calls += 1
        self.usage["calls"] += 1
        return [(0.5, 0.5, 0.9)]


def test_stop_at_starts_no_new_pano_in_either_loop_and_the_row_records_it(tmp_path):
    from rampnet.detection_eval import GroundTruth
    records = {p: {"pano": {"panorama_id": p, "width": 8, "height": 4}} for p in "abcd"}
    # a, b are scored panos; c, d detect-only: --stop-at must hold in both loops
    gts = {p: GroundTruth(gt_points=[], ignore_points=[], fn_confirmed=True) for p in "ab"}
    cache = compare.DetectionCache(str(tmp_path / "cache"))
    det = _CountingDetector()
    timing = {}
    past = datetime.now(timezone.utc) - timedelta(seconds=1)
    run = compare.score_model(det, records, gts, str(tmp_path), 0.01, "fake", "city", cache,
                              timing=timing, detect_only=list("cd"), stop_at=past)
    assert det.calls == 0 and timing["stopped_at"]
    compare.report_usage(det, "fake", "city", len(run.scored), str(tmp_path / "u.jsonl"),
                         timing={**timing, "panos_called": 1})
    row = json.loads((tmp_path / "u.jsonl").read_text().splitlines()[-1])
    assert row["stopped_at"] == timing["stopped_at"]
    det2 = _CountingDetector()
    compare.score_model(det2, records, gts, str(tmp_path), 0.01, "fake", "city2", cache,
                        timing={}, detect_only=list("cd"),
                        stop_at=datetime.now(timezone.utc) + timedelta(hours=1))
    assert det2.calls == len(gts) + 2


def test_exit_status_tells_a_deadline_from_an_outage():
    assert compare.exit_status([]) == 0
    assert compare.exit_status([("g", "stopped at --stop-at (t)")]) == compare.EXIT_STOPPED == 4
    assert compare.exit_status([("g", "stopped at --stop-at (t)"),
                                ("h", "10 consecutive failures")]) == compare.EXIT_INCOMPLETE == 3


# --- review 1: the interval and floor clauses of the reading ---------------------------

def test_a_gain_above_the_floor_with_an_interval_across_zero_is_not_confirmed():
    import prompt_276_neon as A
    runs = _runs((0.06, (0.03, 0.09)), (0.05, (-0.01, 0.11)))
    assert A.read_runs(runs, floor=0.02) == "not confirmed"
    harm = _runs((-0.06, (-0.09, -0.03)), (-0.05, (-0.11, 0.01)))
    assert A.read_runs(harm, floor=0.02) == "not confirmed"


def test_every_run_must_agree_in_sign():
    import prompt_276_neon as A
    assert A.read_runs(_runs((0.06, (0.03, 0.09)), (-0.05, (-0.08, -0.02))), floor=0.0) == \
        "not confirmed"


def test_the_smallest_difference_must_exceed_the_floor_strictly():
    import prompt_276_neon as A
    gain = _runs((0.06, (0.03, 0.09)), (0.05, (0.02, 0.08)))
    assert A.read_runs(gain, floor=0.05) == "not confirmed"
    loss = _runs((-0.06, (-0.09, -0.03)), (-0.05, (-0.08, -0.02)))
    assert A.read_runs(loss, floor=0.05) == "not confirmed"
    assert A.read_runs(loss, floor=0.049) == "r1 hurts Neon"


# --- review 1: launcher control flow ----------------------------------------------------

def test_n1_alive_does_not_find_itself_and_finds_a_real_process():
    import uuid
    import run_neon_276 as L
    tag = "neon276probe" + uuid.uuid4().hex[:10]
    assert L.n1_alive(tag) is False
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", tag])
    try:
        assert L.n1_alive(tag) is True
    finally:
        p.kill()
        p.wait()


def test_pilot_gate_boundaries_and_malformed_boxes():
    import run_neon_276 as L
    ok = {"calls": 120, "max_tokens": 0, "http_429": 0, "malformed": 0, "unparsed": 0,
          "failed_panos": 0, "forbidden": False}
    assert L.pilot_decision(dict(ok, rate=0.10))[0] == "full"
    assert L.pilot_decision(dict(ok, rate=0.15))[0] == "laurens"
    assert L.pilot_decision(dict(ok, rate=0.05, malformed=1))[0] == "stop"
    assert L.pilot_decision(dict(ok, rate=None))[0] == "stop"


def test_cost_guard_allows_exactly_the_cap_and_rate_is_per_pano(tmp_path):
    import run_neon_276 as L
    assert L.cost_guard(spent=85.0, n_panos=20, rate=0.20, cap=95.0) is None    # 85 + 10 == 95
    log = tmp_path / "u.jsonl"
    rows = [dict(_row("prompt276-neon", 2.0), panos_called=10),
            dict(_row("prompt276-neon", 4.0), panos_called=30)]
    log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert L.measured_rate(str(log)) == pytest.approx(0.15)


def test_compare_args_pin_the_retry_budget_labels_and_per_arm_raw_out(tmp_path):
    import run_neon_276 as L
    stop = compare.parse_stop_at("2026-12-07T03:30:00-08:00")
    cmds = {a: L.compare_args(a, "laurens_mapillary", "2", tmp_path / "c.txt", 6, stop,
                              "u.jsonl", str(tmp_path)) for a in L.ARMS}
    for arm, cmd in cmds.items():
        assert cmd[cmd.index("--gemini-retry-attempts") + 1] == "10"
        assert cmd[cmd.index("--gemini-retry-max-delay") + 1] == "120"
        assert cmd[cmd.index("--gemini-labels") + 1] == f"experiment=prompt276-neon,arm={arm},run=2"
    raws = {cmd[cmd.index("--gemini-raw-out") + 1] for cmd in cmds.values()}
    assert len(raws) == 2


def _write_raw(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(l) + "\n" for l in lines), encoding="utf-8")


def test_done_panos_and_raw_stats_read_the_raw_output(tmp_path, monkeypatch):
    import run_neon_276 as L
    monkeypatch.setattr(L, "OUT", tmp_path)
    _write_raw(L.raw_path("1", "zs", "s"), [
        {"pano_id": "a", "pano_ok": True, "finish_reason": "STOP", "text": "[]"},
        {"pano_id": "b", "pano_ok": False, "finish_reason": "MAX_TOKENS", "text": "[{\"box"},
        {"pano_id": "c", "pano_ok": True, "finish_reason": "MAX_TOKENS", "text": ""}])
    assert L.done_panos("1", "zs", "s") == {"a", "c"}
    assert L.raw_stats("1", "zs", "s", {"a", "b", "c"}) == (2, 1)
    assert L.raw_stats("1", "zs", "s", {"a"}) == (0, 0)


def test_pilot_stats_read_only_the_pilot_rows(tmp_path, monkeypatch):
    import run_neon_276 as L
    monkeypatch.setattr(L, "OUT", tmp_path)
    for arm in L.ARMS:
        _write_raw(L.raw_path("pilot", arm, "sao_paulo"),
                   [{"pano_id": "p", "pano_ok": True, "finish_reason": "STOP", "text": "[]"}])
    log = tmp_path / "u.jsonl"
    rows = [dict(_row("prompt276-neon", 1.0), panos_called=10, calls=60),
            dict(_row("prompt276-neon", 50.0), panos_called=10, calls=60)]
    rows[0]["run_options"]["labels"]["run"] = "pilot"
    rows[1]["run_options"]["labels"]["run"] = "1"
    log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    s = L.pilot_stats(str(log), ["p"])
    assert s["calls"] == 60 and s["rate"] == pytest.approx(0.1) and s["failed_panos"] == 0


class _Args:
    def __init__(self, **kw):
        self.stop_new_after = datetime.now(timezone.utc) + timedelta(hours=1)
        self.cap_usd = 95.0
        self.n1_runs = None
        self.__dict__.update(kw)


def test_guards_stop_on_the_clock(tmp_path):
    import run_neon_276 as L
    args = _Args(stop_new_after=datetime.now(timezone.utc) - timedelta(seconds=1))
    assert "stop-new-after" in L.guards(args, str(tmp_path / "u.jsonl"), 20, {"since": None})


def test_guards_sleep_on_429s_and_stop_on_the_third_trigger(tmp_path, monkeypatch):
    import run_neon_276 as L
    slept = []
    monkeypatch.setattr(L.time, "sleep", lambda s: slept.append(s))
    hot = {"zs": {"http_status_counts": {"200": 100, "429": 3}, "calls": 100}}
    state = {"since": None, "last": dict(hot)}
    assert L.guards(_Args(), str(tmp_path / "u.jsonl"), 20, state) is None
    assert slept == [L.SLEEP_S] and state["sleeps"] == 1
    state["last"] = dict(hot)
    assert L.guards(_Args(), str(tmp_path / "u.jsonl"), 20, state) is None
    state["last"] = dict(hot)
    assert "two 20-minute sleeps" in L.guards(_Args(), str(tmp_path / "u.jsonl"), 20, state)
    assert len(slept) == 2


def _rec(**kw):
    r = {"forbidden": False, "exit": 0, "missing_after": 0,
         "http_status_counts": {"200": 1}, "calls": 1}
    r.update(kw)
    return r


@pytest.mark.parametrize("alive,conc", [(True, 3), (False, 6)])
def test_run_chunk_concurrency_follows_n1(monkeypatch, alive, conc):
    import run_neon_276 as L
    seen = []
    monkeypatch.setattr(L, "guards", lambda *a, **k: None)
    monkeypatch.setattr(L, "n1_alive", lambda *a, **k: alive)
    monkeypatch.setattr(L, "run_pair", lambda u, n, ids, args, log, c, att:
                        seen.append(c) or {a: _rec() for a in L.ARMS})
    assert L.run_chunk("L1", "x", ["p"], None, "u", {}) is None
    assert seen == [conc]


@pytest.mark.parametrize("rec,why", [(dict(forbidden=True), "403"), (dict(exit=4), "clock"),
                                     (dict(exit=124), "clock")])
def test_run_chunk_stops_on_403_and_the_clock(monkeypatch, rec, why):
    import run_neon_276 as L
    monkeypatch.setattr(L, "guards", lambda *a, **k: None)
    monkeypatch.setattr(L, "n1_alive", lambda *a, **k: False)
    monkeypatch.setattr(L, "run_pair", lambda *a: {"zs": _rec(**rec), "r1": _rec()})
    assert why in L.run_chunk("L1", "x", ["p"], None, "u", {})


def test_launcher_constants_and_defaults_are_the_pre_registered_ones(monkeypatch):
    """docs/vlm_prompt_276_neon.md, Guards: these values were fixed before the first call."""
    import run_neon_276 as L
    assert (L.RATE_FULL, L.RATE_MAX, L.SAFETY, L.THROTTLE_FRAC) == (0.10, 0.15, 1.25, 0.02)
    assert (L.SLEEP_S, L.MAX_SLEEPS, L.PRIOR_RATE) == (1200, 2, 0.40)
    monkeypatch.setattr(L, "chain", lambda args: args)        # parse only, run nothing
    args = L.main([])
    assert args.stop_new_after == compare.parse_stop_at("2026-12-07T03:00:00-08:00")
    assert args.stop_at == compare.parse_stop_at("2026-12-07T03:30:00-08:00")
    assert args.kill_at == compare.parse_stop_at("2026-12-07T04:00:00-08:00")
    assert args.cap_usd == 95.0 and args.n1_runs is None


def test_n1_alive_reads_an_unknown_answer_as_alive(monkeypatch):
    import run_neon_276 as L
    if os.name != "nt":
        pytest.skip("the conservative fallback is on the Windows branch, where the run happened")

    def boom(*a, **k):
        raise OSError("no shell")
    monkeypatch.setattr(L.subprocess, "run", boom)
    assert L.n1_alive("anything") is True


def test_frac_429_is_over_all_calls():
    import run_neon_276 as L
    assert L.frac_429({"200": 97, "429": 3}, 100) == pytest.approx(0.03)
    assert L.frac_429({}, 0) == 0.0


def test_guards_cost_uses_the_higher_of_the_ledger_and_pilot_rates(tmp_path):
    import run_neon_276 as L
    log = tmp_path / "u.jsonl"
    log.write_text(json.dumps(dict(_row("prompt276-neon", 80.0), panos_called=400)) + "\n",
                   encoding="utf-8")                               # $0.20 an arm-pano
    assert L.guards(_Args(), str(log), 20, {"since": None, "pilot_rate": 0.10}) is None
    # the ledger's 0.20 is the higher rate: 80 + 10 = 90 > 87 (the pilot's 0.10 gives 85)
    assert "> cap" in L.guards(_Args(cap_usd=87.0), str(log), 20,
                               {"since": None, "pilot_rate": 0.10})
    why = L.guards(_Args(), str(log), 20, {"since": None, "pilot_rate": 0.40})   # 80 + 20 > 95
    assert why and "> cap" in why
    empty = tmp_path / "none.jsonl"                                # no rows yet: PRIOR_RATE
    assert "> cap" in L.guards(_Args(cap_usd=19.0), str(empty), 20, {"since": None})


# --- review 2: the scorer's --check, as CI runs it (no Argon caches) --------------------

@pytest.fixture(scope="module")
def neon_built():
    import prompt_276_neon as A
    return A.build()


@pytest.mark.parametrize("tamper,ok", [
    (None, True),
    (("md", lambda b: b.replace(b"not confirmed", b"confirmed", 1)), False),
    (("json", lambda b: b.replace(b"\n", b"\r\n")), False),
    (("json", lambda b: b.rstrip(b"\n")), False),
    (("md", lambda b: b + b"\n"), False),
])
def test_check_byte_compares_both_files_without_the_argon_caches(tmp_path, monkeypatch,
                                                                 neon_built, tamper, ok):
    import copy
    import prompt_276_neon as A
    files = {"json": tmp_path / "neon_results.json", "md": tmp_path / "neon_results.md"}
    files["json"].write_bytes(Path(A.OUT_JSON).read_bytes())
    files["md"].write_bytes(Path(A.OUT_MD).read_bytes())
    if tamper:
        which, f = tamper
        files[which].write_bytes(f(files[which].read_bytes()))
    monkeypatch.setattr(A, "OUT_JSON", str(files["json"]))
    monkeypatch.setattr(A, "OUT_MD", str(files["md"]))
    monkeypatch.setattr(A, "build", lambda dirs=(): copy.deepcopy(neon_built))
    assert A.main(["--check"]) == (0 if ok else 1)



# --- review 2: n1_alive on every platform, the detect-only deadline, launcher gaps -------

def _capture_run(monkeypatch, L, result):
    seen = []

    def fake(cmd, **kw):
        seen.append(cmd)
        if isinstance(result, Exception):
            raise result
        return subprocess.CompletedProcess(cmd, result[0], stdout=result[1], stderr="")
    monkeypatch.setattr(L.subprocess, "run", fake)
    return seen


def test_n1_alive_windows_search_excludes_itself(monkeypatch):
    import run_neon_276 as L
    monkeypatch.setattr(L.os, "name", "nt")
    seen = _capture_run(monkeypatch, L, (0, "0\n"))
    assert L.n1_alive("tag123") is False
    ps = seen[0][-1]
    assert "$_.ProcessId -ne $PID" in ps and "*tag123*" in ps
    _capture_run(monkeypatch, L, (0, "1\n"))
    assert L.n1_alive("tag123") is True
    _capture_run(monkeypatch, L, OSError("no powershell"))
    assert L.n1_alive("tag123") is True


@pytest.mark.parametrize("result,alive", [((0, "4242\n"), True), ((1, ""), False),
                                          ((2, ""), True), (OSError("no pgrep"), True)])
def test_n1_alive_posix_reads_an_unknown_answer_as_alive(monkeypatch, result, alive):
    import run_neon_276 as L
    monkeypatch.setattr(L.os, "name", "posix")
    seen = _capture_run(monkeypatch, L, result)
    assert L.n1_alive("tag123") is alive
    assert seen[0][:4] == ["pgrep", "-f", "--", "tag123"]


def test_stop_at_reached_inside_the_detect_only_loop(tmp_path, monkeypatch, capsys):
    from rampnet.detection_eval import GroundTruth
    t0 = datetime(2026, 12, 7, 11, 0, tzinfo=timezone.utc)
    clock = [0]

    class FakeDT(datetime):
        @classmethod
        def now(cls, tz=None):
            return t0 + timedelta(seconds=clock[0])
    monkeypatch.setattr(compare, "datetime", FakeDT)

    class Ticking(_CountingDetector):
        def detect(self, sample):
            clock[0] += 1                                  # each pano takes one second
            return super().detect(sample)

    records = {p: {"pano": {"panorama_id": p, "width": 8, "height": 4}} for p in "abcd"}
    gts = {p: GroundTruth(gt_points=[], ignore_points=[], fn_confirmed=True) for p in "ab"}
    cache = compare.DetectionCache(str(tmp_path / "cache"))
    # the deadline falls after a, b (scored) and c (detect-only): d must not start
    det = Ticking()
    timing = {}
    compare.score_model(det, records, gts, str(tmp_path), 0.01, "fake", "city", cache,
                        timing=timing, detect_only=list("cd"),
                        stop_at=t0 + timedelta(seconds=2.5))
    assert det.calls == 3 and timing["stopped_at"]
    # stopped in the scored loop: the detect-only loop starts nothing and says so once
    clock[0] = 0
    capsys.readouterr()
    det2 = Ticking()
    compare.score_model(det2, records, gts, str(tmp_path), 0.01, "fake", "city2", cache,
                        timing={}, detect_only=list("cd"), stop_at=t0 + timedelta(seconds=0.5))
    assert det2.calls == 1
    assert capsys.readouterr().out.count("reached; no new pano started") == 1


def test_run_chunk_stops_when_a_guard_says_so(monkeypatch):
    import run_neon_276 as L
    monkeypatch.setattr(L, "guards", lambda *a, **k: "spent $90 + projected $10 > cap $95")
    monkeypatch.setattr(L, "run_pair", lambda *a: pytest.fail("run_pair after a guard stop"))
    assert "> cap" in L.run_chunk("L1", "x", ["p"], None, "u", {})


def test_run_chunk_retries_missing_panos_and_resets_the_sleep_counter(monkeypatch):
    import run_neon_276 as L
    calls = []
    monkeypatch.setattr(L, "guards", lambda *a, **k: None)
    monkeypatch.setattr(L, "n1_alive", lambda *a, **k: False)
    outcomes = [{"zs": _rec(missing_after=2), "r1": _rec()},
                {"zs": _rec(), "r1": _rec()}]
    monkeypatch.setattr(L, "run_pair", lambda u, n, ids, args, log, c, att:
                        calls.append(att) or outcomes[len(calls) - 1])
    state = {"sleeps": 1}
    assert L.run_chunk("L1", "x", ["p"], None, "u", state) is None
    assert calls == [1, 2] and state["sleeps"] == 0
    monkeypatch.setattr(L, "run_pair", lambda *a: {"zs": _rec(missing_after=1), "r1": _rec()})
    assert "incomplete after three attempts" in L.run_chunk("L1", "x", ["p"], None, "u", {})


def test_guards_sleep_on_a_new_n1_chunk_over_2_percent_and_only_once(tmp_path, monkeypatch):
    import run_neon_276 as L
    slept = []
    monkeypatch.setattr(L.time, "sleep", lambda s: slept.append(s))
    since = datetime(2026, 12, 7, 5, 0, tzinfo=timezone.utc)
    n1 = tmp_path / "N1.jsonl"
    n1.write_text(json.dumps({"start": "2026-12-07T05:10:00+00:00", "calls": 100,
                              "http_status_counts": {"200": 97, "429": 3}}) + "\n" +
                  json.dumps({"start": "2026-12-07T04:50:00+00:00", "calls": 100,
                              "http_status_counts": {"429": 50}}) + "\n", encoding="utf-8")
    state = {"since": since}
    args = _Args(n1_runs=str(n1))
    assert L.guards(args, str(tmp_path / "u.jsonl"), 20, state) is None
    assert slept == [L.SLEEP_S]
    assert L.guards(args, str(tmp_path / "u.jsonl"), 20, state) is None
    assert slept == [L.SLEEP_S]                    # the same N1 chunk does not count twice


def test_pilot_stats_count_every_failure(tmp_path, monkeypatch):
    import run_neon_276 as L
    monkeypatch.setattr(L, "OUT", tmp_path)
    _write_raw(L.raw_path("pilot", "zs", "sao_paulo"), [
        {"pano_id": "p", "pano_ok": True, "finish_reason": "MAX_TOKENS", "text": "[{"}])
    _write_raw(L.raw_path("pilot", "r1", "sao_paulo"), [
        {"pano_id": "q", "pano_ok": True, "finish_reason": "STOP", "text": "[]"}])
    row = dict(_row("prompt276-neon", 1.0), panos_called=4, calls=12)
    row["run_options"]["labels"]["run"] = "pilot"
    row["run_options"]["http_status_counts"] = {"200": 10, "429": 2}
    row["run_options"]["malformed_boxes"] = 3
    log = tmp_path / "u.jsonl"
    log.write_text(json.dumps(row) + "\n", encoding="utf-8")
    s = L.pilot_stats(str(log), ["p", "q"])
    assert (s["max_tokens"], s["unparsed"], s["http_429"], s["malformed"]) == (1, 1, 2, 3)
    assert s["failed_panos"] == 2                  # q missing from zs, p from r1


def test_guards_stop_at_exactly_the_stop_new_after_time(tmp_path, monkeypatch):
    import run_neon_276 as L
    t = datetime(2026, 12, 7, 11, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(L, "now", lambda: t)
    assert "stop-new-after" in L.guards(_Args(stop_new_after=t), str(tmp_path / "u.jsonl"), 20,
                                        {"since": None})



def test_an_interval_bound_of_exactly_zero_does_not_exclude_zero():
    import prompt_276_neon as A
    help_ = _runs((0.06, (0.0, 0.09)), (0.05, (0.02, 0.08)))
    harm = _runs((-0.06, (-0.09, 0.0)), (-0.05, (-0.08, -0.02)))
    assert A.read_runs(help_, floor=0.01) == "not confirmed"
    assert A.read_runs(harm, floor=0.01) == "not confirmed"


# --- review 2 answers: run_pair's 403 reading, and a stopped leg through main() ---------

@pytest.mark.parametrize("output,forbidden", [
    ("google.genai.errors.ClientError: 403 PERMISSION_DENIED. {'error': ...}\n", True),
    ("[gemini-4-neon] 20 panos, 0 failures\n", False)])
def test_run_pair_reads_a_403_from_the_arm_logs(tmp_path, monkeypatch, output, forbidden):
    """run_chunk's 403 stop depends on run_pair setting ``forbidden`` from each arm's log;
    the run_chunk tests replace run_pair, so this is the only test of that reading."""
    import run_neon_276 as L
    monkeypatch.setattr(L, "OUT", tmp_path)
    started = []

    class FakePopen:
        def __init__(self, cmd, stdout=None, stderr=None, cwd=None):
            started.append(cmd)
            stdout.write(output)

        def wait(self, timeout=None):
            return 1 if forbidden else 0

        def kill(self):
            pass
    monkeypatch.setattr(L.subprocess, "Popen", FakePopen)
    now = datetime.now(timezone.utc)
    args = _Args(stop_at=now + timedelta(minutes=30), kill_at=now + timedelta(hours=1),
                 bundle_root=str(tmp_path))
    recs = L.run_pair("L1", "c01", ["p"], args, str(tmp_path / "u.jsonl"), 3, 1)
    assert len(started) == len(L.ARMS)
    assert {a: r["forbidden"] for a, r in recs.items()} == {a: forbidden for a in L.ARMS}
    assert all(r["missing_after"] == 1 for r in recs.values())


def test_main_marks_a_stopped_leg_incomplete_and_exits_stopped(tmp_path, monkeypatch, capsys):
    """Copied from #308's tests/test_crosswalk_gemini_legs_274.py (its section 10), so the
    copied compare.py is covered here whichever PR merges first: the deadline passes during
    the first scored pano, exactly one pano is called, the ledger row carries stopped_at, the
    leg is reported incomplete and main() exits EXIT_STOPPED."""
    t0 = datetime(2026, 12, 7, 3, 0, tzinfo=timezone.utc)
    clock = {"now": t0}

    class _Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return clock["now"]

    class _SlowFirst(_CountingDetector):
        def detect(self, sample):          # the first pano outlasts the deadline
            if self.calls == 0:
                clock["now"] = t0 + timedelta(hours=1)
            return super().detect(sample)

    monkeypatch.setattr(compare, "datetime", _Clock)
    det = _SlowFirst()
    # main() reads the checkout's .env into os.environ; keep that out of later tests
    monkeypatch.setattr(compare, "load_dotenv_for_run", lambda *a, **k: None)
    monkeypatch.setattr(compare, "build_detector",
                        lambda provider, model_id, records, args: ("leg", det))
    log = tmp_path / "usage_log.jsonl"
    monkeypatch.setattr(sys, "argv", ["compare.py", os.path.join(REPO_ROOT, "benchmark", "richmond"),
                                      "--models", "rampnet", "--no-cache", "--usage-log", str(log),
                                      "--stop-at", (t0 + timedelta(minutes=30)).isoformat()])
    assert compare.main() == compare.EXIT_STOPPED
    assert det.calls == 1
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1 and rows[0]["stopped_at"] and rows[0]["panos_called"] == 1
    out = capsys.readouterr().out
    assert "stopped at --stop-at" in out and "INCOMPLETE" in out
