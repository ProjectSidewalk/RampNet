"""The #274 Gemini crosswalk legs (docs/crosswalk_gemini_legs_274.md): the run-only knobs
added for them (target noun, raw per-view output, retry budget, --stop-at), the frozen
crosswalk prompts, the prices the cost guard reads, and the launcher's guard logic.

No network and no google-genai calls: the Gemini client is a fake. Where google-genai is
not installed (CI installs requirements-dev.txt, not requirements-vlm.txt), the tests that
need its config classes get a minimal stand-in (``genai_sdk``), so they run there too."""
import hashlib
import json
import os
import sys
import threading
import types as pytypes
from datetime import datetime, timedelta, timezone

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts", "model_comparison"))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts", "analysis"))

import compare  # noqa: E402
import detectors  # noqa: E402
from detectors import CONFIDENCE_INSTRUCTION, GeminiDetector, PanoSample  # noqa: E402

BODIES = ("crosswalk-v1", "crosswalk-expert")
NOUN = "marked crosswalk"


# --- 1. target noun -----------------------------------------------------------

def test_default_target_noun_keeps_the_confidence_instruction_and_key():
    """Unset, the noun is "curb ramp" and the instruction is the as-run constant, so no
    cached #276 confidence leg changes key."""
    a = GeminiDetector(model_id="gemini-4-argon", confidence=True)
    assert a.prompt.endswith(CONFIDENCE_INSTRUCTION)
    assert detectors.confidence_instruction() == CONFIDENCE_INSTRUCTION
    assert GeminiDetector(model_id="gemini-4-argon", confidence=True,
                          target_noun="curb ramp").signature() == a.signature()


@pytest.mark.parametrize("body", BODIES)
def test_crosswalk_prompts_never_say_curb(body):
    det = GeminiDetector(model_id="gemini-4-neon", confidence=True, prompt_body=body,
                         target_noun=NOUN)
    assert "curb" not in det.prompt.lower()
    assert det.prompt.endswith(detectors.confidence_instruction(NOUN))
    assert NOUN in det.prompt


def test_target_noun_without_confidence_is_refused():
    # The noun only reaches the confidence sentence; set alone it would do nothing.
    with pytest.raises(ValueError):
        GeminiDetector(model_id="gemini-4-neon", target_noun=NOUN)


# --- 6. the frozen prompts ----------------------------------------------------

# sha256 of json.dumps(signature, sort_keys=True) for each of the four legs. The
# prompt text is in the signature, so an edit to either prompt file fails here.
FROZEN_SIGNATURES = {
    ("gemini-4-neon", "crosswalk-v1"):
        "16d786914fc1f3dc4acff8d3fdfaa86886975d59bb2bc262122320075edf866a",
    ("gemini-3.8-flash", "crosswalk-v1"):
        "189b5d9ddda556ffb61c6a7c8b4b72d39a30ec2f73a9f75bdd7840acc10265b5",
    ("gemini-4-neon", "crosswalk-expert"):
        "2847d279cb307a2f6e66266555e2a4d20b682be8c5528ff4d0594142c7a2ba6d",
    ("gemini-3.8-flash", "crosswalk-expert"):
        "dbe321d29e5591718fbd6ff56104f5e0cc137a7f6278ba4ce43718909a889f4a",
}


def _sig_hex(det):
    return hashlib.sha256(json.dumps(det.signature(), sort_keys=True).encode("utf-8")).hexdigest()


@pytest.mark.parametrize("mid,body", sorted(FROZEN_SIGNATURES))
def test_the_four_leg_signatures_are_frozen(mid, body):
    det = GeminiDetector(model_id=mid, confidence=True, prompt_body=body, target_noun=NOUN)
    assert _sig_hex(det) == FROZEN_SIGNATURES[(mid, body)]


# --- 2. raw per-view output ---------------------------------------------------

@pytest.fixture
def genai_sdk(monkeypatch):
    """The real google-genai when it is installed; otherwise a stand-in for the few names
    GeminiDetector touches (config classes as plain attribute bags, and a Client that
    records its arguments). The detector logic under test is ours either way: the per-view
    raw record, the retry knobs and the status hook. Returns "real" or "stub"."""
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


class _FR:
    name = "STOP"


class _Usage:
    prompt_token_count = 1300
    candidates_token_count = 20
    thoughts_token_count = 100
    total_token_count = 1420


class _FlakyModels:
    """Answers every call with one scored box, except that the FIRST call for the view
    at yaw 120 raises (a view that exhausted its retries)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.failed_once = False
        self.calls = 0

    def generate_content(self, model, contents, config):
        image = contents[0]
        with self.lock:
            self.calls += 1
            fail = image.info.get("yaw") == 120 and not self.failed_once
            if fail:
                self.failed_once = True
        if fail:
            raise RuntimeError("429 RESOURCE_EXHAUSTED (fake)")
        cand = type("C", (), {"finish_reason": _FR()})()
        return type("R", (), {
            "candidates": [cand], "parsed": None, "usage_metadata": _Usage(),
            "model_version": "gemini-4-neon-001",
            "text": '[{"box_2d": [400, 200, 600, 400], "label": "marked crosswalk", "score": 80}]'})()


def _tagged_views(monkeypatch):
    """Make each reprojected view carry its yaw, so the fake can fail one by view."""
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
    det = GeminiDetector(model_id="gemini-4-neon", confidence=True, prompt_body="crosswalk-v1",
                         target_noun=NOUN, concurrency=6,
                         raw_out=str(tmp_path / "raw" / "leg" / "city.jsonl"))
    det._client = type("Client", (), {"models": models})()
    return det


def test_raw_out_marks_the_failed_attempt_and_the_retry_gets_a_new_id(tmp_path, monkeypatch,
                                                                      genai_sdk):
    _tagged_views(monkeypatch)
    models = _FlakyModels()
    det = _raw_det(tmp_path, models)
    sample = _pano(tmp_path)
    with pytest.raises(RuntimeError):
        det.detect(sample)           # attempt 1: the yaw-120 view fails, the pano fails
    pts = det.detect(sample)         # attempt 2: all six views answer
    assert pts
    lines = [json.loads(l) for l in (tmp_path / "raw" / "leg" / "city.jsonl").read_bytes()
             .decode("utf-8").split("\n") if l]
    assert all(l["pano_id"] == "p1" for l in lines)
    attempts = {}
    for l in lines:
        attempts.setdefault(l["attempt_id"], []).append(l)
    assert len(attempts) == 2
    first, second = [attempts[a] for a in dict.fromkeys(l["attempt_id"] for l in lines)]
    assert len(first) == 6 and all(l["pano_ok"] is False for l in first)
    failed = [l for l in first if l["error"]]
    assert len(failed) == 1 and failed[0]["view"]["yaw_deg"] == 120
    assert failed[0]["view_index"] == 2
    assert len(second) == 6 and all(l["pano_ok"] is True and l["error"] is None for l in second)
    assert [l["view_index"] for l in second] == list(range(6))
    ok = second[0]
    assert ok["boxes"] == [{"box_2d": [400, 200, 600, 400], "label": "marked crosswalk", "score": 80}]
    assert ok["finish_reason"] == "STOP" and ok["model_version"] == "gemini-4-neon-001"
    assert ok["thoughts_tokens"] == 100 and ok["prompt_tokens"] == 1300
    assert ok["text"].startswith("[")


def test_raw_out_is_lf_on_every_platform(tmp_path, monkeypatch, genai_sdk):
    _tagged_views(monkeypatch)
    models = _FlakyModels()
    models.failed_once = True        # nothing fails
    det = _raw_det(tmp_path, models)
    det.detect(_pano(tmp_path))
    data = (tmp_path / "raw" / "leg" / "city.jsonl").read_bytes()
    assert b"\r\n" not in data and data.endswith(b"\n")


def test_raw_out_and_retry_knobs_stay_out_of_the_signature(tmp_path):
    base = GeminiDetector(model_id="gemini-4-neon", confidence=True, prompt_body="crosswalk-v1",
                          target_noun=NOUN)
    other = GeminiDetector(model_id="gemini-4-neon", confidence=True, prompt_body="crosswalk-v1",
                           target_noun=NOUN, raw_out=str(tmp_path / "r.jsonl"),
                           retry_attempts=10, retry_max_delay=120.0,
                           labels={"experiment": "xwalk-274"})
    assert base.signature() == other.signature()
    notes = other.run_notes()
    assert notes["retry_attempts"] == 10 and notes["retry_max_delay"] == 120.0
    assert notes["labels"] == {"experiment": "xwalk-274"}
    assert "http_status_counts" in notes


# --- 3. retry budget + status counting ------------------------------------------

def test_retry_options_follow_the_knobs_and_count_statuses(genai_sdk):
    det = GeminiDetector(model_id="gemini-4-neon", use_vertex=True, project="p",
                         retry_attempts=10, retry_max_delay=120.0)
    det._ensure_ready()
    opts = det._http_options
    assert opts.retry_options.attempts == 10 and opts.retry_options.max_delay == 120.0
    # the as-run budget is unchanged when the knobs are unset
    d0 = GeminiDetector(model_id="gemini-4-neon", use_vertex=True, project="p")
    d0._ensure_ready()
    assert d0._http_options.retry_options.attempts == 5
    assert d0._http_options.retry_options.max_delay == 30.0
    hook = opts.client_args["event_hooks"]["response"][0]
    hook(type("Resp", (), {"status_code": 429})())
    hook(type("Resp", (), {"status_code": 429})())
    hook(type("Resp", (), {"status_code": 200})())
    assert det.run_notes()["http_status_counts"] == {"200": 1, "429": 2}


# --- 4. --stop-at ----------------------------------------------------------------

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


def test_stop_at_starts_no_new_pano_and_the_ledger_row_is_written(tmp_path, capsys):
    records = {p: {"pano": {"panorama_id": p, "width": 8, "height": 4}} for p in "abc"}
    cache = compare.DetectionCache(str(tmp_path / "cache"))
    det = _CountingDetector()
    timing = {}
    past = datetime.now(timezone.utc) - timedelta(seconds=1)
    run = compare.score_model(det, records, {}, str(tmp_path), 0.01, "fake", "city", cache,
                              timing=timing, detect_only=list("abc"), stop_at=past)
    assert det.calls == 0 and timing["stopped_at"]
    compare.report_usage(det, "fake", "city", len(run.scored), str(tmp_path / "u.jsonl"),
                         timing={**timing, "panos_called": 1})
    row = json.loads((tmp_path / "u.jsonl").read_text().splitlines()[-1])
    assert row["stopped_at"] == timing["stopped_at"]
    # a future deadline runs everything
    det2 = _CountingDetector()
    compare.score_model(det2, records, {}, str(tmp_path), 0.01, "fake", "city2", cache,
                        timing={}, detect_only=list("abc"),
                        stop_at=datetime.now(timezone.utc) + timedelta(hours=1))
    assert det2.calls == 3


def test_stop_at_must_carry_a_timezone():
    assert compare.parse_stop_at("2026-12-07T05:15:00-08:00").utcoffset() == timedelta(hours=-8)
    with pytest.raises(ValueError):
        compare.parse_stop_at("2026-12-07T05:15:00")


# --- 5. prices -------------------------------------------------------------------

def test_neon_and_argon_prices_are_the_verified_ones():
    from pricing import PRICING, estimate_cost
    assert PRICING["gemini-4-neon"]["input_per_m"] == 3.00
    assert PRICING["gemini-4-neon"]["output_per_m"] == 15.00
    assert PRICING["gemini-4-argon"]["input_per_m"] == 4.00
    assert PRICING["gemini-4-argon"]["output_per_m"] == 20.00
    assert PRICING["gemini-4-neon"]["as_of"] == "2026-12-06"
    assert estimate_cost("gemini-4-neon", 1_000_000, 1_000_000) == pytest.approx(18.0)


# --- 7. the launcher's guards ------------------------------------------------------

def _launcher(tmp_path, monkeypatch):
    import run_crosswalk_gemini_legs as L
    monkeypatch.setattr(L, "OUT", tmp_path)
    (tmp_path / "chunks").mkdir()
    (tmp_path / "chunks" / "crosswalk_juneau_274__04.txt").write_text(
        "".join(f"p{i}\n" for i in range(50)), encoding="utf-8")
    return L


def test_cost_guard_sums_only_this_experiments_rows(tmp_path, monkeypatch):
    L = _launcher(tmp_path, monkeypatch)
    log = tmp_path / "usage.jsonl"
    rows = [{"bundle": "crosswalk_juneau_274", "est_cost_usd": 200.0},
            {"bundle": "crosswalk_bend_274", "est_cost_usd": 30.0},
            {"bundle": "richmond", "est_cost_usd": 999.0},
            {"bundle": "crosswalk_bend_274", "est_cost_usd": None}]
    log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert L.experiment_cost(str(log)) == pytest.approx(230.0)
    args = type("A", (), {"stop_new_after": datetime.now(timezone.utc) + timedelta(hours=1),
                          "cap_usd": 225.0})()
    assert "cap" in L.guard(args, str(log))
    args.cap_usd = 250.0
    assert L.guard(args, str(log)) is None
    args.reserve_usd = 25.0                       # chunks in flight count against the cap
    assert "reserve" in L.guard(args, str(log))
    args.reserve_usd = 0.0
    args.stop_new_after = datetime.now(timezone.utc) - timedelta(seconds=1)
    assert "stop-new-after" in L.guard(args, str(log))


def test_control_cap_truncates_or_skips_a_chunk(tmp_path, monkeypatch):
    L = _launcher(tmp_path, monkeypatch)
    chunk = {"name": "crosswalk_juneau_274__04", "bundle": "crosswalk_juneau_274",
             "global_start": 200}
    assert L.capped_chunk("N2", chunk, None).name == "crosswalk_juneau_274__04.txt"
    p = L.capped_chunk("N2", chunk, 202)
    assert p.read_text(encoding="utf-8").split() == ["p0", "p1"]
    assert L.capped_chunk("N2", chunk, 200) is None
    assert L.capped_chunk("N2", chunk, 260).name == "crosswalk_juneau_274__04.txt"


def test_every_leg_runs_the_planned_knobs(tmp_path):
    import run_crosswalk_gemini_legs as L
    stop = datetime(2026, 12, 7, 5, 15, tzinfo=timezone(timedelta(hours=-8)))
    for leg, (model, body) in L.LEGS.items():
        cmd = L.compare_args(leg, tmp_path / "c.txt", "crosswalk_juneau_274", stop, tmp_path / "u")
        s = " ".join(cmd)
        for want in (f"gemini:{model}", f"--prompt-body {body}", "--gemini-confidence",
                     "--gemini-concurrency 6", "--unreviewed", "--gemini-retry-attempts 10",
                     "--gemini-retry-max-delay 120", ".model_cache_xwalk274", "--stop-at"):
            assert want in s, (leg, want)
        assert cmd[cmd.index("--gemini-target-noun") + 1] == "marked crosswalk"


# --- 8. the completeness check ----------------------------------------------------

def _line(pid, aid, view, ok, error=None):
    return {"pano_id": pid, "attempt_id": aid, "view_index": view, "pano_ok": ok, "error": error}


def test_completeness_needs_six_views_from_one_successful_attempt():
    import crosswalk_gemini_legs_check as C
    good = [_line("a", "a2", v, True) for v in range(6)]
    failed = [_line("a", "a1", v, False, "boom" if v == 2 else None) for v in range(6)]
    done, problems = C.completeness(failed + good)
    assert done == {"a"} and problems == []
    short = [_line("b", "b1", v, True) for v in range(5)]
    done, problems = C.completeness(short)
    assert "b" in done and problems and "views [0, 1, 2, 3, 4]" in problems[0]
    twice = good + [_line("a", "a3", v, True) for v in range(6)]
    assert any("2 successful attempts" in p for p in C.completeness(twice)[1])
    # a failed attempt alone is not "done", and a pano never completed is a problem
    done, problems = C.completeness(failed)
    assert done == set() and problems == ["a: attempted 1x, never completed"]
    # an error line inside a successful attempt, and mixed pano_ok flags, are problems
    errored = [_line("c", "c1", v, True, "boom" if v == 3 else None) for v in range(6)]
    assert any("errors 1" in p for p in C.completeness(errored)[1])
    mixed = [_line("d", "d1", v, v != 4) for v in range(6)]
    assert any("mixed pano_ok" in p for p in C.completeness(mixed)[1])


def test_check_fails_on_a_differing_summary_or_an_incomplete_pano(tmp_path, monkeypatch):
    import crosswalk_gemini_legs_check as C
    summary = {"legs": {"N1": {"bundles": {}}}}
    monkeypatch.setattr(C, "OUT", str(tmp_path))
    monkeypatch.setattr(C, "summarize", lambda: (summary, []))
    (tmp_path / "summary.json").write_bytes(C.dump(summary))
    assert C.main(["--check"]) == 0
    (tmp_path / "summary.json").write_bytes(C.dump({"legs": {}}))
    assert C.main(["--check"]) == 1
    (tmp_path / "summary.json").write_bytes(C.dump(summary).replace(b"\n", b"\r\n"))
    assert C.main(["--check"]) == 1
    (tmp_path / "summary.json").unlink()
    assert C.main(["--check"]) == 1
    (tmp_path / "summary.json").write_bytes(C.dump(summary))
    monkeypatch.setattr(C, "summarize", lambda: (summary, ["p: attempted 1x, never completed"]))
    assert C.main(["--check"]) == 1


def test_the_committed_summary_regenerates():
    """summary.json is derived from committed files only; --check must reproduce it."""
    import crosswalk_gemini_legs_check as C
    if not os.path.exists(os.path.join(C.OUT, "summary.json")):
        pytest.skip("summary.json lands when the legs finish")
    assert C.main(["--check"]) == 0
