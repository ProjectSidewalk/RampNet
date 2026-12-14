"""Compare curb-ramp detectors on a benchmark bundle.

Scores each selected model against the same model-agnostic ground truth (see
rampnet/detection_eval.py), so RampNet and the VLMs are compared on equal
footing. City bundles derive that GT from the human review of RampNet's
detections (verdicts.json; RampNet's verdict-based numbers are re-printed as a
cross-check); a manual-GT bundle (benchmark/manual_gold, issue #58) loads it
from independently-labeled YOLO points instead — bigger, and free of RampNet
anchoring.

    python scripts/model_comparison/compare.py benchmark/richmond --models rampnet
    python scripts/model_comparison/compare.py benchmark/richmond \
        --models rampnet,gemini:gemini-2.5-flash,gemini:gemini-3.6-flash
    python scripts/model_comparison/compare.py benchmark/manual_gold --models rampnet,gemini

Each --models token is a provider (rampnet/gemini/claude/qwen/owlv2/gdino/molmo/
vistas/yolo — the roster is detectors.PROVIDERS) or provider:model_id to pin a variant,
so several models from the same provider compare side by side. Detectors that emit calibrated scores (RampNet, OWLv2,
Grounding DINO, Vistas, YOLO) additionally get AP, a PR curve (--pr-out) and a
threshold sweep (--sweep); chat VLMs have no score to rank by, so they get one
operating point. See docs/model_comparison.md.

The supervised YOLO baseline (--models yolo:<best.pt>) is evaluated under the
pre-registered checkpoint-selection & eval protocol in
scripts/model_comparison/yolo_baseline/README.md (issue #71): checkpoint and
config chosen on val only, headline F1 at conf 0.25, test bundles touched once.

Exit status: 0 when every leg ran to the end, including a leg that isolated a few
per-pano failures (printed, excluded from the score, filled by a re-run from the
cache). EXIT_INCOMPLETE (3) when any leg was not runnable or aborted after
consecutive failures, so a launcher looping over splits can stop instead of
leaving one partial leg per remaining split. Either way every leg's usage row is
written first.
"""
import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
from collections import namedtuple
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))          # rampnet.* (editable install fallback)
sys.path.insert(0, str(Path(__file__).resolve().parent))  # local detectors.py

from rampnet import ledger, roster  # noqa: E402
from rampnet.detection_eval import (  # noqa: E402
    build_ground_truth, load_yolo_ground_truths, score_pano, aggregate,
    prediction_confidence, radius_sq_for, PANO_RADIUS_NORMALIZED,
)
from rampnet.validation import collect, format_report  # noqa: E402
from detectors import (  # noqa: E402
    GDINO_QUERY, OWLV2_QUERY, PROVIDERS, PanoSample, build_detector, parse_model_spec,
)
from pricing import estimate_cost, price_for  # noqa: E402

# Where the spend record goes by default. NOT inside --cache-dir: .model_cache/ is
# gitignored, and a cost ledger that lands there is lost to every other clone —
# the exact problem export_model_cache.py exists to undo for the detections.
# analysis_out/ is the established home for committed derived artifacts
# (op_cache/, fp_taxonomy.json, silent_witness.json), and .gitignore re-includes
# this file by name.
DEFAULT_USAGE_LOG_REL = os.path.join("analysis_out", "usage_log.jsonl")

# The first-party orgs whose API credits can pay for a leg (--api-account). A closed
# set because the label is the only thing that splits one org's spend from another's:
# a typo would silently open a new bucket that no cap or reconciliation reads.
# run_claude_legs_by_account.ps1 validates the same names; a test keeps them equal.
API_ACCOUNTS = ("claude5", "claude20", "claude-team")

# main()'s return code when any leg was not runnable or aborted early. Not 1 (an
# uncaught exception) or 2 (argparse), so a caller can tell "a leg is incomplete"
# from "compare.py itself failed".
EXIT_INCOMPLETE = 3
# main()'s return code when every leg that stopped short stopped at --stop-at (a clean,
# planned stop), so a launcher can tell a deadline from an outage.
EXIT_STOPPED = 4


def parse_stop_at(text):
    """An ISO 8601 time WITH a UTC offset for ``--stop-at``; a naive time is refused,
    because the launcher and the shell may not share a timezone.

    >>> parse_stop_at("2026-12-07T05:15:00-08:00").isoformat()
    '2026-12-07T05:15:00-08:00'
    """
    t = datetime.fromisoformat(text)
    if t.tzinfo is None or t.utcoffset() is None:
        raise ValueError(f"--stop-at needs a UTC offset (e.g. 2026-12-07T05:15:00-08:00): {text!r}")
    return t


def canonical_repo_root(start=None):
    """The MAIN checkout, even when this is running from a linked worktree.

    ``REPO_ROOT`` is this file's own checkout, so from a worktree the default
    ledger lands *inside that worktree* -- and scratch worktrees get deleted,
    taking the ledger with them. That is not hypothetical: the #139
    claude-opus-5 leg spent **$70.41 and left no row**, recovered only because
    Cloud Monitoring still had it inside its ~6-week window (#143).

    The #119 guard cannot see this failure. It proves a log path was *accepted*,
    not that the file it wrote still exists -- the operator followed the rule and
    lost the record anyway. See rampnet/ledger.py, which both ledgers share."""
    return ledger.canonical_repo_root(start or REPO_ROOT)


def default_usage_log():
    return str(canonical_repo_root() / DEFAULT_USAGE_LOG_REL)


# Generated from detectors.PROVIDERS so the roster cannot drift out of the help
# text again (`claude` shipped working but undocumented in three places).
MODELS_HELP = (
    "Comma-separated detectors. Each is a provider ("
    + "/".join(PROVIDERS) +
    ", using its default model) or provider:model_id to pin a variant, e.g. "
    "'rampnet,gemini:gemini-2.5-flash,owlv2'. yolo needs trained weights: "
    "'yolo:<path.pt>' or --yolo-model."
)

def load_pano_list(spec):
    """The pano ids named by ``--pano-list``: ``FILE`` (one id per line, ``#`` comments)
    or ``FILE.json`` holding a list, or ``FILE.json@KEY`` for one list inside a dict
    (the committed #276 dev split). Order is kept; duplicates are an error."""
    path, key = spec, None
    if "@" in spec:
        path, key = spec.rsplit("@", 1)
    if not os.path.exists(path):
        raise FileNotFoundError(f"--pano-list: no such file {path}")
    if path.lower().endswith(".json"):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if key is not None:
            if not isinstance(data, dict) or key not in data:
                raise KeyError(f"--pano-list: {path} has no key {key!r}"
                               + (f"; keys: {', '.join(sorted(data))}" if isinstance(data, dict) else ""))
            data = data[key]
        elif isinstance(data, dict):
            raise ValueError(f"--pano-list: {path} is a dict; say which list with @KEY "
                             f"(keys: {', '.join(sorted(data))})")
        if not isinstance(data, list) or not all(isinstance(p, str) for p in data):
            raise ValueError(f"--pano-list: {spec} must be a list of pano ids")
        ids = data
    else:
        if key is not None:
            raise ValueError("--pano-list: @KEY applies to a .json file only")
        with open(path, encoding="utf-8") as f:
            ids = [ln.split("#", 1)[0].strip() for ln in f]
        ids = [p for p in ids if p]
    if not ids:
        raise ValueError(f"--pano-list: {spec} names no panos")
    dup = sorted({p for p in ids if ids.count(p) > 1})
    if dup:
        raise ValueError(f"--pano-list: duplicate ids in {spec}: {', '.join(dup[:5])}")
    return ids


def pano_list_note(spec, ids):
    """What the ledger row keeps of a ``--pano-list``: the spec (relative to the repo
    when it is inside it, so a committed list reads the same on every machine), the
    count, and a digest of the ids in order -- enough to tell two subset rows apart
    and to check a row against the committed file, without 65 ids per row."""
    path, _, key = spec.partition("@")
    try:
        rel = os.path.relpath(path, REPO_ROOT).replace(os.sep, "/")
        if not rel.startswith(".."):
            spec = rel + ("@" + key if key else "")
    except ValueError:      # a different drive on Windows
        pass
    return {"spec": spec, "n": len(ids),
            "sha1": hashlib.sha1("\n".join(ids).encode("utf-8")).hexdigest()}


def apply_pano_list(ids, gts, records, detect_only, detect_unjudged):
    """Restrict a run to ``ids``. Every id must be in the bundle; a scored one keeps
    its ground truth, and an unjudged one is kept only under --detect-unjudged.
    Returns ``(gts, detect_only)`` in list order."""
    unknown = [p for p in ids if p not in gts and p not in records]
    if unknown:
        raise SystemExit(f"--pano-list: {len(unknown)} id(s) are not in this bundle "
                         f"(first: {unknown[0]}). A typo here would otherwise shrink the "
                         f"run silently.")
    new_gts = {p: gts[p] for p in ids if p in gts}
    unjudged = [p for p in ids if p not in gts]
    if unjudged and not detect_unjudged:
        raise SystemExit(f"--pano-list: {len(unjudged)} id(s) have no ground truth here "
                         f"(first: {unjudged[0]}); pass --detect-unjudged to run them "
                         f"unscored, or take them off the list.")
    # An id that is in the bundle but neither scored nor in the unjudged set would
    # otherwise vanish from the run without a word, the shrink the first check exists
    # to refuse (#286 review). No CLI path reaches it today: every verdict becomes a
    # ground truth, and --limit (the one thing that slices either set) is exclusive
    # with --pano-list. It guards a future filter, or a caller that slices first.
    neither = [p for p in unjudged if p not in detect_only]
    if neither:
        raise SystemExit(f"--pano-list: {len(neither)} id(s) are in this bundle but are "
                         f"neither scored nor in the unjudged set this run built "
                         f"(first: {neither[0]}); something sliced the bundle before the "
                         f"list was applied. Take them off the list, or drop the slice.")
    return new_gts, list(unjudged)


def load_dotenv(root):
    """Load KEY=VALUE lines from a repo-root .env into os.environ (without
    overriding already-set vars), so a Gemini key can live in a git-ignored file
    instead of the shell/transcript. Minimal parser — no python-dotenv dependency."""
    path = os.path.join(root, ".env")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


def load_dotenv_for_run(start=None):
    """Load `.env` from this checkout and from the main checkout it belongs to.

    Same reason the ledger resolves that way (#143): a leg is often run from a
    scratch worktree, which carries no `.env` because the file is git-ignored, so
    a Gemini or Claude leg launched there finds no key and `vertex_usage.py` finds
    no project. `load_dotenv` uses `setdefault`, so the worktree's own file is read
    first and still wins wherever the two disagree."""
    root = Path(start or REPO_ROOT)
    load_dotenv(str(root))
    canonical = canonical_repo_root(root)
    if canonical != root:
        load_dotenv(str(canonical))


def cache_key(label, signature, city, pano_id):
    """Stable hash over everything that determines a detector's output for one
    pano, so re-runs reuse cached detections and don't re-pay the API."""
    blob = json.dumps({"label": label, "sig": signature, "city": city, "pid": pano_id},
                      sort_keys=True, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()


class DetectionCache:
    """On-disk cache of per-pano detection points (a paid VLM call is expensive;
    scoring/radius changes are free, so we cache the detector output, not the
    score). Sharded by key prefix. A no-op when disabled."""

    def __init__(self, root, enabled=True):
        self.root = root
        self.enabled = enabled

    def _path(self, key):
        return os.path.join(self.root, key[:2], f"{key}.json")

    def get(self, key):
        if not self.enabled:
            return None
        path = self._path(key)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                return json.load(f)["points"]
        return None

    def put(self, key, points):
        if not self.enabled:
            return
        path = self._path(key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"points": [list(p) for p in points]}, f)


# The bundle loaders live in rampnet.bundles (#150) so the package can score a
# bundle without importing this harness. Re-exported here so `C.load_bundle` and every
# existing caller keep working unchanged.
from rampnet.bundles import (  # noqa: E402,F401
    BUNDLE_SPEC, REVIEW_FILES, _fail_validation, ground_truths_from_verdicts, load_bundle,
    load_manual_ground_truths, refuse_unreviewed_if_reviewed, validate_bundle,
    validate_manual_bundle, verdicts_from_spec,
)


# scored: [(pred_points, GroundTruth)] for every pano that was successfully
# scored, kept so the threshold sweep and PR curves can re-score from memory
# instead of re-running the detector.
ModelRun = namedtuple("ModelRun", ["report", "failures", "scored"])


class UnrecordedSpend(Exception):
    """A paid leg was about to make its first real call with no usage log."""


def score_model(detector, records, gts, panos_dir, radius_sq, label, city, cache,
                max_consecutive_failures=10, spend_needs_recording=False,
                timing=None, detect_only=(), stop_at=None):
    """Run one detector over every scored pano and aggregate the score.

    ``gts`` maps pano id -> GroundTruth (verdict-derived for city bundles,
    label-derived for a manual bundle — see ``ground_truths_from_verdicts`` /
    ``load_manual_ground_truths``); it decides which panos are scored.

    Returns a ``ModelRun``. ``detector.prepare()`` runs before the pano loop
    (outside the per-pano guard) so credential / dependency / not-wired errors
    propagate to the caller and skip the whole model — but it is skipped entirely
    when every pano is already cached, so a ``.model_cache`` copied back from a GPU
    cluster scores on a machine that can't load the model at all. Each pano's
    detections are cached, so re-runs don't re-pay the API. A transient per-pano
    failure is recorded and skipped rather than crashing the run;
    ``max_consecutive_failures`` aborts the model early during an outage instead of
    burning budget.

    ``timing``, when given, is filled in as the run proceeds: model-load seconds,
    inference seconds, and how many panos actually reached the model. It is a
    caller-owned dict rather than a return value on purpose -- a leg that dies
    partway has still spent the time, and the caller reads it from a ``finally``
    where there is no ModelRun to read (#143).

    ``detect_only`` lists panos with no ground truth (#48's neighbourhood bundles):
    after the scored panos, each is run through the detector and cached, and never
    scored. It is skipped for a detector with no signature, which has no cache to
    fill (the RampNet baseline replays its records).

    ``stop_at`` (an aware datetime, ``--stop-at``): no uncached pano is started at or
    after it. The loop ends cleanly, ``timing["stopped_at"]`` records when, and the
    caller still writes the leg's ledger row (#274)."""

    def past_deadline():
        if stop_at is not None and datetime.now(timezone.utc) >= stop_at:
            timing["stopped_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            print(f"[{label}] --stop-at {stop_at.isoformat()} reached; no new pano started")
            return True
        return False

    if timing is None:
        timing = {}
    # panos_called counts ATTEMPTS, not successes: a call that raised still spent
    # its wall-clock and, on a paid provider, still billed. It is the honest
    # denominator for both seconds-per-pano and dollars-per-pano.
    timing.setdefault("load_s", 0.0)
    timing.setdefault("detect_s", 0.0)
    timing.setdefault("panos_called", 0)
    sig = detector.signature() if hasattr(detector, "signature") else None
    detect_only = [pid for pid in detect_only if pid not in gts] if sig is not None else []
    keys = {pid: (cache_key(label, sig, city, pid) if sig is not None else None)
            for pid in list(gts) + detect_only}
    cached = {pid: (cache.get(k) if k else None) for pid, k in keys.items()}
    if not cached or any(p is None for p in cached.values()):
        # This leg WILL call the API. If it is a paid one and nothing is recording
        # the spend, stop here: token counts are the one artifact that cannot be
        # back-filled -- a later re-run reads the cache, makes zero calls, and can
        # never reproduce them, which is how the four Claude legs (#122) cost
        # $28.82 with no committed record. Checked here rather than at parse time
        # so a fully cached re-score, which cannot spend anything, still runs.
        if spend_needs_recording and getattr(detector, "name", None) in roster.PAID_PROVIDERS:
            raise UnrecordedSpend(
                f"{label} would call a paid API for "
                f"{sum(1 for p in cached.values() if p is None)} uncached pano(s) with "
                f"--usage-log none. Token counts cannot be back-filled, so this spend "
                f"would go unrecorded. Drop --usage-log none, or pass "
                f"--allow-unrecorded-spend deliberately.")
        t_load = perf_counter()
        detector.prepare()
        timing["load_s"] = round(perf_counter() - t_load, 3)
    else:
        print(f"[{label}] all {len(cached)} panos already cached; model load skipped")
    pano_scores, failures, consecutive, scored = [], [], 0, []
    for pid, gt in gts.items():
        rec = records[pid]
        key, preds = keys[pid], cached[pid]
        if preds is None:
            if past_deadline():
                break
            sample = PanoSample(
                pano_id=pid,
                image_path=os.path.join(panos_dir, f"{pid}.jpg"),
                width=rec["pano"].get("width"),
                height=rec["pano"].get("height"),
                meta=rec["pano"],
            )
            t_pano = perf_counter()
            try:
                preds = detector.detect(sample)
            except Exception as e:  # transient API/network failure: isolate this pano
                failures.append((pid, f"{type(e).__name__}: {str(e)[:120]}"))
                consecutive += 1
                if consecutive >= max_consecutive_failures:
                    failures.append(("<abort>", f"{consecutive} consecutive failures; stopped early"))
                    break
                continue
            finally:
                # In a finally so the `continue` and `break` paths above are
                # counted too: a failed call is spent time and spent money.
                timing["detect_s"] += perf_counter() - t_pano
                timing["panos_called"] += 1
            consecutive = 0
            if key:
                cache.put(key, preds)
        scored.append((preds, gt))
        pano_scores.append(score_pano(preds, gt, radius_sq=radius_sq))
    aborted = bool(failures) and failures[-1][0] == "<abort>"
    for pid in ([] if aborted or timing.get("stopped_at") else detect_only):
        if cached[pid] is not None:
            continue
        if past_deadline():
            break
        rec = records[pid]
        sample = PanoSample(pano_id=pid, image_path=os.path.join(panos_dir, f"{pid}.jpg"),
                            width=rec["pano"].get("width"),
                            height=rec["pano"].get("height"), meta=rec["pano"])
        t_pano = perf_counter()
        try:
            preds = detector.detect(sample)
        except Exception as e:  # same isolation as the scored loop above
            failures.append((pid, f"{type(e).__name__}: {str(e)[:120]}"))
            consecutive += 1
            if consecutive >= max_consecutive_failures:
                failures.append(("<abort>", f"{consecutive} consecutive failures; stopped early"))
                break
            continue
        finally:
            timing["detect_s"] += perf_counter() - t_pano
            timing["panos_called"] += 1
        consecutive = 0
        cache.put(keys[pid], preds)
    timing["detect_s"] = round(timing["detect_s"], 3)
    return ModelRun(aggregate(pano_scores), failures, scored)


def hardware_note():
    """What this run had to compute with -- best effort, and cheap.

    Reports GPUs only when torch is ALREADY imported. A hosted-API leg must not
    pay a multi-second torch import for bookkeeping, and "torch was never
    loaded" is itself the honest answer: this harness ran no local model.

    The GPU list is what the MACHINE had, not proof this leg used it --
    ``device_map="auto"`` and the CPU fallbacks in detectors.py both exist. Read
    it as the run's environment, and the .slurm job record (compute_log.jsonl)
    as what was actually allocated."""
    note = {"host": socket.gethostname()}
    torch = sys.modules.get("torch")
    if torch is None:
        return note
    try:
        if torch.cuda.is_available():
            note["gpus"] = [torch.cuda.get_device_name(i)
                            for i in range(torch.cuda.device_count())]
    except Exception:
        pass  # a torch that cannot answer must not take down the cost record
    return note


def report_usage(detector, label, city, panos_scored, usage_log_path, timing=None,
                 api_account=None, pano_list=None):
    """Print and (append-)log what one leg cost: time always, tokens and dollars
    when the provider bills for them.

    Standing rule (#143): every experiment on a non-free model or non-free
    compute records BOTH time and money, at the time it runs, so a paper can
    report cost alongside accuracy. Neither half is back-fillable -- a re-run
    reads the detection cache, makes no calls, and returns in seconds, so it can
    reproduce neither the token counts nor the runtime.

    Free local models bill no tokens but cost real GPU-hours, so they get a row
    too. Before #143 they returned early here and the whole GPU half of the
    roster -- OWLv2, Grounding DINO, Qwen, Molmo, YOLO, RampNet itself -- left no
    record at all; their runtimes survive only as prose in docs/model_comparison.md.

    A leg that spent nothing still writes nothing: a fully cached re-score (model
    load skipped, zero calls) and a leg that never became runnable both have no
    cost to record, and a zero row per re-run would bury the rows that carry a
    measurement.

    Called from a ``finally``, so it must survive being handed a half-finished
    run: a leg that dies or is interrupted after paying for 400 calls is exactly
    the one whose spend must not vanish. It never raises for that reason --
    bookkeeping that can kill the run it is bookkeeping is worse than no
    bookkeeping."""
    timing = dict(timing or {})
    usage = getattr(detector, "usage", None) or {}
    calls = usage.get("calls", 0)
    panos_called = timing.get("panos_called", 0)
    if not calls and not panos_called:
        return
    if not calls and getattr(detector, "replays_committed_detections", False):
        # Reading detections back out of the bundle is not an experiment that cost
        # anything. Logging it would put a zero row in a committed, append-only
        # file every time anyone re-scores the rampnet arm, which is most runs.
        return
    model_id = getattr(detector, "model_id", None)
    cost = pricing = None
    if calls:
        cost = estimate_cost(model_id, usage["input_tokens"], usage["output_tokens"],
                             cache_read_tokens=usage.get("cache_read_input_tokens", 0),
                             cache_write_tokens=usage.get("cache_write_input_tokens", 0))
        pricing = price_for(model_id)
        cost_txt = (f"  ~=${cost:.2f} (pricing as of {pricing['as_of']})" if cost is not None
                    else "  (no verified price in pricing.py — record one)")
        # .get() on thinking: most providers don't report it, and a KeyError here
        # would take down a run that has already been paid for.
        print(f"[{label}] API usage this run: {usage['calls']} calls, "
              f"{usage['input_tokens']:,} in / {usage['output_tokens']:,} out tokens "
              f"({usage.get('thoughts_tokens', 0):,} thinking){cost_txt}")
    # Time, for every leg. The per-pano figure divides by panos actually put
    # through the model, never by the bundle: on a resumed run most panos come
    # from the cache and cost nothing, so len(gts) would understate it severalfold.
    detect_s, load_s = timing.get("detect_s") or 0.0, timing.get("load_s") or 0.0
    s_per_pano = (detect_s / panos_called) if panos_called else None
    elapsed = timing.get("elapsed_s")
    if elapsed is not None:
        per_txt = f", {s_per_pano:.2f} s/pano" if s_per_pano is not None else ""
        print(f"[{label}] time this run: {elapsed:,.1f}s wall  "
              f"({load_s:,.1f}s model load, {detect_s:,.1f}s inference over "
              f"{panos_called:,} pano(s){per_txt})")
    # Which BUILD answered, as distinct from the alias we asked for (#121).
    versions = getattr(detector, "model_versions", None)
    if versions:
        served = ", ".join(f"{v} ({n:,} calls)" for v, n in sorted(versions.items()))
        print(f"[{label}] served by: {served}")
    # How the calls ENDED, when the provider reports it. A leg with refusals or
    # truncations is a different measurement from one without, and this is the
    # one place a reader checking the numbers will see it.
    stop_reasons = dict(getattr(detector, "stop_reasons", None) or {})
    # Anthropic's and Gemini's names for "finished normally"; everything else is a
    # refusal, truncation or block and is worth a line.
    abnormal = {k: v for k, v in stop_reasons.items()
                if k not in ("end_turn", "tool_use", "stop_sequence", "STOP")}
    if abnormal:
        print(f"[{label}] ABNORMAL stop reasons: "
              + ", ".join(f"{k}={v:,}" for k, v in sorted(abnormal.items())))
    malformed = getattr(detector, "malformed_boxes", 0)
    if malformed:
        print(f"[{label}] {malformed:,} malformed box(es) dropped (counted in the ledger "
              f"row's run_options.malformed_boxes)")
    rec = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "bundle": city,
        "label": label,
        "provider": getattr(detector, "name", None),
        "model_id": model_id,
        # Whether this leg cost API money. Free legs cost GPU time instead and
        # carry no token keys at all, so this is the unambiguous filter rather
        # than testing for a key's absence.
        "paid": bool(calls),
        # The build(s) that actually served this run, against the alias above.
        # Cannot be reconstructed later -- .model_cache stores points only -- so
        # a run that didn't record it never can (#121).
        "model_versions": dict(versions) if versions else None,
        # Panos this run actually scored, NOT the size of the bundle: on a
        # resumed run most panos come from the cache and cost nothing, so
        # len(gts) would understate cost-per-pano several-fold.
        "panos_scored": panos_scored,
        # ...and panos this run actually put through the model. The two differ by
        # the cache hits, which is exactly the difference between "what this leg
        # measured" and "what this leg reported on".
        "panos_called": panos_called,
        "elapsed_s": elapsed,
        "load_s": round(load_s, 3),
        "detect_s": round(detect_s, 3),
        "s_per_pano": round(s_per_pano, 4) if s_per_pano is not None else None,
        # The machine, so a runtime can be read against the hardware that produced
        # it. A GPU figure is meaningless without it.
        "hardware": hardware_note(),
        # The rig is part of the price: the same model on the same bundle costs
        # ~6x more tiled than whole-pano, and without this two such runs log
        # identically. Same reasoning as the detections export (9e87290).
        "signature": detector.signature() if hasattr(detector, "signature") else None,
        # Which account served this run (#156). Deliberately NOT in `signature`
        # above -- that is the cache key, and the path does not change the answer
        # -- so this is the only place it is written down, and the only thing
        # that can distinguish a Vertex leg from a first-party one afterwards
        # (`model_versions` cannot; both report the bare model id). It also says
        # which reconciliation is available: vertex_usage.py can recover
        # server-side spend for `vertex` and has no equivalent for `anthropic`.
        # None for providers that have no such notion.
        "serving_path": getattr(detector, "serving_path", None),
        # WHICH first-party org paid, as a label (`--api-account`, e.g. claude5),
        # never the key. Three subscription orgs each get their own monthly API
        # credits, and `serving_path` alone cannot tell them apart, so without
        # this a per-org Console bill cannot be reconciled against the ledger.
        # None when not given, and on every row written before it existed.
        "api_account": api_account,
        # How each call terminated. Empty for providers that report nothing.
        "stop_reasons": stop_reasons or None,
        # How the leg RAN, beyond what the signature says: per-view concurrency, the
        # pins by name, empty-answer count (#276). None for detectors without it.
        "run_options": detector.run_notes() if hasattr(detector, "run_notes") else None,
        # The --pano-list a subset run scored, so a dev_train/dev_select row is
        # distinguishable from a whole-split row with the same signature.
        "pano_list": pano_list,
        **usage,
        # Only on a leg cut by --stop-at, so every other row keeps its shape (#274).
        **({"stopped_at": timing["stopped_at"]} if timing.get("stopped_at") else {}),
        "est_cost_usd": round(cost, 4) if cost is not None else None,
        "pricing": pricing,
    }
    if not usage_log_path:
        # The measurement is the one artifact that cannot be back-filled: a
        # re-run reads the detection cache, makes zero calls, and so can never
        # reproduce it. For a paid leg that means the spend is gone for good,
        # which is exactly what happened to #123's four Claude legs ($28.82, no
        # record); for a free one it means the runtime is.
        what = "spent money and its usage was" if calls else "spent GPU time and its runtime was"
        print(f"[{label}] WARNING: this leg {what} NOT recorded — --usage-log is "
              f"disabled. It cannot be back-filled from a later run (a cached "
              f"re-run makes no calls), so this measurement is unrecoverable. The "
              f"standing rule is that every non-free experiment records what it "
              f"cost, in time and money, at the time it runs.\n"
              f"[{label}] usage record: {json.dumps(rec)}")
        return
    try:
        # The one writer for a ledger line (LF on every platform, parent dir
        # created), shared with the compute ledger.
        ledger.append_rows(usage_log_path, [rec])
    except OSError as e:
        # Print the record so the numbers survive in the run log even when the
        # file can't be written; never let this abort the comparison.
        print(f"[{label}] WARNING: could not write {usage_log_path}: "
              f"{type(e).__name__}: {e}\n[{label}] usage record: {json.dumps(rec)}")
        return
    # Absolute, and with the running total: a leg that logged somewhere
    # unexpected has to be visible now, not six weeks later when the provider's
    # usage telemetry has aged out and the number is gone at any price (#143).
    print(f"[{label}] usage logged to {os.path.abspath(usage_log_path)}")
    totals = ledger.ledger_totals(usage_log_path)
    if totals:
        rows, usd, hours, recovered = totals
        # Recovered spend is called out rather than folded in: it is real money with
        # no timing and no split attribution, so it must not read as an as-run number.
        tail = (f" (of which ${recovered:,.2f} recovered, not measured)"
                if recovered else "")
        print(f"[{label}] ledger now: {rows:,} rows, ${usd:,.2f}, {hours:,.1f} h{tail}")
# rescore / operating_report / sweep_rows live in rampnet.eval (#150), the benchmark
# scoring protocol as code. Re-exported so `C.rescore` etc. keep working unchanged.
from rampnet.eval import (  # noqa: E402,F401
    SWEEP_THRESHOLDS, has_confidences, operating_report, rescore, sweep_rows,
)


def _pct(x):
    return f"{x:.3f}"


def _ci(lo_hi):
    return f"({lo_hi[0]:.3f}-{lo_hi[1]:.3f})"


def _ap(r):
    # Blank for chat VLMs: no calibrated per-box score, so no curve to integrate.
    return f"{r.ap:.3f}" if r.ap is not None else "  -  "


def print_table(rows):
    # Wide enough for the longest HF id in play (google/owlv2-large-patch14-ensemble).
    header = (f"{'model':<36} {'P':>6} {'95% CI':>15} {'R':>6} {'95% CI':>15} "
              f"{'F1':>6} {'AP':>6}   {'tp/fp/fn/ign':>16}")
    print(header)
    print("-" * len(header))
    for name, r in rows:
        counts = f"{r.tp}/{r.fp}/{r.fn}/{r.ignored}"
        print(f"{name:<36} {_pct(r.precision):>6} {_ci(r.precision_ci):>15} "
              f"{_pct(r.recall):>6} {_ci(r.recall_ci):>15} {_pct(r.f1):>6} {_ap(r):>6}   "
              f"{counts:>16}")


def print_sweep(label, rows):
    """Threshold sweep for one model: what tuning the score cutoff buys.

    This is the point of a real detector over a chat VLM — the recall-first
    direction needs a knob, and a model pinned at one operating point has none.
    The best-F1 row is flagged; it is chosen *on the benchmark itself*, so it is an
    optimistic, tune-on-test number and must be quoted as such."""
    if not rows:
        # has_confidences was True, so the model did detect — every score just
        # sits below the sweepable range. Say so instead of printing nothing.
        print(f"\n[{label}] threshold sweep: no detections at or above the lowest "
              "sweepable threshold; nothing to sweep")
        return
    best = max(range(len(rows)), key=lambda i: rows[i][1].f1)
    print(f"\n[{label}] threshold sweep (re-scored from cached detections)")
    print(f"  {'thr':>5} {'P':>6} {'R':>6} {'F1':>6}   {'tp/fp/fn':>14}")
    for i, (t, r) in enumerate(rows):
        mark = " <- best F1" if i == best else ""
        print(f"  {t:>5.2f} {_pct(r.precision):>6} {_pct(r.recall):>6} {_pct(r.f1):>6}   "
              f"{f'{r.tp}/{r.fp}/{r.fn}':>14}{mark}")


def write_pr_curves(out_dir, curves):
    """Write each model's PR curve to JSON, and a combined PNG if matplotlib is
    around (it is not a harness dependency). ``curves``: [(label, ScoreReport)]."""
    os.makedirs(out_dir, exist_ok=True)
    for label, r in curves:
        recalls, precisions = r.pr_curve
        safe = label.replace("/", "_")
        with open(os.path.join(out_dir, f"pr_{safe}.json"), "w", encoding="utf-8") as f:
            json.dump({"model": label, "ap": r.ap, "n_gt": r.n_gt_recall,
                       "recalls": recalls, "precisions": precisions}, f, indent=2)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(f"PR curves written to {out_dir} (JSON only; matplotlib not installed)")
        return
    plt.figure(figsize=(7, 6))
    for label, r in curves:
        recalls, precisions = r.pr_curve
        plt.plot(recalls, precisions, marker=".", markersize=3,
                 label=f"{label} (AP {r.ap:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Curb-ramp detection PR curves")
    plt.xlim(0, 1)
    plt.ylim(0, 1.05)
    plt.grid(alpha=0.3)
    plt.legend(loc="lower left", fontsize=8)
    path = os.path.join(out_dir, "pr_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"PR curves written to {out_dir} (JSON + {os.path.basename(path)})")


def build_parser():
    """The CLI, as one object a test can inspect.

    Extracted from main() so that the coupling between PROVIDER_DEFAULTS and the
    flags that feed build_detector is checkable rather than asserted in prose:
    a drift there does not crash, it changes the detection cache key and silently
    misses every already-paid detection. test_roster.py reads the defaults off
    this parser.
    """
    ap = argparse.ArgumentParser(description="Compare curb-ramp detectors on a benchmark bundle.")
    ap.add_argument("bundle", help="Bundle dir (e.g. benchmark/richmond) with records.jsonl + verdicts.json.")
    ap.add_argument("--models", default="rampnet",
                    help=MODELS_HELP)
    # Every provider default below comes from rampnet.roster.PROVIDER_DEFAULTS. They
    # feed build_detector and so the detection signature and cache key, and used to
    # be copied into four separate parsers; a copy that drifts does not crash, it
    # changes the cache key and silently misses every already-paid detection.
    _D = roster.PROVIDER_DEFAULTS
    ap.add_argument("--gemini-model", default=_D["gemini_model"])
    # The #276 knobs. Every default is None = as-run; a set knob enters the cache key
    # (GeminiDetector.signature), so a leg that sets one is a different leg.
    ap.add_argument("--gemini-temperature", type=float, default=_D["gemini_temperature"],
                    help="Sampling temperature. The published legs ran 0.0 (greedy); "
                         "Google's Gemini 3 guidance is the provider default 1.0. A "
                         "value other than 0.0 is a cache-key change.")
    ap.add_argument("--definition", "--gemini-definition", dest="definition",
                    default=_D["definition"], metavar="NAME",
                    help="Replace the curb-ramp definition inside the prompt of EVERY "
                         "prompted detector in --models (Gemini, Claude, Qwen, Molmo; each "
                         "keeps its own frame) with the committed "
                         "benchmark/prompt_opt_276/definitions/NAME.txt (#276). A short "
                         "name, never a path. Changes the prompt and so the key. "
                         "--gemini-definition is the older spelling of the same flag.")
    ap.add_argument("--prompt-body", default=_D["prompt_body"], metavar="NAME",
                    help="Replace the WHOLE detection instruction (task verb, definition, "
                         "tail) of Gemini, Claude and Qwen with the committed "
                         "benchmark/prompt_opt_276/prompts/NAME.txt (#276 whole-prompt "
                         "arm). The provider's output-format and confidence suffixes are "
                         "still appended. Exclusive with --definition; refused for Molmo. "
                         "Short name, never a path. Changes the prompt and so the key.")
    ap.add_argument("--gemini-confidence", action="store_const", const=True,
                    default=_D["gemini_confidence"],
                    help="Elicit an integer 0-100 score per box (scored schema + an "
                         "instruction suffix), so the leg gets a PR curve and --sweep "
                         "applies. Self-reported, not calibrated. Cache-key change.")
    ap.add_argument("--gemini-exemplars", default=_D["gemini_exemplars"], metavar="NAME",
                    help="Show the committed in-context example set "
                         "benchmark/prompt_opt_276/exemplars/NAME.json before the query "
                         "image (#276 control arm). Short name, never a path.")
    ap.add_argument("--gemini-thinking-level", default=_D["gemini_thinking_level"],
                    choices=["minimal", "low", "medium", "high"],
                    help="Gemini 3 thinking level. Unset = the model's default. Cache-key "
                         "change when set.")
    # Run-time only: neither changes a detection, so neither is in the cache key.
    # Both are written to the usage log (run_options).
    ap.add_argument("--gemini-concurrency", type=int, default=1, metavar="N",
                    help="How many of a pano's views are requested at once (<= the view "
                         "count, 6). Results are collected in view order, so the "
                         "detections are identical to a sequential run; only the wall "
                         "clock changes. Vertex Gemini is shared-quota, so expect 429s "
                         "above ~12 in flight across processes (the retry covers them).")
    ap.add_argument("--gemini-target-noun", default=_D["gemini_target_noun"], metavar="TEXT",
                    help="The class the --gemini-confidence sentence names (default: "
                         "curb ramp, the as-run text). Changes the prompt and so the key "
                         "(#274 crosswalk legs: 'marked crosswalk').")
    ap.add_argument("--gemini-raw-out", metavar="FILE",
                    help="Append one JSONL line per Gemini call (pano id, attempt id, view "
                         "index and geometry, build, finish reason, tokens, raw text, parsed "
                         "boxes, pano_ok). Written before the pano is cached. Run-only.")
    ap.add_argument("--gemini-retry-attempts", type=int, metavar="N",
                    help="SDK retry attempts per call on 408/429/5xx (default 5). Run-only.")
    ap.add_argument("--gemini-retry-max-delay", type=float, metavar="S",
                    help="Cap on one retry's backoff in seconds (default 30). Run-only.")
    ap.add_argument("--gemini-labels", metavar="K=V,...",
                    help="Vertex request labels, e.g. experiment=xwalk-274,leg=n1, so billing "
                         "can attribute spend. Run-only.")
    ap.add_argument("--stop-at", type=parse_stop_at, metavar="ISO",
                    help="Start no new uncached pano at or after this time (ISO 8601 with a "
                         "UTC offset). The leg ends cleanly and writes its ledger row; exit "
                         f"status {EXIT_STOPPED} when that is the only reason it stopped short.")
    ap.add_argument("--gemini-debug-dump", metavar="DIR",
                    help="Write every Gemini call's raw text, finish reason, build and "
                         "token counts (plus the view as JPEG) under DIR/<model_id>/. "
                         "Diagnostic only.")
    ap.add_argument("--claude-model", default=_D["claude_model"],
                    help="Claude model id, served via Vertex + ADC (same credentials "
                         "as the Gemini legs). Each model must be enabled separately "
                         "in Vertex Model Garden.")
    ap.add_argument("--claude-effort", default=_D["claude_effort"],
                    choices=["low", "medium", "high", "xhigh", "max"],
                    help="How much Claude thinks. Thinking bills as OUTPUT and is the "
                         "dominant cost term, so this is the main cost lever; it is "
                         "part of the detection cache key. Default 'low' — reading a "
                         "view and emitting a box list is not intelligence-sensitive.")
    ap.add_argument("--claude-tool-choice", default=_D["claude_tool_choice"],
                    choices=["auto", "forced"],
                    help="'forced' guarantees the answer arrives as a tool call, but "
                         "SUPPRESSES THINKING, which makes --claude-effort inert. "
                         "'auto' (default) lets effort actually do something. Also "
                         "part of the cache key.")
    ap.add_argument("--claude-serving-path", default=_D["claude_serving_path"],
                    choices=["vertex", "anthropic"],
                    help="Which account serves the calls. 'vertex' (default) is "
                         "ADC + GOOGLE_CLOUD_PROJECT, what all four published "
                         "Claude legs ran on. 'anthropic' is the first-party API "
                         "via ANTHROPIC_API_KEY, needed for models Vertex gates "
                         "(the Fable family). NOT part of the cache key -- the "
                         "same request should return the same detections whoever "
                         "bills for it -- but it IS recorded in --usage-log, and "
                         "a number produced on one path carries that as a caveat "
                         "when compared with numbers from the other.")
    ap.add_argument("--api-account", default=None, choices=API_ACCOUNTS,
                    help="A label for the account that pays, e.g. claude5 / claude20 / "
                         "claude-team, recorded as `api_account` in --usage-log. The "
                         "label only -- never the key. Lets each first-party org's "
                         "Console bill be reconciled against the ledger.")
    ap.add_argument("--claude-max-tokens", type=int, default=_D["claude_max_tokens"],
                    help="Ceiling on one call's answer. Thinking bills against it, so "
                         "a call that thinks too long is CUT OFF mid-thought and the "
                         "run aborts rather than scoring it as 'no ramps'. Default "
                         "4096 is what the published legs ran and is ample at "
                         "effort=low there; the Fable family cannot disable thinking, "
                         "so it may need raising. A non-default value is a cache-key "
                         "change.")
    ap.add_argument("--claude-image-format", default=_D["claude_image_format"], choices=["jpeg", "png"],
                    help="How each view is encoded before it is sent. Default 'jpeg' "
                         "(q90) is what the published annapolis legs ran; 'png' is "
                         "lossless and matches what the Gemini leg receives, so it "
                         "removes an input asymmetry between the two paid legs. "
                         "Costs no extra tokens, but it IS a cache-key change: "
                         "switching means re-paying for the detections.")
    ap.add_argument("--claude-temperature", type=float, default=_D["claude_temperature"],
                    help="Sampling temperature. Default: send none and take the "
                         "provider default, which is what the published legs did. "
                         "Pass 0.0 to match GeminiDetector's greedy decoding. Also "
                         "a cache-key change.")
    ap.add_argument("--qwen-model", default=_D["qwen_model"])
    ap.add_argument("--qwen-coord-space", choices=["auto", "norm1000", "pixels"],
                    default=_D["qwen_coord_space"],
                    help="Box convention the Qwen checkpoint emits: 'norm1000' (Qwen3-VL, "
                         "0-1000) or 'pixels' (Qwen2/2.5-VL, absolute). 'auto' infers it "
                         "from the model id.")
    ap.add_argument("--owlv2-model", default=_D["owlv2_model"])
    ap.add_argument("--gdino-model", default=_D["gdino_model"])
    ap.add_argument("--molmo-model", default=_D["molmo_model"])
    ap.add_argument("--owlv2-query", help=f"OWLv2 text query (default {OWLV2_QUERY!r}).")
    ap.add_argument("--gdino-query", help=f"Grounding DINO category text (default {GDINO_QUERY!r}); "
                                          "lowercase, period-terminated.")
    ap.add_argument("--gdino-text-threshold", type=float,
                    help="Grounding DINO token-alignment threshold (default 0.2).")
    ap.add_argument("--score-threshold", type=float,
                    help="Score floor for the open-vocabulary detectors (owlv2/gdino), default "
                         "0.05. This is a CACHE floor, not the operating point: it is part of "
                         "the detector signature, so lowering it re-runs the model, while every "
                         "higher operating point is a free re-score (--op-threshold, --sweep).")
    ap.add_argument("--molmo-coord-scale", choices=["auto", "100", "1000"],
                    default=_D["molmo_coord_scale"],
                    help="Divisor for Molmo point coordinates: Molmo 1 emits percentages "
                         "(100), Molmo 2 emits 0-1000. 'auto' infers it from the tag syntax.")
    ap.add_argument("--yolo-model",
                    help="Trained YOLO weights (.pt) for the 'yolo' provider — the supervised "
                         "baseline (issue #51). Required for --models yolo; e.g. "
                         "runs/detect/train/weights/best.pt. Also settable as 'yolo:<path>'.")
    ap.add_argument("--yolo-conf", type=float, default=_D["yolo_conf"],
                    help="Score floor for YOLO boxes (default 0.05). Like --score-threshold for "
                         "the open-vocab detectors, this is a CACHE floor in the signature, not "
                         "the operating point; higher points are free re-scores (--op-threshold, "
                         "--sweep).")
    ap.add_argument("--yolo-iou", type=float, default=_D["yolo_iou"],
                    help="YOLO NMS IoU threshold (default 0.5).")
    ap.add_argument("--yolo-imgsz", type=int, default=_D["yolo_imgsz"],
                    help="YOLO inference image size (default 1024, matching the perspective view "
                         "size). For --tiling none, set this to the pano-geometry training size.")
    ap.add_argument("--vistas-class-set", default=_D["vistas_class_set"],
                    help="Which Vistas classes are read out as curb ramps, when the "
                         "--models spec does not say ('vistas' rather than "
                         "'vistas:curb-cut'). Part of the detection signature: the "
                         "arm IS its class set.")
    ap.add_argument("--vistas-input-size", type=int, nargs=2, metavar=("H", "W"),
                    default=None,
                    help="Override what the model actually sees. The checkpoint's own "
                         "processor resizes every view to 384x384 — about 1/7 the "
                         "pixel area of the 1024x1024 views every other tiled leg "
                         "gets — so the published richmond numbers carry an "
                         "uncontrolled resolution handicap. Default: leave the "
                         "processor alone, which is what was published. Setting this "
                         "IS a cache-key change.")
    ap.add_argument("--vistas-revision", default=None,
                    help="Pin the checkpoint revision. Default: unpinned, which is "
                         "what the published run used — recorded in the signature "
                         "only when set, so pinning does not orphan those detections.")
    ap.add_argument("--vistas-model", default=_D["vistas_model"],
                    help="Vistas-supervised segmentation checkpoint (#126). The arm "
                         "itself is chosen by the --models spec — 'vistas:curb-cut' "
                         "or 'vistas:curb-cut+curb' — because it varies by which "
                         "Vistas classes are read out, not by checkpoint.")
    ap.add_argument("--vistas-min-area-px", type=int, default=_D["vistas_min_area_px"],
                    help="Drop mask components smaller than this (default 16 px). "
                         "Like --score-threshold, a CACHE floor in the signature, not "
                         "the operating point; higher points are free re-scores.")
    ap.add_argument("--vistas-dtype", choices=["float16", "float32"],
                    default=_D["vistas_dtype"],
                    help="Inference precision. In the signature, because fp16 and "
                         "fp32 do not produce identical masks — a desktop run and a "
                         "cluster run must not silently share a cache entry.")
    ap.add_argument("--tiling", choices=["perspective", "none"], default="perspective",
                    help="VLM input: 'perspective' reprojects the pano into rectilinear "
                         "views (fair); 'none' uses one whole-pano call (lower bound). "
                         "No effect on rampnet.")
    ap.add_argument("--radius", type=float, default=PANO_RADIUS_NORMALIZED,
                    help=f"Normalized match radius (default {PANO_RADIUS_NORMALIZED}).")
    ap.add_argument("--op-threshold", type=float, default=0.0,
                    help="Drop predictions scoring below this before the main table, so the "
                         "reported operating point is comparable across models. Free (re-scores "
                         "the cache); models without confidences are unaffected.")
    ap.add_argument("--sweep", action="store_true",
                    help="Also print a threshold sweep for every model whose detections carry "
                         "confidences (RampNet, owlv2, gdino, vistas, yolo) — the tunable operating range.")
    ap.add_argument("--pr-out", help="Directory to write PR curves to (JSON per model, plus a "
                                     "combined PNG when matplotlib is installed).")
    subset = ap.add_mutually_exclusive_group()
    subset.add_argument("--limit", type=int,
                        help="Score at most N panos (smoke test / cost control for VLM runs).")
    subset.add_argument("--pano-list", metavar="FILE[@KEY]",
                        help="Score only these panos of the bundle, in this order: a text "
                             "file with one pano id per line (# comments), or a JSON file "
                             "holding a list, or a dict of lists addressed as FILE@KEY "
                             "(benchmark/prompt_opt_276/sao_paulo_split.json@dev_select). "
                             "An id not in the bundle is an error, never a silent shrink. "
                             "The ledger row records the list (pano_list). Exclusive "
                             "with --limit.")
    ap.add_argument("--detect-unjudged", action="store_true",
                    help="Also run each model over the bundle's panos that have no verdicts "
                         "and cache their detections, unscored (#48 neighbourhood bundles, "
                         "whose bundle.json borrows another split's verdicts). With --limit, "
                         "at most N of them too.")
    ap.add_argument("--unreviewed", action="store_true",
                    help="The bundle has no verdicts yet (a city staged ahead of its "
                         "review, #159): run each model over every pano and cache the "
                         "detections, score nothing. Refused for a reviewed bundle.")
    ap.add_argument("--cache-dir", default=str(REPO_ROOT / ".model_cache"),
                    help="Where to cache per-pano detections (keyed by model + rig + pano). "
                         "Re-runs reuse hits and don't re-pay the API.")
    ap.add_argument("--no-cache", action="store_true", help="Disable the detection cache.")
    ap.add_argument("--usage-log", default=default_usage_log(),
                    help="Append one JSONL record per model run — wall-clock always, "
                         "token counts and estimated cost when the provider bills for "
                         f"them (see pricing.py). Default: {DEFAULT_USAGE_LOG_REL} in the "
                         "MAIN checkout, not this worktree (tracked in git — the cost "
                         "record is a durable research fact, not scratch). Pass 'none' "
                         "to disable, which a paid model refuses to run under unless "
                         "--allow-unrecorded-spend is given too.")
    ap.add_argument("--allow-unrecorded-spend", action="store_true",
                    help="Permit a paid model to run with --usage-log none. Needed only "
                         "to spend money without recording what it cost, which is not "
                         "recoverable afterwards; say why in the PR if you use it.")
    return ap


def main():
    # Windows consoles are cp1252; avoid UnicodeEncodeError on stray bytes.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    ap = build_parser()
    args = ap.parse_args()
    if args.definition is not None and args.prompt_body is not None:
        ap.error("--definition and --prompt-body are exclusive: a prompt body carries "
                 "its own definition")

    load_dotenv_for_run()
    specs = [parse_model_spec(t) for t in args.models.split(",") if t.strip()]
    records, verdicts, panos_dir = load_bundle(args.bundle, unreviewed=args.unreviewed)
    # Fail fast on a broken bundle before any (paid) detector call, then reduce
    # both GT sources to the same {pid: GroundTruth} shape.
    judged_all = set(verdicts) if verdicts is not None else set()
    if args.unreviewed:
        refuse_unreviewed_if_reviewed(args.bundle)
    if verdicts is not None:
        if args.limit:
            verdicts = dict(list(verdicts.items())[:args.limit])
        validate_bundle(records, verdicts)
        gts = ground_truths_from_verdicts(records, verdicts)
        gt_desc = ("none (unreviewed bundle)" if args.unreviewed
                   else "reviewer-confirmed ramps + missed marks")
    else:
        gts = load_manual_ground_truths(args.bundle)
        # Validate the whole bundle (all labels <-> all records) before slicing to
        # --limit: a manual bundle is only valid if every label has a record and
        # vice versa, so a smoke run should still catch a partial/misbuilt bundle.
        # (The city branch above validates post-slice because its verdicts and
        # records are built together and can't drift independently.)
        validate_manual_bundle(records, gts,
                               need_detections=any(p == "rampnet" for p, _ in specs))
        if args.limit:
            gts = dict(list(gts.items())[:args.limit])
        gt_desc = "independent manual labels (YOLO box centers)"
    radius_sq = radius_sq_for(args.radius)
    city = os.path.basename(os.path.normpath(args.bundle))
    cache = DetectionCache(args.cache_dir, enabled=not args.no_cache)
    usage_log = None if args.usage_log == "none" else args.usage_log
    if usage_log:
        # The #139 failure mode: the ledger written inside a scratch worktree that
        # is deleted afterwards, so the run leaves no record and no guard notices
        # ($70.41, recovered only from Cloud Monitoring — #143). The default now
        # resolves to the main checkout; an explicit --usage-log can still land in
        # a worktree, so say so while someone is watching.
        canonical = canonical_repo_root()
        if canonical != REPO_ROOT and Path(usage_log).resolve().is_relative_to(REPO_ROOT):
            print(f"WARNING: --usage-log points inside this worktree "
                  f"({REPO_ROOT}), not the main checkout ({canonical}). A worktree "
                  f"is deleted when its session ends and takes the ledger with it; "
                  f"commit the log or point it at the main checkout.\n")
    # Whether a paid leg may run without recording what it spends. The check itself
    # happens in score_model, at the first pano that is NOT already cached -- still
    # before any money moves, but without refusing a re-score that provably cannot
    # spend anything (a fully cached leg skips the model load and makes no calls).
    spend_needs_recording = usage_log is None and not args.allow_unrecorded_spend

    detect_only = []
    if args.unreviewed:
        # Nothing to score: every pano is detect-only, cached for the day verdicts land.
        args.detect_unjudged = True
    if args.detect_unjudged:
        # judged panos cut by --limit are skipped, not run as if unjudged
        detect_only = [pid for pid in records if pid not in gts and pid not in judged_all]
        if args.limit:
            detect_only = detect_only[:args.limit]
    pano_list = None
    if args.pano_list:
        pano_list = load_pano_list(args.pano_list)
        gts, detect_only = apply_pano_list(pano_list, gts, records, detect_only,
                                           args.detect_unjudged)
        print(f"--pano-list {args.pano_list}: {len(pano_list)} pano(s)")
    print(f"Bundle: {args.bundle}  ({len(gts)} scored panos"
          + (f", {len(detect_only)} unjudged detect-only" if args.detect_unjudged else "")
          + f")  match radius {args.radius}  ground truth: {gt_desc}")
    print(f"Detection cache: {'off' if args.no_cache else args.cache_dir}\n")

    rows, runs = [], []
    seen = {}
    # Legs that did not run to the end, as (label, why). Decides the exit status.
    incomplete = []
    for provider, model_id in specs:
        label, detector = build_detector(provider, model_id, records, args)
        # Disambiguate if the same label appears twice (e.g. same model, two configs).
        if label in seen:
            seen[label] += 1
            label = f"{label}#{seen[label]}"
        else:
            seen[label] = 1
        run, timing = None, {}
        t_leg = perf_counter()
        try:
            run = score_model(
                detector, records, gts, panos_dir, radius_sq, label, city, cache,
                spend_needs_recording=spend_needs_recording, timing=timing,
                detect_only=detect_only, stop_at=args.stop_at)
        except UnrecordedSpend:
            # Not a "this model is not runnable here" condition: it is a deliberate
            # refusal, and swallowing it would let the next paid leg in the list
            # spend unrecorded too.
            raise
        except Exception as e:
            # Missing client lib, missing credentials, a checkpoint whose remote
            # code won't load on this transformers version: skip the whole model
            # with a clear note rather than crashing a multi-model cluster run that
            # has already paid for the models before it. Per-pano faults are
            # isolated inside score_model; data-integrity problems are caught by
            # validate_bundle before any of this. The type is printed so a genuine
            # bug here is still diagnosable rather than silently "not runnable".
            print(f"[{label}] not runnable: {type(e).__name__}: {e}\n")
            incomplete.append((label, f"not runnable ({type(e).__name__})"))
        finally:
            # In a finally, not after the try: the run that dies or is Ctrl-C'd
            # partway through has ALREADY paid for the calls it made, and that is
            # precisely the spend worth recording. KeyboardInterrupt isn't an
            # Exception, so on the success path alone it would unwind past this.
            # panos_scored is None when score_model didn't return — the token
            # counts are still exact, only the denominator is unknown.
            # The wall clock is stopped here rather than inside score_model so it
            # still covers a leg that raised partway -- the case this finally
            # exists for. It brackets the model load and the pano loop both.
            timing["elapsed_s"] = round(perf_counter() - t_leg, 3)
            report_usage(detector, label, city,
                         len(run.scored) if run is not None else None, usage_log,
                         timing=timing, api_account=args.api_account,
                         pano_list=(pano_list_note(args.pano_list, pano_list)
                                    if pano_list else None))
        if run is None:
            continue
        if run.failures and run.failures[-1][0] == "<abort>":
            incomplete.append((label, run.failures[-1][1]))
        elif timing.get("stopped_at"):
            incomplete.append((label, f"stopped at --stop-at ({timing['stopped_at']})"))
        report = operating_report(run.report, run.scored, radius_sq, args.op_threshold)
        rows.append((label, report))
        # The detector's cache floor travels with the run so the sweep can drop
        # thresholds the cache has no detections for (phantom rows otherwise).
        runs.append((label, run, getattr(detector, "score_threshold", None)))
        if run.failures:
            print(f"[{label}] {len(run.failures)} pano failure(s) isolated "
                  "(excluded from the score):")
            for pid, msg in run.failures[:5]:
                print(f"    {pid}: {msg}")
            if len(run.failures) > 5:
                print(f"    ... and {len(run.failures) - 5} more")
            print()

    if args.unreviewed:
        # An unreviewed bundle has no GT, so any P/R table would be all zeros and
        # read as a result. Report what was cached and stop.
        print(f"Unreviewed bundle: {len(detect_only)} panos per model detected and "
              f"cached under {args.cache_dir}; nothing scored.")
        for label, run, _ in runs:
            print(f"  {label}: {len(run.failures)} pano failure(s)")
        return exit_status(incomplete)
    if rows:
        if args.op_threshold > 0:
            print(f"Operating point: predictions with confidence < {args.op_threshold} dropped "
                  "(models without confidences are unaffected).")
        print_table(rows)
        # AP is over the recall-confirmed panos only (one consistent GT denominator);
        # the P/R columns count every pano. See rampnet/detection_eval.aggregate.
        if any(r.ap is not None for _, r in rows):
            print("AP: all-point interpolated, over the recall-confirmed panos, from the "
                  "full confidence range (--op-threshold does not truncate it); "
                  "'-' = no calibrated per-box score.")

    if args.sweep:
        for label, run, floor in runs:
            if has_confidences(run.scored):
                print_sweep(label, sweep_rows(run.scored, radius_sq, floor=floor))
        print()

    if args.pr_out:
        curves = [(label, r) for label, r in rows if r.pr_curve]
        if curves:
            write_pr_curves(args.pr_out, curves)
        else:
            print("No model produced a PR curve (needs per-detection confidences).")

    if verdicts is not None:
        # Cross-check: RampNet's own verdict-based P/R (the published definition).
        confs_by_pid = {pid: [d["confidence"] for d in records[pid]["detections"]]
                        for pid in verdicts}
        pools = collect(verdicts, confs_by_pid)
        print()
        print(format_report("RampNet verdict-based cross-check", pools))
        # collect() records verdict/results mismatches as notes and leaves surfacing to
        # the caller; print them so a silently-skipped pano is visible, not swallowed.
        for w in pools.warnings:
            print(f"  ! {w}")
    else:
        # No verdicts to cross-check against; the manual bundle's equivalent is
        # reproducing the published gold-set numbers (printed by the exporter, and
        # documented in docs/model_comparison.md).
        print("\nManual-GT bundle: no verdict-based cross-check (validate the rampnet row "
              "against the published gold-set numbers instead; see docs/model_comparison.md).")
    return exit_status(incomplete)


def exit_status(incomplete):
    """0, or EXIT_INCOMPLETE with a closing note naming each leg that stopped short.

    Isolated per-pano failures alone stay 0 on purpose: the leg ran to its end and
    printed them, and a launcher that stopped on one transient 529 would leave every
    later split unrun. A leg that never became runnable, or that aborted after
    ``max_consecutive_failures`` in a row (an outage, or credits running out), is a
    different thing -- the next split would almost certainly hit it too. The usage
    rows were already written by main()'s per-leg ``finally``."""
    if not incomplete:
        return 0
    code = (EXIT_STOPPED if all(why.startswith("stopped at --stop-at") for _, why in incomplete)
            else EXIT_INCOMPLETE)
    print(f"\nINCOMPLETE: {len(incomplete)} leg(s) did not run to the end; "
          f"exiting {code}.")
    for label, why in incomplete:
        print(f"    {label}: {why}")
    return code


if __name__ == "__main__":
    sys.exit(main())
