"""Run the #276 curb-ramp prompt study on gemini-4-neon (docs/vlm_prompt_276_neon.md).

Two arms, both with ``--gemini-confidence`` and #288's prompts unchanged: ``zs`` (the as-run
prompt) and ``r1`` (``--prompt-body prompt276-argon-r1``). The arms run in LOCKSTEP: for each
chunk of panos, one ``compare.py`` per arm starts at the same time, and the next chunk waits
for both. A cut therefore leaves paired panos, and both arms meet the same service load.

Order (``benchmark/prompt_opt_276/neon_sets.json`` holds the panos and chunks):

    pilot  the first 10 of sao_paulo dev_select
    L1 L2  laurens_mapillary, runs 1 and 2
    B1 B2  bayonne, runs 1 and 2
    L3 B3  third runs

Each run has its own cache directory (``neon_runs/cache/<run>/``), so no call of a later run
is served from an earlier run's cache. The pilot gate (``pilot_decision``) decides how much of
the order runs: all of it at $0.10 an arm-pano or less, laurens_mapillary only up to $0.15,
nothing above that or on any other failure.

Before every chunk pair:

- no pair starts at or after ``--stop-new-after`` (03:00 PST);
- the study's logged spend (ledger rows labelled ``experiment=prompt276-neon``) plus the
  projected cost of the pair (2 arms x panos x measured $/arm-pano x 1.25) must stay at or
  under ``--cap-usd`` ($95);
- if our last pair, or a #308 N1 chunk that started after our pilot, saw more than 2% 429s,
  the run sleeps 20 minutes; a third sleep in a row stops it;
- each arm runs 3 views in flight while #308's runner is alive, 6 once it has exited.

Each ``compare.py`` gets ``--stop-at`` (03:30) and is killed at ``--kill-at`` (04:00).

Usage (from the worktree; the panos are read from the main checkout's bundles)::

    python scripts/model_comparison/run_neon_276.py --bundle-root D:/Git/RampNet/benchmark \\
        --n1-runs <#308 worktree>/analysis_out/crosswalk_gemini_legs_274/runs/N1.jsonl
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

OUT = REPO / "benchmark" / "prompt_opt_276" / "neon_runs"
SETS = REPO / "benchmark" / "prompt_opt_276" / "neon_sets.json"
MODEL = "gemini-4-neon"
EXPERIMENT = "prompt276-neon"
#: arm -> prompt body (None = the as-run prompt). Both arms add --gemini-confidence.
ARMS = {"zs": None, "r1": "prompt276-argon-r1"}
#: unit -> (split, run)
UNITS = {"pilot": ("sao_paulo", "pilot"),
         "L1": ("laurens_mapillary", "1"), "L2": ("laurens_mapillary", "2"),
         "B1": ("bayonne", "1"), "B2": ("bayonne", "2"),
         "L3": ("laurens_mapillary", "3"), "B3": ("bayonne", "3")}
FULL_ORDER = ["L1", "L2", "B1", "B2", "L3", "B3"]
RATE_FULL, RATE_MAX = 0.10, 0.15          # $ per arm-pano: the pilot gate's bands
PRIOR_RATE = 0.40                         # before any measurement: above #308's worst chunk
SAFETY = 1.25
THROTTLE_FRAC = 0.02
SLEEP_S = 20 * 60
MAX_SLEEPS = 2                            # the third trigger in a row stops the run
N1_PATTERN = "run_crosswalk_gemini_legs.py"
EXIT_STOPPED = 4


def now():
    return datetime.now(timezone.utc)


def cache_dir(run):
    return OUT / "cache" / run


def raw_path(run, arm, split):
    return OUT / "raw" / run / arm / f"{split}.jsonl"


def compare_args(arm, split, run, list_file, concurrency, stop_at, usage_log, bundle_root):
    """The compare.py command for one chunk of one arm. Every knob is fixed here, so the
    two arms differ only in the prompt body."""
    body = ARMS[arm]
    cmd = [sys.executable, str(HERE / "compare.py"), os.path.join(str(bundle_root), split),
           "--models", f"gemini:{MODEL}", "--gemini-confidence"]
    if body:
        cmd += ["--prompt-body", body]
    cmd += ["--gemini-concurrency", str(concurrency),
            "--gemini-retry-attempts", "10", "--gemini-retry-max-delay", "120",
            "--gemini-labels", f"experiment={EXPERIMENT},arm={arm},run={run}",
            "--gemini-raw-out", str(raw_path(run, arm, split)),
            "--pano-list", str(list_file), "--cache-dir", str(cache_dir(run)),
            "--usage-log", str(usage_log), "--stop-at", stop_at.isoformat()]
    return cmd


# --- ledger -------------------------------------------------------------------------

def read_ledger(path, start=0):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, "rb") as f:
        f.seek(start)
        for line in f.read().decode("utf-8", "replace").splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
    return rows


def is_ours(row):
    labels = (row.get("run_options") or {}).get("labels") or {}
    return labels.get("experiment") == EXPERIMENT


def study_rows(path):
    return [r for r in read_ledger(path) if is_ours(r)]


def study_spend(path):
    """Summed estimated cost of this study's ledger rows (by request label, so neither a
    #308 row on a curb-ramp bundle nor anything else is counted)."""
    return sum(r.get("est_cost_usd") or 0.0 for r in study_rows(path))


def measured_rate(path):
    rows = study_rows(path)
    called = sum(r.get("panos_called") or 0 for r in rows)
    return (study_spend(path) / called) if called else None


# --- guards ---------------------------------------------------------------------------

def cost_guard(spent, n_panos, rate, cap):
    """None when the next chunk pair may start, else why not."""
    projected = 2 * n_panos * rate * SAFETY
    if spent + projected > cap:
        return f"spent ${spent:.2f} + projected ${projected:.2f} > cap ${cap:.2f}"
    return None


def frac_429(counts, calls):
    n = int((counts or {}).get("429", 0))
    return n / calls if calls else 0.0


def n1_offenders(records, since):
    """Start times of the N1 chunks that STARTED after ``since`` and saw more than 2% 429s."""
    out = []
    for r in records:
        try:
            start = datetime.fromisoformat(r["start"])
        except (KeyError, ValueError):
            continue
        if start >= since and frac_429(r.get("http_status_counts"), r.get("calls") or 0) > THROTTLE_FRAC:
            out.append(r["start"])
    return out


def n1_throttled(records, since):
    return bool(n1_offenders(records, since))


def n1_alive(pattern=N1_PATTERN):
    """Is #308's chunk runner (any process whose command line contains ``pattern``) still
    running on this machine? An unknown answer reads as alive, the conservative choice.

    ``pattern`` must be a trusted literal (the default, or a test's hex tag): it is put
    unescaped into a PowerShell ``-like`` string and, on POSIX, into a ``pgrep`` regex. Only
    the search's own helper process is excluded, so a caller whose own command line contains
    the pattern is counted; the launcher's does not.

    FIXED BUG (review 1 of PR 310): until the commit that added this note, the Windows
    branch counted the PowerShell process doing the search, whose own command line contains
    the pattern, so it always returned True. The 2026-12-06 run used that version
    (b439225f), so every chunk ran at 3 views in flight per arm although #308's N1 runner
    stopped at 23:22 PST (docs/vlm_prompt_276_neon.md, Deviations). The search now excludes
    its own process ($PID); pgrep never matches itself. Since review 2 the POSIX branch also
    reads a missing or failing pgrep as alive (exit 1 is pgrep's "no match").
    """
    if os.name != "nt":
        try:
            out = subprocess.run(["pgrep", "-f", "--", pattern], capture_output=True,
                                 text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            return True
        if out.returncode not in (0, 1):
            return True
        return bool(out.stdout.strip())
    ps = ("(Get-CimInstance Win32_Process | Where-Object { $_.ProcessId -ne $PID -and "
          "$_.CommandLine -like '*%s*' } | Measure-Object).Count" % pattern)
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                             capture_output=True, text=True, timeout=60)
        return int((out.stdout or "0").strip() or 0) > 0
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return True


def pilot_decision(s):
    """(decision, why) from the pilot's measurements: "full", "laurens" or "stop"."""
    calls = s["calls"] or 1
    fails = []
    if s["forbidden"]:
        fails.append("403 (credentials)")
    if s["malformed"] or s["unparsed"]:
        fails.append(f"{s['malformed']} malformed boxes, {s['unparsed']} unparsed answers")
    if s["failed_panos"]:
        fails.append(f"{s['failed_panos']} failed panos")
    if s["max_tokens"] / calls > 0.01:
        fails.append(f"MAX_TOKENS {s['max_tokens']} of {calls} calls")
    if s["http_429"] / calls > 0.01:
        fails.append(f"429 {s['http_429']} of {calls} calls")
    if s["rate"] is None or s["rate"] > RATE_MAX:
        fails.append(f"${s['rate']} an arm-pano > ${RATE_MAX}")
    if fails:
        return "stop", "; ".join(fails)
    if s["rate"] <= RATE_FULL:
        return "full", f"${s['rate']:.4f} an arm-pano <= ${RATE_FULL}"
    return "laurens", f"${s['rate']:.4f} an arm-pano in (${RATE_FULL}, ${RATE_MAX}]"


def units_for(decision):
    return {"full": FULL_ORDER, "laurens": [u for u in FULL_ORDER if u.startswith("L")],
            "stop": []}[decision]


# --- running --------------------------------------------------------------------------

def done_panos(run, arm, split):
    ok = set()
    p = raw_path(run, arm, split)
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("pano_ok"):
                    ok.add(r["pano_id"])
    return ok


def raw_stats(run, arm, split, ids):
    """MAX_TOKENS and unparsed answers among the calls of the given panos' raw lines."""
    max_tokens = unparsed = 0
    p = raw_path(run, arm, split)
    if not p.exists():
        return 0, 0
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("pano_id") not in ids:
            continue
        if r.get("finish_reason") == "MAX_TOKENS":
            max_tokens += 1
        text = (r.get("text") or "").strip()
        if text:
            try:
                json.loads(text)
            except ValueError:
                unparsed += 1
    return max_tokens, unparsed


def write_list(name, ids):
    d = OUT / "chunks"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{name}.txt"
    with open(p, "w", encoding="utf-8", newline="") as f:
        f.write("".join(i + "\n" for i in ids))
    return p


def run_pair(unit, chunk_name, ids, args, usage_log, concurrency, attempt):
    """Both arms of one chunk, started together; returns one record per arm."""
    split, run = UNITS[unit]
    list_file = write_list(chunk_name, ids)
    log_dir = OUT / "logs" / run
    log_dir.mkdir(parents=True, exist_ok=True)
    before = os.path.getsize(usage_log) if os.path.exists(usage_log) else 0
    started = now()
    procs = {}
    for arm in ARMS:
        if not set(ids) - done_panos(run, arm, split):
            continue
        log = log_dir / f"{chunk_name}__{arm}__a{attempt}.log"
        cmd = compare_args(arm, split, run, list_file, concurrency, args.stop_at, usage_log,
                           args.bundle_root)
        f = open(log, "w", encoding="utf-8", newline="")
        f.write("# " + " ".join(cmd) + "\n")
        f.flush()
        procs[arm] = (subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(REPO)), f, log)
    codes = {}
    for arm, (p, f, _) in procs.items():
        budget = max(60.0, (args.kill_at - now()).total_seconds())
        try:
            codes[arm] = p.wait(timeout=budget)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            codes[arm] = 124
        f.close()
    rows = read_ledger(usage_log, before)
    recs = {}
    for arm, (_, _, log) in procs.items():
        text = log.read_text(encoding="utf-8", errors="replace")
        mine = [r for r in rows if is_ours(r)
                and (r.get("run_options") or {}).get("raw_out") == str(raw_path(run, arm, split))]
        row = mine[-1] if mine else {}
        ro = row.get("run_options") or {}
        missing = sorted(set(ids) - done_panos(run, arm, split))
        mt, unp = raw_stats(run, arm, split, set(ids))
        recs[arm] = {
            "unit": unit, "run": run, "arm": arm, "split": split, "chunk": chunk_name,
            "attempt": attempt, "concurrency": concurrency,
            "start": started.isoformat(timespec="seconds"),
            "end": now().isoformat(timespec="seconds"), "exit": codes[arm],
            "panos_called": row.get("panos_called"), "calls": row.get("calls"),
            "est_cost_usd": row.get("est_cost_usd"), "s_per_pano": row.get("s_per_pano"),
            "http_status_counts": ro.get("http_status_counts"),
            "stop_reasons": row.get("stop_reasons"), "stopped_at": row.get("stopped_at"),
            "malformed_boxes": ro.get("malformed_boxes"), "empty_calls": ro.get("empty_calls"),
            "max_tokens_calls": mt, "unparsed_calls": unp,
            "missing_after": len(missing), "ledger_row": bool(row),
            "forbidden": ("PERMISSION_DENIED" in text or " 403 " in text),
        }
    with open(OUT / "runs.jsonl", "a", encoding="utf-8", newline="") as f:
        for rec in recs.values():
            f.write(json.dumps(rec, sort_keys=True) + "\n")
            print(json.dumps(rec, sort_keys=True), flush=True)
    return recs


def run_chunk(unit, chunk_name, ids, args, usage_log, state):
    """One chunk pair until both arms cover it, or a rule says stop. Returns None to go on,
    or a reason to stop."""
    for attempt in (1, 2, 3):
        why = guards(args, usage_log, len(ids), state)
        if why:
            return why
        conc = 3 if n1_alive() else 6
        recs = run_pair(unit, chunk_name, ids, args, usage_log, conc, attempt)
        state["last"] = recs
        if not any(frac_429(r.get("http_status_counts"), r.get("calls") or 0) > THROTTLE_FRAC
                   for r in recs.values()):
            state["sleeps"] = 0
        if any(r["forbidden"] for r in recs.values()):
            return "403: ask Jon to re-run gcloud auth application-default login"
        if any(r["exit"] in (EXIT_STOPPED, 124) for r in recs.values()):
            return "clock: --stop-at or --kill-at reached inside the chunk"
        if all(r["missing_after"] == 0 for r in recs.values()):
            return None
        print(f"[{unit}] {chunk_name}: missing "
              f"{ {a: r['missing_after'] for a, r in recs.items()} }; attempt {attempt + 1}",
              flush=True)
    return f"{chunk_name} still incomplete after three attempts"


def guards(args, usage_log, n_panos, state):
    """None when the next chunk pair may start, else why not. Sleeps here under the 429
    rule; ``state["sleeps"]`` is reset only by a pair that ran under 2% 429s."""
    while True:
        if now() >= args.stop_new_after:
            return f"past --stop-new-after {args.stop_new_after.isoformat()}"
        rate = max(measured_rate(usage_log) or PRIOR_RATE, state.get("pilot_rate") or 0.0)
        why = cost_guard(study_spend(usage_log), n_panos, rate, args.cap_usd)
        if why:
            return why
        last = state.get("last") or {}
        ours = any(frac_429(r.get("http_status_counts"), r.get("calls") or 0) > THROTTLE_FRAC
                   for r in last.values())
        new_n1 = []
        if args.n1_runs and os.path.exists(args.n1_runs):
            seen = state.setdefault("n1_seen", set())
            new_n1 = [s for s in n1_offenders(read_ledger(args.n1_runs), state["since"])
                      if s not in seen]
        if not (ours or new_n1):
            return None
        if state.get("sleeps", 0) >= MAX_SLEEPS:
            return "429s above 2% after two 20-minute sleeps in a row"
        state["sleeps"] = state.get("sleeps", 0) + 1
        state.setdefault("n1_seen", set()).update(new_n1)
        state["last"] = {}
        print(f"429 rule (ours={ours}, new N1 chunks={new_n1}): sleeping 20 min "
              f"(sleep {state['sleeps']} in a row)", flush=True)
        time.sleep(SLEEP_S)


def pilot_stats(usage_log, ids):
    rows = [r for r in study_rows(usage_log)
            if ((r.get("run_options") or {}).get("labels") or {}).get("run") == "pilot"]
    calls = sum(r.get("calls") or 0 for r in rows)
    called = sum(r.get("panos_called") or 0 for r in rows)
    cost = sum(r.get("est_cost_usd") or 0.0 for r in rows)
    s = {"calls": calls, "panos_called": called, "cost_usd": round(cost, 4),
         "rate": round(cost / called, 4) if called else None,
         "http_429": sum(int(((r.get("run_options") or {}).get("http_status_counts") or {})
                             .get("429", 0)) for r in rows),
         "malformed": sum((r.get("run_options") or {}).get("malformed_boxes") or 0 for r in rows),
         "s_per_pano": [r.get("s_per_pano") for r in rows],
         "stop_reasons": [r.get("stop_reasons") for r in rows],
         "forbidden": False, "max_tokens": 0, "unparsed": 0, "failed_panos": 0}
    for arm in ARMS:
        mt, unp = raw_stats("pilot", arm, "sao_paulo", set(ids))
        s["max_tokens"] += mt
        s["unparsed"] += unp
        s["failed_panos"] += len(set(ids) - done_panos("pilot", arm, "sao_paulo"))
    return s


def chain(args):
    from compare import default_usage_log
    usage_log = args.usage_log or default_usage_log()
    sets = json.loads(SETS.read_text(encoding="utf-8"))
    state = {"since": now()}
    print(f"neon 276: ledger {usage_log}; no pair after {args.stop_new_after.isoformat()}; "
          f"cap ${args.cap_usd}", flush=True)
    gate_path = OUT / "pilot_gate.json"
    if gate_path.exists():
        gate = json.loads(gate_path.read_text(encoding="utf-8"))
    else:
        why = run_chunk("pilot", "pilot", sets["pilot"], args, usage_log, state)
        stats = pilot_stats(usage_log, sets["pilot"])
        stats["forbidden"] = any(r.get("forbidden") for r in (state.get("last") or {}).values())
        decision, reason = ("stop", f"pilot did not finish: {why}") if why else pilot_decision(stats)
        gate = {"decision": decision, "reason": reason, "stats": stats,
                "decided_at": now().isoformat(timespec="seconds")}
        with open(gate_path, "w", encoding="utf-8", newline="") as f:
            f.write(json.dumps(gate, indent=1, sort_keys=True) + "\n")
        print(f"PILOT GATE: {decision} ({reason})", flush=True)
    state["pilot_rate"] = (gate.get("stats") or {}).get("rate")
    for unit in units_for(gate["decision"]):
        split, run = UNITS[unit]
        for c in (c for c in sets["chunks"] if c["split"] == split):
            name = f"{c['name']}__run{run}"
            why = run_chunk(unit, name, c["panos"], args, usage_log, state)
            if why:
                print(f"STOP at {unit} {name}: {why}", flush=True)
                return 0
        print(f"[{unit}] complete", flush=True)
    print("order complete", flush=True)
    return 0


def main(argv=None):
    from compare import parse_stop_at
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bundle-root", default=str(REPO / "benchmark"),
                    help="Directory holding <split>/records.jsonl, verdicts.json and panos/.")
    ap.add_argument("--stop-new-after", type=parse_stop_at,
                    default=parse_stop_at("2026-12-07T03:00:00-08:00"))
    ap.add_argument("--stop-at", type=parse_stop_at,
                    default=parse_stop_at("2026-12-07T03:30:00-08:00"))
    ap.add_argument("--kill-at", type=parse_stop_at,
                    default=parse_stop_at("2026-12-07T04:00:00-08:00"))
    ap.add_argument("--cap-usd", type=float, default=95.0)
    ap.add_argument("--n1-runs", default=None, help="#308's runs/N1.jsonl, for the 429 rule.")
    ap.add_argument("--usage-log", default=None,
                    help="Default: compare.py's (the main checkout's analysis_out/usage_log.jsonl).")
    return chain(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
