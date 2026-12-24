"""Run the #274 Gemini crosswalk legs chunk by chunk, with a cost guard, a time guard and
resume-with-backoff (plan: RampNet#274 comment 7460616723; docs/crosswalk_gemini_legs_274.md).

Each chunk is one ``compare.py`` run over a committed 50-pano list
(``analysis_out/crosswalk_gemini_legs_274/chunks/``), so a cut leg keeps everything it
finished and a resumed chunk pays only for panos that are not cached yet. One process
runs one chain: ``--legs N1`` walks the chunks for N1; ``--legs F1,F2`` alternates the two
legs chunk by chunk.

Before every chunk:

- no new chunk at or after ``--stop-new-after`` (the plan's 04:00 PST on 2026-12-07);
- no new chunk once the experiment's summed estimated cost (every ledger row whose
  bundle is one of the two crosswalk bundles) plus ``--reserve-usd`` ($25, for the chunks
  still running in every chain) reaches ``--cap-usd`` ($225);
- ``control.json`` beside the chunks, re-read each time, may cap a leg's panos
  (``{"N2": {"max_panos": 202}}``), which is how the plan's N2 rule is applied without
  restarting the chain.

Inside a chunk, ``compare.py --stop-at`` starts no pano after its time and writes the
ledger row; ``--kill-at`` is only a backstop timeout on the child. A chunk that exits
3 (consecutive failures) is resumed after 10, 20, then 40 minutes, repeatedly, until the
stop time; a permission error (403) stops the chain. A chunk that exits 0 with panos
still missing from the raw output is re-run at once, up to twice.

Every chunk attempt appends one line to ``runs/<leg>.jsonl``: exit status, wall time,
the ledger row's cost, calls and HTTP status counts (429s included).

Usage::

    python scripts/model_comparison/run_crosswalk_gemini_legs.py --legs N1
    python scripts/model_comparison/run_crosswalk_gemini_legs.py --legs F1,F2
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

OUT = REPO / "analysis_out" / "crosswalk_gemini_legs_274"
CACHE_DIR = REPO / ".model_cache_xwalk274"
BUNDLES = ("crosswalk_juneau_274", "crosswalk_bend_274")
EXPERIMENT = "xwalk-274"
NOUN = "marked crosswalk"
LEGS = {
    "N1": ("gemini-4-neon", "crosswalk-v1"),
    "F1": ("gemini-3.8-flash", "crosswalk-v1"),
    "N2": ("gemini-4-neon", "crosswalk-expert"),
    "F2": ("gemini-3.8-flash", "crosswalk-expert"),
}
BACKOFF_MIN = (10, 20, 40)
IMMEDIATE_RERUNS = 2
EXIT_INCOMPLETE, EXIT_STOPPED = 3, 4


def now():
    return datetime.now(timezone.utc)


def raw_path(leg, bundle):
    return OUT / "raw" / leg / f"{bundle}.jsonl"


def compare_args(leg, chunk_file, bundle, stop_at, usage_log, debug_dump=None):
    """The compare.py command for one chunk of one leg. Every knob the plan fixes is
    here and nowhere else, so the four legs differ only in model and prompt body."""
    model, body = LEGS[leg]
    cmd = [sys.executable, str(HERE / "compare.py"), str(REPO / "benchmark" / bundle),
           "--models", f"gemini:{model}", "--unreviewed",
           "--prompt-body", body, "--gemini-confidence", "--gemini-target-noun", NOUN,
           "--gemini-concurrency", "6",
           "--gemini-retry-attempts", "10", "--gemini-retry-max-delay", "120",
           "--gemini-labels", f"experiment={EXPERIMENT},leg={leg.lower()}",
           "--gemini-raw-out", str(raw_path(leg, bundle)),
           "--pano-list", str(chunk_file), "--detect-unjudged",
           "--cache-dir", str(CACHE_DIR), "--usage-log", str(usage_log),
           "--stop-at", stop_at.isoformat()]
    if debug_dump:
        cmd += ["--gemini-debug-dump", str(debug_dump)]
    return cmd


def read_ledger(path, start=0):
    """Rows of the usage log from byte offset ``start`` (rows other writers append in
    between are read too and filtered by the caller)."""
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


def experiment_cost(path):
    """Summed estimated cost of every ledger row for the two crosswalk bundles."""
    return sum(r.get("est_cost_usd") or 0.0 for r in read_ledger(path)
               if r.get("bundle") in BUNDLES)


def done_panos(leg, bundle):
    """Pano ids with a successful attempt in the leg's raw output."""
    ok = set()
    p = raw_path(leg, bundle)
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("pano_ok"):
                    ok.add(r["pano_id"])
    return ok


def load_control():
    p = OUT / "control.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


def chunk_ids(name):
    return [l.strip() for l in (OUT / "chunks" / f"{name}.txt").read_text(encoding="utf-8").splitlines()
            if l.strip()]


def capped_chunk(leg, chunk, cap):
    """The chunk's list file, or a truncated copy when the leg is capped inside it, or
    None when the cap ends before the chunk. Caps count Juneau-then-Bend order."""
    if cap is None:
        return OUT / "chunks" / f"{chunk['name']}.txt"
    offset = chunk["global_start"]
    if offset >= cap:
        return None
    ids = chunk_ids(chunk["name"])
    keep = ids[:cap - offset]
    if len(keep) == len(ids):
        return OUT / "chunks" / f"{chunk['name']}.txt"
    d = OUT / "chunks_capped"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{leg}__{chunk['name']}__{len(keep)}.txt"
    with open(p, "w", encoding="utf-8", newline="") as f:
        f.write("".join(i + "\n" for i in keep))
    return p


def run_chunk(leg, chunk, list_file, args, usage_log, attempt):
    bundle = chunk["bundle"]
    log_dir = OUT / "logs" / leg
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"{chunk['name']}__a{attempt}.log"
    before = os.path.getsize(usage_log) if os.path.exists(usage_log) else 0
    ids = [l.strip() for l in Path(list_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    # Send only the panos without a successful attempt. compare.py skips the others from its
    # cache, but the cache is git-ignored: on a clean clone a partly done chunk would be
    # billed again, and written to the raw output twice.
    done = done_panos(leg, bundle)
    todo_file = list_file
    if done & set(ids):
        todo_file = log.with_suffix(".todo.txt")
        with open(todo_file, "w", encoding="utf-8", newline="") as f:
            f.write("".join(i + "\n" for i in ids if i not in done))
    cmd = compare_args(leg, todo_file, bundle, args.stop_at, usage_log)
    t0 = time.perf_counter()
    started = now()
    budget = (args.kill_at - started).total_seconds()
    with open(log, "w", encoding="utf-8", newline="") as f:
        f.write("# " + " ".join(cmd) + "\n")
        f.flush()
        try:
            code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(REPO),
                                  timeout=max(60.0, budget)).returncode
        except subprocess.TimeoutExpired:
            code = 124
    text = log.read_text(encoding="utf-8", errors="replace")
    rows = [r for r in read_ledger(usage_log, before)
            if (r.get("run_options") or {}).get("raw_out") == str(raw_path(leg, bundle))]
    row = rows[-1] if rows else {}
    missing = sorted(set(ids) - done_panos(leg, bundle))
    rec = {
        "leg": leg, "chunk": chunk["name"], "list": Path(list_file).relative_to(REPO).as_posix(),
        "attempt": attempt, "start": started.isoformat(timespec="seconds"),
        "end": now().isoformat(timespec="seconds"),
        "wall_s": round(time.perf_counter() - t0, 1), "exit": code,
        "panos_called": row.get("panos_called"), "calls": row.get("calls"),
        "est_cost_usd": row.get("est_cost_usd"), "s_per_pano": row.get("s_per_pano"),
        "http_status_counts": (row.get("run_options") or {}).get("http_status_counts"),
        "stop_reasons": row.get("stop_reasons"), "stopped_at": row.get("stopped_at"),
        "missing_after": len(missing),
        "permission_error": ("PERMISSION_DENIED" in text or " 403 " in text),
        "ledger_row": bool(row),
        # The guard's settings, so a record says what the chain ran under (added after
        # the 2026-12-06 run, whose records lack it; review 1 of #308, finding 4).
        "guard": guard_settings(args),
    }
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    with open(OUT / "runs" / f"{leg}.jsonl", "a", encoding="utf-8", newline="") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
    print(json.dumps(rec, sort_keys=True), flush=True)
    return rec


def guard_settings(args):
    return {"cap_usd": args.cap_usd, "reserve_usd": getattr(args, "reserve_usd", 0.0) or 0.0,
            "stop_new_after": args.stop_new_after.isoformat(),
            "stop_at": args.stop_at.isoformat(), "kill_at": args.kill_at.isoformat()}


def chain(args):
    from compare import default_usage_log
    usage_log = args.usage_log or default_usage_log()
    order = json.loads((OUT / "pano_order.json").read_text(encoding="utf-8"))
    chunks, offset = [], 0
    for c in order["chunks"]:
        chunks.append(dict(c, global_start=offset))
        offset += c["n"]
    legs = args.legs.split(",")
    for leg in legs:
        if leg not in LEGS:
            raise SystemExit(f"unknown leg {leg!r}; one of {', '.join(LEGS)}")
    print(f"chain {legs}: {len(chunks)} chunks, ledger {usage_log}, stop new chunks at "
          f"{args.stop_new_after.isoformat()}, cap ${args.cap_usd}", flush=True)
    print("guard " + json.dumps(guard_settings(args), sort_keys=True), flush=True)
    stopped = set()
    # Pass 2 is a sweep: a chunk left with isolated failures in pass 1 is re-run once.
    for sweep in (1, 2):
        rc = walk(chunks, legs, stopped, args, usage_log, sweep)
        if rc is not None:
            return rc
    return 0


def walk(chunks, legs, stopped, args, usage_log, sweep):
    for chunk in chunks:
        for leg in legs:
            if leg in stopped:
                continue
            why = guard(args, usage_log)
            if why:
                print(f"[{leg}] stop: {why}", flush=True)
                return 0
            cap = (load_control().get(leg) or {}).get("max_panos")
            list_file = capped_chunk(leg, chunk, cap)
            if list_file is None:
                print(f"[{leg}] capped at {cap} panos; done", flush=True)
                stopped.add(leg)
                continue
            ids = [l.strip() for l in list_file.read_text(encoding="utf-8").splitlines() if l.strip()]
            if not set(ids) - done_panos(leg, chunk["bundle"]):
                continue
            result = run_until_done(leg, chunk, list_file, args, usage_log,
                                    reruns_allowed=IMMEDIATE_RERUNS if sweep == 1 else 0)
            if result == "stop-chain":
                return 1
            if result == "stop-leg":
                stopped.add(leg)
        if len(stopped) == len(legs):
            return 0
    return None


def guard(args, usage_log):
    if now() >= args.stop_new_after:
        return f"past --stop-new-after {args.stop_new_after.isoformat()}"
    spent = experiment_cost(usage_log)
    # The ledger only holds FINISHED chunks; the reserve covers this chunk and the
    # other chains' chunks in flight, so the cap holds while they run (2026-12-06
    # amendment, after the Neon smoke came in at about 8x the planned cost per pano).
    reserve = getattr(args, "reserve_usd", 0.0) or 0.0
    if spent + reserve >= args.cap_usd:
        return (f"experiment estimated cost ${spent:.2f} + reserve ${reserve:.2f} "
                f">= cap ${args.cap_usd:.2f}")
    return None


def run_until_done(leg, chunk, list_file, args, usage_log, reruns_allowed=IMMEDIATE_RERUNS):
    """Run one chunk until its panos are all done, or until the plan's rules say stop.
    Exit 0 with panos missing (isolated per-pano failures) is re-run at once, then left
    for the sweep pass; exit 3 (consecutive failures: an outage or quota) is resumed
    after 10, 20, then every 40 minutes; any other failure gets three resumes."""
    logs = OUT / "logs" / leg
    attempt = 1 + (sum(1 for _ in logs.glob(f"{chunk['name']}__a*.log")) if logs.exists() else 0)
    backoffs, reruns, crashes = 0, 0, 0
    while True:
        rec = run_chunk(leg, chunk, list_file, args, usage_log, attempt)
        attempt += 1
        if rec["permission_error"]:
            print(f"[{leg}] permission error: stopping the chain for a credential check", flush=True)
            return "stop-chain"
        if rec["exit"] == EXIT_STOPPED or rec["exit"] == 124:
            return "stop-leg"
        if rec["missing_after"] == 0:
            return "ok"
        if rec["exit"] == 0:
            if reruns < reruns_allowed:
                why = guard(args, usage_log)       # a re-run spends too
                if why:
                    print(f"[{leg}] {chunk['name']}: no re-run: {why}", flush=True)
                    return "ok-partial"
                reruns += 1
                continue
            return "ok-partial"
        if rec["exit"] != EXIT_INCOMPLETE:
            crashes += 1
            if crashes > 3:
                return "stop-leg"
        wait = BACKOFF_MIN[min(backoffs, len(BACKOFF_MIN) - 1)] * 60
        backoffs += 1
        why = guard(args, usage_log)
        if why or (now().timestamp() + wait) >= args.stop_new_after.timestamp():
            print(f"[{leg}] {chunk['name']} incomplete ({rec['missing_after']} missing) and no "
                  f"time for a resume: {why or 'cutoff before the backoff ends'}", flush=True)
            return "stop-leg"
        print(f"[{leg}] {chunk['name']}: exit {rec['exit']}, {rec['missing_after']} missing; "
              f"resuming in {wait // 60} min", flush=True)
        time.sleep(wait)


def build_parser():
    from compare import parse_stop_at
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--legs", required=True, help="N1, N2, or a comma list to alternate (F1,F2).")
    ap.add_argument("--stop-new-after", type=parse_stop_at,
                    default=parse_stop_at("2026-12-07T04:00:00-08:00"))
    ap.add_argument("--stop-at", type=parse_stop_at,
                    default=parse_stop_at("2026-12-07T05:15:00-08:00"),
                    help="Passed to compare.py: no pano starts after this.")
    ap.add_argument("--kill-at", type=parse_stop_at,
                    default=parse_stop_at("2026-12-07T05:30:00-08:00"),
                    help="Backstop timeout on each compare.py child.")
    ap.add_argument("--cap-usd", type=float, default=225.0)
    ap.add_argument("--reserve-usd", type=float, default=25.0,
                    help="Stop when ledger cost + this reaches the cap: the projected cost "
                         "of the chunks in flight across all chains. 25 is what every chain "
                         "of the 2026-12-06 run was launched with (the default was 0 then).")
    ap.add_argument("--usage-log", default=None,
                    help="Default: compare.py's (analysis_out/usage_log.jsonl in the main checkout).")
    return ap


def main(argv=None):
    return chain(build_parser().parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
