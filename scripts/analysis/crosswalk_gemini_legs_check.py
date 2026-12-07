"""Completeness check and summary for the #274 Gemini crosswalk legs.

Reads only committed files: the raw per-view output
(``analysis_out/crosswalk_gemini_legs_274/raw/<leg>/<bundle>.jsonl``), the launcher's run
records (``runs/<leg>.jsonl``), the pano order, and this experiment's rows in
``analysis_out/usage_log.jsonl``. No cache, no cloud access.

- Completeness: every attempted pano has exactly one successful attempt, and that attempt
  has exactly 6 views (view indices 0-5, no error, every line ``pano_ok``). A pano whose
  attempts all failed is a problem, not merely "not done".
- ``summary.json``: per leg and bundle, panos done, attempts, calls, tokens, finish
  reasons, boxes, HTTP status counts (429s), wall time, and the ledger's cost.

Usage::

    python scripts/analysis/crosswalk_gemini_legs_check.py            # write summary.json
    python scripts/analysis/crosswalk_gemini_legs_check.py --check    # verify, write nothing

``--check`` exits 1 when a pano is incomplete (including attempted and never completed) or
the regenerated summary differs from the committed one byte for byte.
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(REPO, "analysis_out", "crosswalk_gemini_legs_274")
LEDGER = os.path.join(REPO, "analysis_out", "usage_log.jsonl")
BUNDLES = ("crosswalk_juneau_274", "crosswalk_bend_274")
LEGS = ("N1", "N2", "F1", "F2")
N_VIEWS = 6


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def completeness(lines):
    """(done_ids, problems) for one raw file."""
    by_attempt = defaultdict(list)
    for l in lines:
        by_attempt[(l["pano_id"], l["attempt_id"])].append(l)
    ok_attempts = defaultdict(list)
    problems = []
    for (pid, aid), ls in by_attempt.items():
        if not any(l["pano_ok"] for l in ls):
            continue
        if not all(l["pano_ok"] for l in ls):
            problems.append(f"{pid} {aid}: mixed pano_ok flags")
        views = sorted(l["view_index"] for l in ls)
        if views != list(range(N_VIEWS)) or any(l["error"] for l in ls):
            problems.append(f"{pid} {aid}: views {views}, errors {sum(1 for l in ls if l['error'])}")
        ok_attempts[pid].append(aid)
    for pid, aids in ok_attempts.items():
        if len(aids) > 1:
            problems.append(f"{pid}: {len(aids)} successful attempts")
    attempted = {pid for pid, _ in by_attempt}
    for pid in sorted(attempted - set(ok_attempts)):
        n = sum(1 for p, _ in by_attempt if p == pid)
        problems.append(f"{pid}: attempted {n}x, never completed")
    return set(ok_attempts), problems


def r6(x):
    return round(x, 6) if isinstance(x, float) else x


def summarize():
    with open(os.path.join(OUT, "pano_order.json"), encoding="utf-8") as f:
        order = json.load(f)
    gt_n = order["ground_truth_bearing_juneau"]
    juneau_order = [o["pano_id"] for o in order["order"] if o["bundle"] == BUNDLES[0]]
    gt_ids = set(juneau_order[:gt_n])
    ledger = [r for r in read_jsonl(LEDGER) if r.get("bundle") in BUNDLES]
    out, problems_all = {"legs": {}}, []
    for leg in LEGS:
        runs = read_jsonl(os.path.join(OUT, "runs", f"{leg}.jsonl"))
        status = Counter()
        for r in runs:
            for k, v in (r.get("http_status_counts") or {}).items():
                status[k] += v
        leg_doc = {"chunk_attempts": len(runs),
                   "chunk_exits": dict(sorted(Counter(str(r["exit"]) for r in runs).items())),
                   "http_status_counts": dict(sorted(status.items())),
                   "bundles": {}}
        for bundle in BUNDLES:
            lines = read_jsonl(os.path.join(OUT, "raw", leg, f"{bundle}.jsonl"))
            done, problems = completeness(lines)
            problems_all += [f"{leg}/{bundle}: {p}" for p in problems]
            fr = Counter(l["finish_reason"] or ("ERROR" if l["error"] else "NONE") for l in lines)
            ok_lines = [l for l in lines if l["pano_ok"]]
            raw_out = os.path.join(OUT, "raw", leg, f"{bundle}.jsonl")
            rows = [r for r in ledger if r["bundle"] == bundle
                    and (r.get("run_options") or {}).get("raw_out", "").replace("\\", "/")
                    .endswith(f"raw/{leg}/{bundle}.jsonl")]
            leg_doc["bundles"][bundle] = {
                "panos_done": len(done),
                "panos_attempted": len({l["pano_id"] for l in lines}),
                "ground_truth_bearing_done": (len(done & gt_ids) if bundle == BUNDLES[0] else None),
                "attempts": len({(l["pano_id"], l["attempt_id"]) for l in lines}),
                "failed_attempts": len({(l["pano_id"], l["attempt_id"]) for l in lines
                                        if not l["pano_ok"]}),
                "calls_logged": len(lines),
                "calls_with_error": sum(1 for l in lines if l["error"]),
                "finish_reasons": dict(sorted(fr.items())),
                "prompt_tokens": sum(l["prompt_tokens"] or 0 for l in lines),
                "candidates_tokens": sum(l["candidates_tokens"] or 0 for l in lines),
                "thoughts_tokens": sum(l["thoughts_tokens"] or 0 for l in lines),
                "boxes_in_successful_attempts": sum(len(l["boxes"] or []) for l in ok_lines),
                "model_versions": dict(sorted(Counter(l["model_version"] for l in lines
                                                      if l["model_version"]).items())),
                "ledger_rows": len(rows),
                "ledger_calls": sum(r.get("calls") or 0 for r in rows),
                "ledger_est_cost_usd": r6(round(sum(r.get("est_cost_usd") or 0 for r in rows), 4)),
                "ledger_elapsed_s": r6(round(sum(r.get("elapsed_s") or 0 for r in rows), 1)),
            }
        out["legs"][leg] = leg_doc
    out["ledger_rows_total"] = len(ledger)
    out["ledger_est_cost_usd_total"] = r6(round(sum(r.get("est_cost_usd") or 0 for r in ledger), 4))
    return out, problems_all


def dump(obj):
    return (json.dumps(obj, indent=1, sort_keys=True) + "\n").encode("utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    summary, problems = summarize()
    for p in problems[:20]:
        print("INCOMPLETE:", p)
    path = os.path.join(OUT, "summary.json")
    if args.check:
        same = os.path.exists(path) and open(path, "rb").read() == dump(summary)
        print(f"completeness: {'PASS' if not problems else f'FAIL ({len(problems)})'}; "
              f"summary.json: {'identical' if same else 'DIFFERS'}")
        return 0 if (same and not problems) else 1
    with open(path, "wb") as f:
        f.write(dump(summary))
    for leg, d in summary["legs"].items():
        for b, v in d["bundles"].items():
            print(f"{leg} {b}: {v['panos_done']} done / {v['panos_attempted']} attempted, "
                  f"${v['ledger_est_cost_usd']}, {d['http_status_counts'].get('429', 0)} x 429 (leg)")
    print(f"total ${summary['ledger_est_cost_usd_total']}; problems {len(problems)}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
