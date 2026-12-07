#!/usr/bin/env python
"""#276 on gemini-4-neon: does #288's rewrite (r1) help Neon, and how does Neon's as-run
prompt compare with Argon's? (docs/vlm_prompt_276_neon.md)

Scores the committed Neon caches (``benchmark/prompt_opt_276/neon_runs/cache/<run>/``) and
never calls a model. The reading was pre-registered before the first scored call:

* Primary: open pool, RAW output (every detection, no threshold selected), macro F1 over
  the splits that have at least two complete paired runs. A split is complete in a run
  when both arms have every one of its panos.
* Per run: delta = r1 minus zs, paired pano bootstrap (2,000 draws, seed 276).
  Floor = the larger same-arm range of macro F1 across those runs.
* ``read_runs``: "r1 helps Neon" only if delta > 0 in every run, every 95% interval
  excludes 0 and the smallest delta exceeds the floor; the mirror for harm; otherwise
  "not confirmed". Fewer than two runs: "no claim".
* A run cut by the clock or the cap is reported on its paired panos, descriptively only.
* Descriptive: Neon against Argon on the same panos, raw, Argon from #288's three runs
  (local caches only; ``--argon-cache-dir``, repeatable).

    python scripts/analysis/prompt_276_neon.py --argon-cache-dir D:/Git/RampNet/.model_cache \\
        --argon-cache-dir D:/Git/RampNet/.model_cache_argon_rep1 \\
        --argon-cache-dir D:/Git/RampNet/.model_cache_argon_rep2
    python scripts/analysis/prompt_276_neon.py --check [--argon-cache-dir ...]
    python scripts/analysis/prompt_276_neon.py --spend [--usage-log FILE]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import prompt_276_heldout as H  # noqa: E402

REPO_ROOT = H.REPO_ROOT
C, D = H.C, H.D
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts", "model_comparison"))
import run_neon_276 as L  # noqa: E402

OUT_JSON = os.path.join(H.OUT_DIR, "neon_results.json")
OUT_MD = os.path.join(H.OUT_DIR, "neon_results.md")
RUNS = ("1", "2", "3")
SPLITS = ("laurens_mapillary", "bayonne")
THR = 0.0          # raw output


def _r(v, nd=4):
    return None if v is None else round(float(v), nd)


def read_runs(runs, floor):
    """The pre-registered reading over complete paired runs: [{"delta", "ci95"}]."""
    if len(runs) < 2:
        return "no claim"
    d = [r["delta"] for r in runs]
    if all(x > 0 for x in d) and all(r["ci95"][0] > 0 for r in runs) and min(d) > floor:
        return "r1 helps Neon"
    if all(x < 0 for x in d) and all(r["ci95"][1] < 0 for r in runs) and max(d) < -floor:
        return "r1 hurts Neon"
    return "not confirmed"


def complete(have, pids):
    """Both arms hold every pano of the split."""
    return all(set(pids) <= have[a] for a in have)


def paired(have, pids):
    """The panos both arms hold, in split order."""
    common = set.intersection(*(set(v) for v in have.values()))
    return [p for p in pids if p in common]


def _detector(model, body, records):
    args = H._compare_args(".")
    args.gemini_confidence = True
    args.definition, args.prompt_body = None, body
    return D.build_detector("gemini", model, records, args)


def load_points(cache_dir, model, arms, gts, records):
    """{arm: {split: {pid: points}}} for whatever the cache holds."""
    cache = C.DetectionCache(cache_dir, enabled=True)
    out = {}
    for arm, body in arms.items():
        label, det = _detector(model, body, records)
        sig = det.signature()
        out[arm] = {}
        for s, (city, g) in gts.items():
            pts, _ = H.cached_points(cache, label, sig, city, list(g))
            out[arm][s] = {p: v for p, v in pts.items() if v is not None}
    return out


def build(argon_cache_dirs=()):
    rsq = H.radius_sq_for()
    gts = {s: H.load_split_gts(s) for s in SPLITS}
    dev_records, _, _ = C.load_bundle(os.path.join(REPO_ROOT, "benchmark", H.DEV_CITY))
    neon = {run: load_points(str(L.cache_dir(run)), L.MODEL, L.ARMS, gts, dev_records)
            for run in RUNS}
    per_run, coverage = [], {}
    for run in RUNS:
        for s in SPLITS:
            g = gts[s][1]
            have = {a: set(neon[run][a][s]) for a in L.ARMS}
            pids = paired(have, list(g))
            coverage[f"{run}:{s}"] = {"complete": complete(have, list(g)),
                                      "paired": len(pids), "n": len(g),
                                      **{a: len(have[a]) for a in L.ARMS}}
            if not pids:
                continue
            sub = {p: g[p] for p in pids}
            counts = {a: H.pano_counts(neon[run][a][s], sub, rsq, THR) for a in L.ARMS}
            f1 = {a: _r(H.f1_from_counts(*counts[a].sum(0))) for a in L.ARMS}
            pr = {}
            for a in L.ARMS:
                tp, fp, tpr, ngt = counts[a].sum(0)
                pr[a] = {"precision": _r(tp / (tp + fp) if tp + fp else 0.0),
                         "recall": _r(tpr / ngt if ngt else 0.0), "boxes": int(tp + fp)}
            d, lo, hi, p = H.paired_bootstrap({s: counts["r1"]}, {s: counts["zs"]},
                                              np.random.default_rng(H.SEED))
            per_run.append({"run": run, "split": s, "complete": coverage[f"{run}:{s}"]["complete"],
                            "panos": len(pids), "f1": f1, "pr": pr, "delta": _r(d), "ci95": [_r(lo), _r(hi)],
                            "p": _r(p)})
    # primary: splits with >= 2 complete runs; runs complete on all of them
    primary_splits = [s for s in SPLITS
                      if sum(coverage[f"{r}:{s}"]["complete"] for r in RUNS) >= 2]
    primary_runs = [r for r in RUNS
                    if primary_splits and all(coverage[f"{r}:{s}"]["complete"] for s in primary_splits)]
    prim = []
    macro = {a: [] for a in L.ARMS}
    for run in primary_runs:
        counts = {a: {s: H.pano_counts(neon[run][a][s], gts[s][1], rsq, THR) for s in primary_splits}
                  for a in L.ARMS}
        for a in L.ARMS:
            macro[a].append(float(np.mean([H.f1_from_counts(*counts[a][s].sum(0))
                                           for s in primary_splits])))
        d, lo, hi, p = H.paired_bootstrap(counts["r1"], counts["zs"], np.random.default_rng(H.SEED))
        prim.append({"run": run, "macro_f1": {a: _r(macro[a][-1]) for a in L.ARMS},
                     "delta": _r(d), "ci95": [_r(lo), _r(hi)], "p": _r(p)})
    floor = _r(max((max(v) - min(v)) for v in macro.values())) if len(primary_runs) >= 2 else None
    reading = read_runs(prim, floor or 0.0)
    # descriptive: Argon (#288) on the same panos Neon covered; one row per distinct pano set
    argon = None
    if argon_cache_dirs:
        groups = {}
        for row in per_run:
            s = row["split"]
            pids = paired({a: set(neon[row["run"]][a][s]) for a in L.ARMS}, list(gts[s][1]))
            groups.setdefault((s, tuple(pids)), []).append(row["run"])
        argon = []
        for i, cdir in enumerate(argon_cache_dirs):
            pts = load_points(cdir, "gemini-4-argon", L.ARMS, gts, dev_records)
            for (s, pids), neon_runs in groups.items():
                if any(p not in pts[a][s] for a in L.ARMS for p in pids):
                    continue
                sub = {p: gts[s][1][p] for p in pids}
                argon.append({"argon_run": i + 1, "neon_runs": neon_runs, "split": s,
                              "panos": len(pids),
                              "f1": {a: _r(H.f1_from_counts(*H.pano_counts(pts[a][s], sub, rsq, THR)
                                                            .sum(0))) for a in L.ARMS}})
    return {
        "issue": "ProjectSidewalk/RampNet#276", "step": "neon",
        "model": L.MODEL, "arms": L.ARMS, "threshold": THR, "draws": H.DRAWS, "seed": H.SEED,
        "coverage": coverage, "per_run": per_run,
        "primary": {"splits": primary_splits, "runs": prim, "floor": floor, "reading": reading},
        "argon_same_panos": argon,
    }


def render_md(res):
    L_ = ["# #276 on gemini-4-neon: r1 vs zero-shot, raw output", "",
          "Generated by `scripts/analysis/prompt_276_neon.py` from the committed caches. "
          "Do not edit by hand.", "",
          "## Primary (pre-registered)", ""]
    pr = res["primary"]
    L_.append(f"Reading: **{pr['reading']}**. Splits with two or more complete runs: "
              f"{', '.join(pr['splits']) or 'none'}. Floor: "
              f"{'%.3f' % pr['floor'] if pr['floor'] is not None else 'n/a'}.")
    if pr["runs"]:
        L_ += ["", "| Run | zs | r1 | Difference | 95% interval | p |", "|---|---|---|---|---|---|"]
        for r in pr["runs"]:
            L_.append("| %s | %.3f | %.3f | %+.3f | %+.3f to %+.3f | %s |" % (
                r["run"], r["macro_f1"]["zs"], r["macro_f1"]["r1"], r["delta"],
                r["ci95"][0], r["ci95"][1], H.fmt_p(r["p"])))
    L_ += ["", "## Every run and split, on its paired panos", "",
           "| Run | Split | Complete | Paired panos | zs F1 | r1 F1 | Difference | 95% interval |",
           "|---|---|---|---|---|---|---|---|"]
    for r in res["per_run"]:
        L_.append("| %s | %s | %s | %d | %.3f | %.3f | %+.3f | %+.3f to %+.3f |" % (
            r["run"], r["split"], "yes" if r["complete"] else "no", r["panos"],
            r["f1"]["zs"], r["f1"]["r1"], r["delta"], r["ci95"][0], r["ci95"][1]))
    L_ += ["", "Precision and recall (raw output):", "",
           "| Run | Split | zs P | zs R | zs boxes | r1 P | r1 R | r1 boxes |",
           "|---|---|---|---|---|---|---|---|"]
    for r in res["per_run"]:
        z, o = r["pr"]["zs"], r["pr"]["r1"]
        L_.append("| %s | %s | %.3f | %.3f | %d | %.3f | %.3f | %d |" % (
            r["run"], r["split"], z["precision"], z["recall"], z["boxes"],
            o["precision"], o["recall"], o["boxes"]))
    if res["argon_same_panos"]:
        L_ += ["", "## Argon (#288) on the same panos, raw (descriptive)", "",
               "| Argon run | Same panos as Neon runs | Split | Panos | Argon zs | Argon r1 |",
               "|---|---|---|---|---|---|"]
        for a in res["argon_same_panos"]:
            L_.append("| %d | %s | %s | %d | %.3f | %.3f |" % (
                a["argon_run"], ", ".join(a["neon_runs"]), a["split"], a["panos"], a["f1"]["zs"],
                a["f1"]["r1"]))
    L_.append("")
    return "\n".join(L_)


def json_text(res):
    """The committed JSON's exact text: indent 1, LF, one trailing newline."""
    return json.dumps(res, indent=1) + "\n"


def spend_table(usage_log):
    rows = L.study_rows(usage_log)
    by = {}
    for r in rows:
        lab = (r.get("run_options") or {}).get("labels") or {}
        k = (lab.get("run"), lab.get("arm"), r.get("bundle"))
        e = by.setdefault(k, {"rows": 0, "panos_called": 0, "calls": 0, "cost": 0.0,
                              "input_tokens": 0, "output_tokens": 0})
        e["rows"] += 1
        e["panos_called"] += r.get("panos_called") or 0
        e["calls"] += r.get("calls") or 0
        e["cost"] += r.get("est_cost_usd") or 0.0
        e["input_tokens"] += r.get("input_tokens") or 0
        e["output_tokens"] += r.get("output_tokens") or 0
    for k in sorted(by, key=str):
        e = by[k]
        print("run %-5s arm %-2s %-18s rows %2d panos %4d calls %5d  $%8.4f  ($%.4f/pano)" % (
            k[0], k[1], k[2], e["rows"], e["panos_called"], e["calls"], e["cost"],
            e["cost"] / e["panos_called"] if e["panos_called"] else 0))
    print("TOTAL $%.4f over %d rows" % (sum(e["cost"] for e in by.values()), len(rows)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--argon-cache-dir", action="append", default=[],
                    help="a #288 Argon cache (repeatable): adds the descriptive comparison")
    ap.add_argument("--check", action="store_true",
                    help="regenerate and compare with the committed JSON instead of writing")
    ap.add_argument("--spend", action="store_true", help="print this study's ledger rows")
    ap.add_argument("--usage-log", default=None)
    args = ap.parse_args(argv)
    if args.spend:
        from compare import default_usage_log
        spend_table(args.usage_log or default_usage_log())
        return 0
    res = build(args.argon_cache_dir)
    rel = os.path.relpath(OUT_JSON, REPO_ROOT).replace("\\", "/")
    if args.check:
        if args.argon_cache_dir:
            # Everything is regenerable: compare both committed files byte for byte.
            bad = [os.path.relpath(path, REPO_ROOT).replace("\\", "/")
                   for path, text in ((OUT_JSON, json_text(res)), (OUT_MD, render_md(res)))
                   if open(path, "rb").read() != text.encode("utf-8")]
            if bad:
                print("MISMATCH: %s not byte-identical to the regenerated output"
                      % ", ".join(bad))
                return 1
            print("OK: %s and neon_results.md reproduce byte for byte" % rel)
            return 0
        # Without #288's caches the Argon rows (in both files) cannot be rebuilt, so
        # compare the JSON's other fields by value.
        with open(OUT_JSON, encoding="utf-8") as f:
            committed = json.load(f)
        committed["argon_same_panos"] = None
        if committed != res:
            print("MISMATCH: %s does not reproduce from the caches" % rel)
            return 1
        print("OK: %s reproduces from the caches (Argon rows not checked)" % rel)
        return 0
    os.makedirs(H.OUT_DIR, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8", newline="") as f:
        f.write(json_text(res))
    with open(OUT_MD, "w", encoding="utf-8", newline="") as f:
        f.write(render_md(res))
    print(render_md(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
