"""Does the CurbRamp validator separate Rio Linda's rolled-corner false positives? (#258)

A pre-registered read on the 148 reviewed RampNet detections (all >= 0.55) of the Rio Linda
bundle. The frozen plan is ``analysis_out/verifier_258_rio_linda/PLAN_FROZEN.md`` (its sha256
is ``PLAN_SHA256``; posted as #258 comment 7689138421 before any score existed). Results and
replication are in docs/verifier_258.md, "Rio Linda".

* **S**, the primary endpoint: AUC of the validator's P(correct), TRUE vs ROLLED, within strata
  of RampNet's own score, averaged with weights = the stratum's ROLLED count. RampNet's score
  alone already separates the classes, so a raw validator AUC would prove nothing.
* **D**, the operating read: ROLLED removed by the validator's shipped cut (keep iff
  ``pred == "correct"``) minus ROLLED removed by the RampNet-only threshold that keeps the
  nearest number of TRUE.

Intervals resample panos within their review ``group`` (the 100 panos that carry detections),
B = 2000, seed 258, 95% percentile. Outcome rules are applied to unrounded values.

    python scripts/analysis/rolled_curb_validator_258.py build            # needs commit 4faa1065
    python scripts/analysis/rolled_curb_validator_258.py read             # write rolled_curb.json
    python scripts/analysis/rolled_curb_validator_258.py --check          # committed inputs only
    python scripts/analysis/rolled_curb_validator_258.py --verify-source [--panos DIR]

Everything but ``build`` and ``--verify-source`` uses only files committed in ``DIR``, plus the
committed laurens_mapillary scores that the reproduction gate compares against. CPU only.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from validator_auc_258 import auc  # noqa: E402
from validator_fusion_258 import fused_prob  # noqa: E402
from validator_score_258 import sha256_file  # noqa: E402
from verifier_candidates_258 import dumps as dump_table  # noqa: E402

DIR = os.path.join(REPO, "analysis_out", "verifier_258_rio_linda")
V258 = os.path.join(REPO, "analysis_out", "verifier_258")
PLAN_SHA256 = "ad1a466aa8e1505c35ad9f7ff53cb0c72feb2c2da725b446757d8711b060a0c0"

SOURCE_COMMIT = "4faa1065268c9981c260993dcc4cf47072ec78e1"   # PR #309's head
SOURCE_SHA256 = {
    "verdicts.json": "5ceb1b009654bee0bfa2fde3857f502d1eb8ccc557cf89d39ccc6b83364fdd75",
    "records.jsonl": "02b51dfbe304ad6bb542dd29f7408ea33b81c4260172d72effff48d68114797f",
    "imagery_manifest.json": "03bf7a53c77b4c30110fed7d3683b94afc43ca93b63858184c8bdb92a448f002"}

#: The 20 detections set false under the rolled-curb ruling (verdicts.json ``review_notes``).
ROLLED = {"1190433036505365": [0], "1267826795267022": [0], "1408697707119700": [1, 3, 4],
          "1415823772753965": [0], "1564215844816362": [0], "1638061204212604": [0],
          "1642861157068441": [0, 1], "1836839383637782": [0], "1958637982203885": [0],
          "2143733846456038": [1], "2323458221484641": [0], "2666951553680335": [0],
          "2793813900952922": [0], "3384112168407664": [0], "715517981498684": [0],
          "740930258875176": [0], "923686263500023": [0]}
#: Sensitivity (ii): doubtful verdicts relabelled ROLLED (five TRUE, one other false). Picked by
#: hand from the rater's notes when the plan was reviewed; no mechanical rule.
RELABEL = {"777997988695119": [0], "925237646713156": [0], "932094389159976": [0],
           "1670916487228193": [0], "2437175733372908": [0], "1548859339525753": [0]}
#: Post hoc (PR #321 review 1, finding 3): two more TRUE on panos with a rolled-curb note.
POST_HOC_RELABEL = {"2143733846456038": [0], "1328536452364197": [0]}
NOTE_RE = re.compile("rolled|sloped", re.I)
LEAVE_OUT = "1408697707119700"

STRATA = ((0.55, 0.65), (0.65, 0.80), (0.80, None))   # [lo, hi); the last is closed at 1
B, SEED, ROUND = 2000, 258, 4
D_BAR = 5
FUSION_W, FUSION_CUT = np.array([-0.0309, 1.1829, 0.2004]), 0.27   # validator_fusion.json

OUTCOMES = {
    "gate_worth_designing":
        "On this split the validator carries information about these rolled-corner false positives "
        "beyond RampNet's score, and its shipped cut beats raising the threshold. A validator gate "
        "for rolled-curb cities is worth designing, and needs its own test on other data.",
    "no_gate":
        "The validator carries added information here, but its shipped cut does no better than a "
        "higher RampNet threshold. No gate follows from this.",
    "no_added_separation":
        "No useful added separation. Drop the validator as a fix for this city's hold; the options "
        "are a higher threshold or rolled curbs as hard negatives in training.",
    "inconclusive": "Inconclusive at n = 20.",
    "label_dependent":
        "Inconclusive: the result depends on how doubtful verdicts are labelled."}


# --------------------------------------------------------------------------- #
# Pure helpers -- unit-tested in tests/test_rolled_curb_validator_258.py
# --------------------------------------------------------------------------- #
def stratum_of(s):
    """Stratum index of each RampNet score."""
    return np.digitize(np.asarray(s, dtype=float), [lo for lo, _ in STRATA[1:]])


def stratified_auc(v, positive, stratum):
    """Within-stratum AUCs averaged by the stratum's negative (ROLLED) count; strata with no
    positive or no negative are dropped. NaN if none is left."""
    num = den = 0.0
    for k in np.unique(stratum):
        m = stratum == k
        n_neg = int((~positive[m]).sum())
        if n_neg and positive[m].any():
            num += n_neg * auc(v[m], positive[m])
            den += n_neg
    return num / den if den else float("nan")


def matched_threshold(s, is_true, n_target):
    """RampNet threshold (keep iff score >= t) whose number of TRUE kept is nearest
    ``n_target``; ties go to the higher threshold. Candidates are every score present, plus one
    above the maximum."""
    t = np.append(np.unique(s), s.max() + 1e-6)
    kept = is_true.sum() - np.searchsorted(np.sort(s[is_true]), t, side="left")
    gap = np.abs(kept - n_target)
    return float(t[np.flatnonzero(gap == gap.min())[-1]])


def outcome_row(s_ci, d, d_ci):
    """The plan's section 5 table, first four rows, on unrounded values."""
    lo, hi = s_ci
    if hi < 0.70:
        return "no_added_separation"
    if lo > 0.50:
        return "gate_worth_designing" if d >= D_BAR and d_ci[0] > 0 else "no_gate"
    return "inconclusive"


def outcome(main, sensitivities):
    """The one reported row: the fifth row if any sensitivity lands elsewhere."""
    return main if all(x == main for x in sensitivities) else "label_dependent"


# --------------------------------------------------------------------------- #
# Source bundle -> detections.json
# --------------------------------------------------------------------------- #
def source_blob(name):
    """Blob bytes at the pinned commit, hash-checked; None when the commit is absent."""
    if subprocess.run(["git", "-C", REPO, "cat-file", "-e", SOURCE_COMMIT + "^{commit}"],
                      capture_output=True).returncode:
        return None
    b = subprocess.run(["git", "-C", REPO, "show", f"{SOURCE_COMMIT}:benchmark/rio_linda/{name}"],
                       capture_output=True, check=True).stdout
    got = hashlib.sha256(b).hexdigest()
    if got != SOURCE_SHA256[name]:
        raise ValueError(f"{name} at {SOURCE_COMMIT[:8]}: sha256 {got} != pinned")
    return b


def build_table():
    """The 148-row table from the pinned blobs, or None when the commit is absent."""
    from rampnet.detection_eval import build_ground_truth
    blobs = {n: source_blob(n) for n in SOURCE_SHA256}
    if None in blobs.values():
        return None
    verdicts = json.loads(blobs["verdicts.json"])
    records = [json.loads(x) for x in blobs["records.jsonl"].decode("utf-8").splitlines() if x]
    listed = next(c for c in verdicts["review_notes"]["caveats"] if c.startswith("Rolled-curb ruling"))
    assert (sorted(re.findall(r"(\d+)\[(\d+)\]", listed))
            == sorted((p, str(i)) for p, ix in ROLLED.items() for i in ix)), "ROLLED ids"
    rows, n_gt = [], 0
    for rec in records:
        pid = rec["pano"]["panorama_id"]
        e = verdicts["panos"][pid]
        dets = rec["detections"]
        assert len(dets) == len(e["dets"]), pid
        gt = build_ground_truth([(d["x_normalized"], d["y_normalized"]) for d in dets],
                                e["dets"], e["missed"], e["no_missed"])
        assert gt.fn_confirmed, pid
        n_gt += len(gt.gt_points)
        noted = bool(NOTE_RE.search(e.get("note") or ""))
        for i, (d, verdict) in enumerate(zip(dets, e["dets"])):
            if i in ROLLED.get(pid, ()):
                assert verdict is False, (pid, i)
                cls = "ROLLED"
            else:
                cls = {"True": "TRUE", "unsure": "UNSURE"}.get(str(verdict), "OTHER_FALSE")
            rows.append({"pano": pid, "index": i, "x": d["x_normalized"], "y": d["y_normalized"],
                         "score": round(d["confidence"], 6), "verdict": verdict, "class": cls,
                         "group": e["group"],
                         "flags": {"rolled_note": noted, "relabel": i in RELABEL.get(pid, ())}})
    return {"split": "rio_linda", "source_commit": SOURCE_COMMIT, "source_sha256": SOURCE_SHA256,
            "n_panos": len(records), "n_gt": n_gt, "n_candidates": len(rows), "candidates": rows}


# --------------------------------------------------------------------------- #
# The read
# --------------------------------------------------------------------------- #
class Data:
    """Table rows joined with their validator scores, as arrays, plus the bootstrap draws."""

    def __init__(self, rows, cls=None, drop=None, panos=None):
        self.s = np.array([r["score"] for r in rows])
        self.v = np.array([r["p_correct"] for r in rows])
        self.keep = np.array([r["pred"] == "correct" for r in rows])
        self.cls = np.array([r["class"] for r in rows] if cls is None else cls)
        self.rows = rows
        use = np.ones(len(rows), bool) if drop is None else ~np.asarray(drop)
        units, where = {}, {}
        for i, r in enumerate(rows):
            if panos is not None and r["pano"] not in panos:
                continue
            g = units.setdefault(r["group"], [])
            if r["pano"] not in where:
                g.append(r["pano"])
                where[r["pano"]] = []
            if use[i]:
                where[r["pano"]].append(i)
        self.groups = [[np.array(where[p], int) for p in units[g]] for g in sorted(units)]
        self.all = np.array(sorted(i for w in where.values() for i in w), int)

    def draws(self):
        rng = np.random.default_rng(SEED)
        for _ in range(B):
            yield np.concatenate([g[k] for g in self.groups for k in rng.integers(0, len(g), len(g))])

    def interval(self, stat):
        """``stat`` on the data, its 95% interval, and the number of undefined draws."""
        vals = np.array([stat(idx) for idx in self.draws()], float)
        ok = vals[np.isfinite(vals)]
        return (float(stat(self.all)), [float(x) for x in np.percentile(ok, [2.5, 97.5])],
                int(len(vals) - len(ok)))

    def s_stat(self, idx, negatives=("ROLLED",)):
        c = self.cls[idx]
        i = idx[(c == "TRUE") | np.isin(c, negatives)]
        return stratified_auc(self.v[i], self.cls[i] == "TRUE", stratum_of(self.s[i]))

    def auc_stat(self, x, idx, negatives=("ROLLED",)):
        c = self.cls[idx]
        i = idx[(c == "TRUE") | np.isin(c, negatives)]
        return auc(x[i], self.cls[i] == "TRUE")

    def threshold(self, idx):
        t = self.cls[idx] == "TRUE"
        if not t.any():
            return float("nan")
        return matched_threshold(self.s[idx], t, int((t & self.keep[idx]).sum()))

    def d_stat(self, idx):
        t = self.threshold(idx)
        if np.isnan(t):
            return t
        rolled = self.cls[idx] == "ROLLED"
        return float((rolled & ~self.keep[idx]).sum() - (rolled & (self.s[idx] < t)).sum())

    def counts(self, mask):
        return {c: int((mask & (self.cls == c))[self.all].sum())
                for c in ("TRUE", "ROLLED", "OTHER_FALSE", "UNSURE")}


def r4(x):
    return [r4(i) for i in x] if isinstance(x, (list, tuple)) else round(float(x), ROUND)


def endpoints(data):
    """S, D and the table row they land in."""
    s, s_ci, s_bad = data.interval(data.s_stat)
    d, d_ci, d_bad = data.interval(data.d_stat)
    return {"n": data.counts(np.ones(len(data.cls), bool)),
            "S": r4(s), "S_ci": r4(s_ci), "D": int(d), "D_ci": r4(d_ci),
            "matched_threshold": round(data.threshold(data.all), 6),
            "undefined_draws": {"S": s_bad, "D": d_bad}, "row": outcome_row(s_ci, d, d_ci)}


def no_row(block):
    """An ``endpoints`` block without its table row: no rule reads the descriptive subsets."""
    return {k: v for k, v in block.items() if k != "row"}


def raw_aucs(data, negatives=("ROLLED",)):
    """Unstratified AUCs of both scores and their paired difference (descriptive)."""
    out = {}
    for name, f in (("validator", lambda i: data.auc_stat(data.v, i, negatives)),
                    ("rampnet", lambda i: data.auc_stat(data.s, i, negatives)),
                    ("validator_minus_rampnet", lambda i: data.auc_stat(data.v, i, negatives)
                     - data.auc_stat(data.s, i, negatives))):
        p, ci, _ = data.interval(f)
        out[name], out[name + "_ci"] = r4(p), r4(ci)
    return out


def kept_block(data, mask, n_gt):
    """Counts kept, with precision (unsure abstains) and recall over all reviewed ramps."""
    k = data.counts(mask)
    n = k["TRUE"] + k["ROLLED"] + k["OTHER_FALSE"]
    return {"kept": k, "precision": r4(k["TRUE"] / n), "recall": r4(k["TRUE"] / n_gt)}


def tail_reject(x, cls, loss):
    """ROLLED rejected by the highest cut on ``x`` that loses at most ``loss`` of TRUE."""
    t = np.sort(x[cls == "TRUE"])
    k = int(loss * len(t))
    return {"true_lost": int((t < t[k]).sum()), "rolled_rejected": int((x[cls == "ROLLED"] < t[k]).sum())}


def within_pano(data):
    """TRUE vs ROLLED on the same pano, over the rolled-note panos that hold a TRUE."""
    panos, pairs, wins = [], 0, {"validator": 0.0, "rampnet": 0.0}
    noted = sorted({r["pano"] for r in data.rows
                    if r["flags"]["rolled_note"] and r["class"] == "TRUE"})
    for p in noted:
        i = np.array([r["pano"] == p for r in data.rows])
        a, b = i & (data.cls == "TRUE"), i & (data.cls == "ROLLED")
        if not b.any():
            continue
        panos.append(p)
        pairs += int(a.sum() * b.sum())
        for name, x in (("validator", data.v), ("rampnet", data.s)):
            d = x[a][:, None] - x[b][None, :]
            wins[name] += float((d > 0).sum() + 0.5 * (d == 0).sum())
    return {"n_rolled_note_panos_with_true": len(noted), "panos_with_both": panos,
            "pairs": pairs, "pairs_true_higher": wins}


def join(table, scores):
    """Table rows plus ``p_correct`` / ``pred`` / ``depth_m`` / ``crop_half``."""
    rows = []
    assert len(scores["rows"]) == len(table["candidates"])
    for i, (c, r) in enumerate(zip(table["candidates"], scores["rows"])):
        assert (r["index"], r["pano"], r["x"], r["y"]) == (i, c["pano"], c["x"], c["y"]), i
        rows.append({**c, **{k: r[k] for k in ("p_correct", "pred", "depth_m", "crop_half")}})
    return rows


def analyse(table, scores):
    """Every number of the read. ``scores`` is a ``validator_score_258.py`` output."""
    rows, n_gt = join(table, scores), table["n_gt"]
    main = Data(rows)
    relabelled = ["ROLLED" if r["flags"]["relabel"] else r["class"] for r in rows]
    sens = {"i_drop_true_on_rolled_note_panos":
            Data(rows, drop=[r["flags"]["rolled_note"] and r["class"] == "TRUE" for r in rows]),
            "ii_relabel_doubtful_to_rolled": Data(rows, cls=relabelled)}
    primary = endpoints(main)
    sens = {k: endpoints(d) for k, d in sens.items()}
    row = outcome(primary["row"], [x["row"] for x in sens.values()])

    post_hoc = Data(rows, cls=["ROLLED" if r["index"] in POST_HOC_RELABEL.get(r["pano"], ()) else c
                               for r, c in zip(rows, relabelled)])
    not_top = Data(rows, panos={r["pano"] for r in rows if r["group"] != "top"})
    minus_one = Data(rows, panos={r["pano"] for r in rows} - {LEAVE_OUT})
    every_false = ("ROLLED", "OTHER_FALSE")
    s_all = main.interval(lambda i: main.s_stat(i, every_false))
    fused = fused_prob(FUSION_W, main.s, main.v)
    strata = []
    for k, (lo, hi) in enumerate(STRATA):
        m = (stratum_of(main.s) == k) & np.isin(main.cls, ("TRUE", "ROLLED"))
        strata.append({"rampnet_score": [lo, hi], "n_true": int((m & (main.cls == "TRUE")).sum()),
                       "n_rolled": int((m & (main.cls == "ROLLED")).sum()),
                       "validator_auc": r4(auc(main.v[m], main.cls[m] == "TRUE"))})
    med = {c: {k: float(np.median([r[k] for r in rows if r["class"] == c]))
               for k in ("depth_m", "crop_half", "p_correct")}
           for c in ("TRUE", "ROLLED", "OTHER_FALSE", "UNSURE")}
    return {
        "outcome": {"row": row, "sentence": OUTCOMES[row], "primary_row": primary["row"],
                    "D_bar": D_BAR},
        "primary": primary, "strata": strata, "sensitivities": sens,
        "post_hoc_not_in_plan": {"ii_plus_two_more_true_relabelled": endpoints(post_hoc)},
        "descriptive": {
            "raw_auc_true_vs_rolled": raw_aucs(main),
            "true_vs_all_false": {**raw_aucs(main, every_false),
                                  "stratified": r4(s_all[0]), "stratified_ci": r4(s_all[1])},
            "group_not_top": no_row(endpoints(not_top)),
            "without_pano_" + LEAVE_OUT: no_row(endpoints(minus_one)),
            "operating": {
                "no_cut": kept_block(main, np.ones(len(rows), bool), n_gt),
                "shipped_cut": kept_block(main, main.keep, n_gt),
                "matched_threshold": kept_block(main, main.s >= primary["matched_threshold"], n_gt)},
            "in_sample_tail": {name: {f"true_loss_{int(q * 100)}pct": tail_reject(x, main.cls, q)
                                      for q in (0.05, 0.10)}
                               for name, x in (("validator", main.v), ("rampnet", main.s))},
            "within_pano": within_pano(main), "medians": med,
            "fused_rule_dropped": main.counts(fused < FUSION_CUT)}}


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def gate(cand, ref, new):
    """Plan section 6: local laurens_mapillary scores against the committed ones."""
    a, b, c = ref["rows"], new["rows"], cand["candidates"]
    assert len(a) == len(b) == len(c) and all(
        (p["pano"], p["x"], p["y"]) == (q["pano"], q["x"], q["y"]) for p, q in zip(a, b))
    same = np.array([p["pred"] == q["pred"] for p, q in zip(a, b)])
    va, vb = (np.array([r["p_correct"] for r in x]) for x in (a, b))
    crop = np.array([abs(q["crop_half"] - p["crop_half"]) / p["crop_half"] for p, q in zip(a, b)])
    hi = np.array([r["score"] >= 0.55 for r in c])
    lab = np.array([r["label"] for r in c])
    k = hi & (lab != "ignored")
    d = np.abs(logit(vb) - logit(va))[hi]
    auc_ref, auc_new = auc(va[k], lab[k] == "tp"), auc(vb[k], lab[k] == "tp")
    passed = bool(same.mean() >= 0.99 and same[hi].sum() >= 110 and np.median(d) <= 0.05
                  and np.percentile(d, 99) <= 0.5 and abs(auc_new - auc_ref) <= 0.01
                  and (crop <= 0.02).mean() >= 0.99)
    return {"passed": passed, "n_rows": len(a), "n_rows_at_055": int(hi.sum()),
            "pred_same": int(same.sum()), "pred_same_at_055": int(same[hi].sum()),
            "logit_diff_at_055": {"median": round(float(np.median(d)), 6),
                                  "p99": round(float(np.percentile(d, 99)), 6),
                                  "max": round(float(d.max()), 6)},
            "p_correct_diff_max": round(float(np.abs(vb - va).max()), 6),
            "auc_at_055": {"committed": r4(auc_ref), "local": r4(auc_new), "n": int(k.sum())},
            "crop_half_within_2pct": int((crop <= 0.02).sum()),
            "crop_half_rel_diff_max": round(float(crop.max()), 6),
            "gpu": new["run"]["gpu"], "versions": new["run"]["versions"]}


# --------------------------------------------------------------------------- #
def load(*parts):
    with open(os.path.join(*parts), encoding="utf-8") as f:
        return json.load(f)


def result_text():
    """rolled_curb.json, re-derived from the committed files."""
    table_path = os.path.join(DIR, "detections.json")
    table, scores = load(table_path), load(DIR, "validator_scores", "rio_linda.json")
    assert scores["candidates_sha256"] == sha256_file(table_path), "scores are of another table"
    g = gate(load(V258, "candidates", "laurens_mapillary.json"),
             load(V258, "validator_scores", "laurens_mapillary.json"),
             load(DIR, "gate", "laurens_mapillary.json"))
    out = {"script": "scripts/analysis/rolled_curb_validator_258.py", "plan_sha256": PLAN_SHA256,
           "rules_commit": scores["run"]["repo_commit"],
           "detections_sha256": scores["candidates_sha256"],
           "bootstrap": {"B": B, "seed": SEED, "unit": "pano within review group"},
           "gate": g, **analyse(table, scores)}
    return json.dumps(out, indent=1, sort_keys=True) + "\n"


def same_bytes(path, text):
    try:
        with open(path, encoding="utf-8", newline="") as f:
            return f.read() == text
    except OSError:
        return False


def verify_source(panos):
    table = build_table()
    if table is None:
        print(f"skipped: commit {SOURCE_COMMIT[:8]} is not in this clone")
        return 0
    if not same_bytes(os.path.join(DIR, "detections.json"), dump_table(table)):
        print("detections.json does not match the source blobs")
        return 1
    print("detections.json matches the source blobs")
    if panos:
        entries = json.loads(source_blob("imagery_manifest.json"))["panos"]
        ids = sorted({r["pano"] for r in table["candidates"]})
        bad = [p for p in ids
               if sha256_file(os.path.join(panos, entries[p]["file"])) != entries[p]["sha256"]]
        print(f"{len(ids) - len(bad)} of {len(ids)} panos match the imagery manifest")
        return int(bool(bad))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", nargs="?", choices=("build", "read"))
    ap.add_argument("--check", action="store_true",
                    help="re-derive rolled_curb.json from the committed inputs and compare bytes")
    ap.add_argument("--verify-source", action="store_true",
                    help="re-derive detections.json from the pinned blobs and compare bytes")
    ap.add_argument("--panos", help="with --verify-source: hash these panos against the manifest")
    args = ap.parse_args(argv)
    if args.verify_source:
        return verify_source(args.panos)
    if args.check:
        same = same_bytes(os.path.join(DIR, "rolled_curb.json"), result_text())
        print("current" if same else "stale or missing: rolled_curb.json")
        return int(not same)
    if args.command == "build":
        name, table = "detections.json", build_table()
        if table is None:
            sys.exit(f"commit {SOURCE_COMMIT} is not in this clone; fetch it first")
        text = dump_table(table)
    elif args.command == "read":
        name, text = "rolled_curb.json", result_text()
    else:
        ap.error("nothing to do: build, read, --check or --verify-source")
    os.makedirs(DIR, exist_ok=True)
    with open(os.path.join(DIR, name), "w", encoding="utf-8", newline="") as f:
        f.write(text)
    print(text if name == "rolled_curb.json" else f"wrote {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
