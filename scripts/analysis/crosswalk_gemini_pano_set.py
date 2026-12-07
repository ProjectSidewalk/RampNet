"""Build the two pano bundles and the leg order for the #274 Gemini crosswalk legs.

The legs cache Gemini crosswalk detections on every Juneau pano already on local disk
and on the 110 Bend benchmark panos, so they can be scored once crosswalk ground truth
exists (plan: RampNet#274, comment 7460616723; doc: docs/crosswalk_gemini_legs_274.md).

What it writes (all committed except ``panos/``, which the ``benchmark/*/panos/`` rule
ignores):

- ``benchmark/crosswalk_juneau_274/`` and ``benchmark/crosswalk_bend_274/``: a
  ``records.jsonl`` with ``pano.panorama_id``, width, height and a provenance pointer per
  pano, a ``pano_set.json`` (every pano's strata as a list, the sha256 of the copied file,
  and training membership), and ``panos/<id>.jpg`` copied from the sources (never linked).
- ``analysis_out/crosswalk_gemini_legs_274/pano_order.json``: the order every leg walks
  (recall285 first, then the curb-ramp benchmark split, then a seeded shuffle of the
  rest, then Bend), and ``chunks/<bundle>__NN.txt``, the 50-pano chunks the launcher runs.

The sources are local working copies, named by flag so the script runs anywhere they
exist. The committed ``pano_set.json`` pins each file by sha256, so a rebuilt set can be
checked against it with ``--check`` (no copy, no write).

Usage::

    python scripts/analysis/crosswalk_gemini_pano_set.py \\
        --scratch D:/Git/sal-scratch-keep --panos-root D:/Git/RampNet/benchmark
    python scripts/analysis/crosswalk_gemini_pano_set.py --check \\
        --scratch D:/Git/sal-scratch-keep --panos-root D:/Git/RampNet/benchmark
    python scripts/analysis/crosswalk_gemini_pano_set.py --check-committed   # no sources; CI
"""
import argparse
import glob
import hashlib
import json
import os
import random
import shutil
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SEED = 274
CHUNK = 50
JUNEAU = "crosswalk_juneau_274"
BEND = "crosswalk_bend_274"
OUT_DIR = os.path.join(REPO, "analysis_out", "crosswalk_gemini_legs_274")
# The Juneau strata, in leg order. The first two carry (or will carry) ground truth:
# recall285 has Jon's crosswalk marks, the benchmark split has the curb-ramp review.
JUNEAU_STRATA = ("recall285", "benchmark", "confirm", "s5mine", "s5eval")
GT_STRATA = ("recall285", "benchmark")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def image_size(path):
    from PIL import Image
    with Image.open(path) as im:
        return im.size


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def jpgs_under(root):
    """{pano_id: path} for every .jpg under ``root`` (recursively)."""
    out = {}
    for p in glob.glob(os.path.join(root, "**", "*.jpg"), recursive=True):
        pid = os.path.splitext(os.path.basename(p))[0]
        if pid in out:
            raise SystemExit(f"duplicate pano id {pid} under {root}")
        out[pid] = p
    return out


def source_layout(scratch, panos_root):
    """Where each stratum's files and (when there is one) its records live. Paths are
    recorded relative to the flag they came from, so the committed file names no
    machine."""
    return {
        "recall285": {"dir": ("scratch", "recall285/juneau-ak_native"),
                      "records": ("scratch", "recall285/juneau-ak_draw_records.jsonl")},
        "benchmark": {"dir": ("panos_root", "juneau/panos"),
                      "records": ("repo", "benchmark/juneau/records.jsonl")},
        "confirm": {"dir": ("scratch", "crosswalk274-confirm/juneau_native"),
                    "records": ("scratch", "crosswalk274-confirm/juneau_draw_records.jsonl")},
        "s5mine": {"dir": ("scratch", "s5-mine/store/juneau-ak"), "records": None},
        "s5eval": {"dir": ("scratch", "s5-mine/eval_store/juneau-ak"), "records": None},
        "bend": {"dir": ("panos_root", "bend/panos"),
                 "records": ("repo", "benchmark/bend/records.jsonl")},
    }


def resolve(base, rel, scratch, panos_root):
    root = {"scratch": scratch, "panos_root": panos_root, "repo": REPO}[base]
    return os.path.join(root, rel)


def training_membership(train_roots):
    """{model: set(ids)} of the pano ids in each crosswalk model's train/val/test dirs."""
    out = {}
    for spec in train_roots:
        name, _, path = spec.partition("=")
        ids = {}
        for split in ("train", "val", "test"):
            d = os.path.join(path, split)
            if not os.path.isdir(d):
                raise SystemExit(f"--train-root {spec}: no {split}/ under {path}")
            ids[split] = {os.path.splitext(f)[0] for f in os.listdir(d) if f.endswith(".jpg")}
        out[name] = ids
    return out


def collect(scratch, panos_root):
    """{bundle: {pid: {"strata": [...], "src": {stratum: path}, "rec": pano block or None}}}."""
    layout = source_layout(scratch, panos_root)
    juneau, bend = {}, {}
    for stratum in JUNEAU_STRATA + ("bend",):
        spec = layout[stratum]
        files = jpgs_under(resolve(*spec["dir"], scratch, panos_root))
        recs = {}
        if spec["records"]:
            for r in read_jsonl(resolve(*spec["records"], scratch, panos_root)):
                recs[r["pano"]["panorama_id"]] = r["pano"]
            missing = sorted(set(recs) - set(files))
            if missing:
                raise SystemExit(f"{stratum}: {len(missing)} record(s) with no file, e.g. {missing[0]}")
            # A file without a record is a stray (an index.csv is not a .jpg); keep
            # only what the records list, so a stratum is exactly its draw.
            files = {p: files[p] for p in recs}
        target = bend if stratum == "bend" else juneau
        for pid, path in files.items():
            e = target.setdefault(pid, {"strata": [], "src": {}, "rec": None})
            e["strata"].append("benchmark" if stratum == "bend" else stratum)
            e["src"][stratum] = path
            if recs.get(pid) and e["rec"] is None:
                e["rec"] = recs[pid]
    return {JUNEAU: juneau, BEND: bend}


def leg_order(sets, benchmark_order):
    """The order every leg walks, as [(bundle, pid)]. recall285 (its draw order), then the
    benchmark split (its records order), then a seeded shuffle of the remaining Juneau
    panos, then a seeded shuffle of Bend. A leg cut by the deadline keeps the
    ground-truth-bearing panos and a random subsample of the rest."""
    j = sets[JUNEAU]
    first = [p for p in benchmark_order["recall285"]]
    bench = [p for p in benchmark_order["benchmark"] if p not in set(first)]
    seen = set(first) | set(bench)
    rest = sorted(p for p in j if p not in seen)
    rng = random.Random(SEED)
    rng.shuffle(rest)
    bend = sorted(sets[BEND])
    random.Random(SEED).shuffle(bend)
    return ([(JUNEAU, p) for p in first + bench + rest]
            + [(BEND, p) for p in bend])


def records_text(bundle, panos, bundle_order):
    """The bundle's records.jsonl: one line per pano in leg order, from its pano_set entry
    (id, width, height, strata). What compare.py actually ran on."""
    return "".join(
        json.dumps({"pano": {"panorama_id": pid, "width": panos[pid]["width"],
                             "height": panos[pid]["height"]},
                    "provenance": {"pano_set": f"benchmark/{bundle}/pano_set.json",
                                   "strata": panos[pid]["strata"]}}, sort_keys=True) + "\n"
        for pid in bundle_order)


def chunk_list(order):
    chunks = []
    for bundle in (JUNEAU, BEND):
        ids = [p for b, p in order if b == bundle]
        for i in range(0, len(ids), CHUNK):
            chunks.append({"name": f"{bundle}__{i // CHUNK:02d}", "bundle": bundle,
                           "start": i, "ids": ids[i:i + CHUNK]})
    return chunks


def order_document(order, chunks, n_gt):
    return {
        "seed": SEED, "chunk_size": CHUNK,
        "ground_truth_bearing_juneau": n_gt,
        "order": [{"bundle": b, "pano_id": p} for b, p in order],
        "chunks": [{k: c[k] for k in ("name", "bundle", "start")} | {"n": len(c["ids"])}
                   for c in chunks],
    }


def build(args, write=True):
    sets = collect(args.scratch, args.panos_root)
    layout = source_layout(args.scratch, args.panos_root)
    # Draw order of the two ground-truth strata, from their records files.
    order_src = {}
    for s in GT_STRATA:
        order_src[s] = [r["pano"]["panorama_id"]
                        for r in read_jsonl(resolve(*layout[s]["records"], args.scratch, args.panos_root))]
    train = training_membership(args.train_root)
    order = leg_order(sets, order_src)
    n_gt = sum(1 for b, p in order if b == JUNEAU
               and any(s in GT_STRATA for s in sets[JUNEAU][p]["strata"]))
    summary = {}
    for bundle, entries in sets.items():
        bdir = os.path.join(REPO, "benchmark", bundle)
        pdir = os.path.join(bdir, "panos")
        if write:
            os.makedirs(pdir, exist_ok=True)
        panos = {}
        bundle_order = [p for b, p in order if b == bundle]
        for pid in bundle_order:
            e = entries[pid]
            # Every copy of one pano must be the same bytes; otherwise the strata disagree
            # on what "this pano" is and the set is not well defined.
            hashes = {s: sha256_file(path) for s, path in e["src"].items()}
            if len(set(hashes.values())) != 1:
                raise SystemExit(f"{pid}: sources differ: {hashes}")
            digest = next(iter(hashes.values()))
            src_stratum, src_path = next(iter(e["src"].items()))
            w, h = ((e["rec"]["width"], e["rec"]["height"]) if e["rec"]
                    and e["rec"].get("width") else image_size(src_path))
            dest = os.path.join(pdir, pid + ".jpg")
            if write:
                if not (os.path.exists(dest) and sha256_file(dest) == digest):
                    shutil.copyfile(src_path, dest)
                    if sha256_file(dest) != digest:
                        raise SystemExit(f"{pid}: copy does not match its source")
            in_train = {m: sorted(s for s, ids in splits.items() if pid in ids)
                        for m, splits in train.items()}
            panos[pid] = {
                "strata": e["strata"],
                "sha256": digest,
                "bytes": os.path.getsize(src_path),
                "width": w, "height": h,
                "source": {s: layout[s]["dir"][0] + ":" + layout[s]["dir"][1]
                           for s in e["src"]},
                "in_crosswalk_model_data": {m: v for m, v in in_train.items() if v},
            }
        strata_counts = {}
        for v in panos.values():
            for s in v["strata"]:
                strata_counts[s] = strata_counts.get(s, 0) + 1
        overlaps = sum(len(v["strata"]) - 1 for v in panos.values())
        doc = {
            "plan": "RampNet#274 comment 7460616723; docs/crosswalk_gemini_legs_274.md",
            "seed": SEED,
            "n_panos": len(panos),
            "strata_counts": strata_counts,
            "strata_overlaps": overlaps,
            "crosswalk_model_data_dirs": {m: sorted(splits) for m, splits in train.items()},
            "crosswalk_model_data_counts": {
                m: sum(1 for v in panos.values() if m in v["in_crosswalk_model_data"])
                for m in train},
            "panos": panos,
        }
        summary[bundle] = doc
        if write:
            write_json(os.path.join(bdir, "pano_set.json"), doc)
            with open(os.path.join(bdir, "records.jsonl"), "w", encoding="utf-8", newline="") as f:
                f.write(records_text(bundle, panos, bundle_order))
    chunks = chunk_list(order)
    order_doc = order_document(order, chunks, n_gt)
    if write:
        os.makedirs(os.path.join(OUT_DIR, "chunks"), exist_ok=True)
        write_json(os.path.join(OUT_DIR, "pano_order.json"), order_doc)
        for c in chunks:
            with open(os.path.join(OUT_DIR, "chunks", c["name"] + ".txt"), "w",
                      encoding="utf-8", newline="") as f:
                f.write("".join(p + "\n" for p in c["ids"]))
    return summary, order_doc, chunks


def write_json(path, obj):
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(json.dumps(obj, indent=1, sort_keys=True) + "\n")


def _read_bytes(path):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return f.read()


def compare_derived(summary, order_doc, chunks):
    """Names of committed files that differ from the given derivation: both pano_set.json
    and records.jsonl, pano_order.json, and every chunk list."""
    bad = []
    order = [(o["bundle"], o["pano_id"]) for o in order_doc["order"]]
    for bundle, doc in summary.items():
        bdir = os.path.join(REPO, "benchmark", bundle)
        want = (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode("utf-8")
        if _read_bytes(os.path.join(bdir, "pano_set.json")) != want:
            bad.append(f"benchmark/{bundle}/pano_set.json")
        recs = records_text(bundle, doc["panos"], [p for b, p in order if b == bundle])
        if _read_bytes(os.path.join(bdir, "records.jsonl")) != recs.encode("utf-8"):
            bad.append(f"benchmark/{bundle}/records.jsonl")
    want = (json.dumps(order_doc, indent=1, sort_keys=True) + "\n").encode("utf-8")
    if _read_bytes(os.path.join(OUT_DIR, "pano_order.json")) != want:
        bad.append("pano_order.json")
    for c in chunks:
        if (_read_bytes(os.path.join(OUT_DIR, "chunks", c["name"] + ".txt"))
                != "".join(p + "\n" for p in c["ids"]).encode("utf-8")):
            bad.append(c["name"])
    # A stray chunk list is not run (the launcher reads names from pano_order.json), but it
    # would mislead a reader, so the directory must hold exactly the derived lists.
    cdir = os.path.join(OUT_DIR, "chunks")
    extra = sorted(set(f for f in (os.listdir(cdir) if os.path.isdir(cdir) else [])
                       if f.endswith(".txt")) - {c["name"] + ".txt" for c in chunks})
    bad += [f"chunks/{f} (not derived)" for f in extra]
    return bad


def check(args):
    """Rebuild in memory from the sources and compare byte for byte with the committed
    files."""
    bad = compare_derived(*build(args, write=False))
    print("CHECK " + ("FAIL: " + ", ".join(bad) if bad else "PASS"))
    return 1 if bad else 0


def check_committed():
    """No sources needed: the committed files agree with an independent derivation.

    The order is re-derived with ``leg_order`` from the pano sets, the committed curb-ramp
    benchmark records (``benchmark/juneau/records.jsonl``) and the seed. The one input taken
    from ``pano_order.json`` itself is the draw order of the 80 ``recall285`` panos, whose
    draw records live only in the working store. So an entry outside the two bundles, Bend
    ahead of Juneau, a moved or missing pano, or a pano missing from ``pano_set.json`` all
    fail. Then records.jsonl, the chunk lists (and no extra ones), the order's chunk table and
    ``ground_truth_bearing_juneau`` must re-derive byte for byte."""
    with open(os.path.join(OUT_DIR, "pano_order.json"), encoding="utf-8") as f:
        order_doc = json.load(f)
    committed = [(o["bundle"], o["pano_id"]) for o in order_doc["order"]]
    summary, bad = {}, []
    for bundle in (JUNEAU, BEND):
        with open(os.path.join(REPO, "benchmark", bundle, "pano_set.json"), encoding="utf-8") as f:
            summary[bundle] = json.load(f)
    unknown = sorted({b for b, _ in committed} - {JUNEAU, BEND})
    if unknown:
        bad.append(f"pano_order.json names bundle(s) outside the two: {', '.join(unknown)}")
    for bundle in (JUNEAU, BEND):
        ids = [p for b, p in committed if b == bundle]
        if len(ids) != len(set(ids)) or set(ids) != set(summary[bundle]["panos"]):
            bad.append(f"{bundle}: order and pano_set.json list different panos")
    for bundle, doc in summary.items():
        # The per-bundle counts restate the panos; re-count them (a sha256 can only be
        # checked against the source files, by --check).
        panos = doc["panos"].values()
        counts = {}
        for v in panos:
            for s in v["strata"]:
                counts[s] = counts.get(s, 0) + 1
        want = {"n_panos": len(doc["panos"]), "strata_counts": counts,
                "strata_overlaps": sum(len(v["strata"]) - 1 for v in panos),
                "crosswalk_model_data_counts": {
                    m: sum(1 for v in panos if m in v["in_crosswalk_model_data"])
                    for m in doc["crosswalk_model_data_dirs"]}}
        for k, v in want.items():
            if doc.get(k) != v:
                bad.append(f"{bundle}: pano_set.json {k} does not re-count")
    if bad:
        print("CHECK-COMMITTED FAIL: " + ", ".join(bad))
        return 1
    j = summary[JUNEAU]["panos"]
    with open(os.path.join(REPO, "benchmark", "juneau", "records.jsonl"), encoding="utf-8") as f:
        bench = [json.loads(l)["pano"]["panorama_id"] for l in f if l.strip()]
    draw = {"recall285": [p for b, p in committed if b == JUNEAU and "recall285" in j[p]["strata"]],
            "benchmark": [p for p in bench if p in j and "benchmark" in j[p]["strata"]]}
    order = leg_order({JUNEAU: j, BEND: summary[BEND]["panos"]}, draw)
    if order != committed:
        first = next((i for i, (a, b) in enumerate(zip(order, committed)) if a != b),
                     min(len(order), len(committed)))
        bad.append(f"pano_order.json differs from the seeded derivation at entry {first}")
    n_gt = sum(1 for b, p in order if b == JUNEAU and any(s in GT_STRATA for s in j[p]["strata"]))
    chunks = chunk_list(order)
    bad += compare_derived(summary, order_document(order, chunks, n_gt), chunks)
    print("CHECK-COMMITTED " + ("FAIL: " + ", ".join(bad) if bad else "PASS"))
    return 1 if bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scratch",
                    help="The crosswalk working store (recall285/, crosswalk274-confirm/, s5-mine/).")
    ap.add_argument("--panos-root",
                    help="A benchmark/ directory holding juneau/panos and bend/panos.")
    ap.add_argument("--train-root", action="append", default=None,
                    help="NAME=DIR of a crosswalk model's train/val/test image dirs; repeatable. "
                         "Default: s4 and s5 under --scratch.")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true",
                      help="Rebuild in memory and compare with the committed files; write nothing.")
    mode.add_argument("--check-committed", action="store_true",
                      help="Without the sources: check the committed pano sets, records, "
                           "order and chunk lists against an independent derivation. Runs in CI.")
    args = ap.parse_args(argv)
    if args.check_committed:
        return check_committed()
    if not (args.scratch and args.panos_root):
        ap.error("--scratch and --panos-root are required except with --check-committed")
    if args.train_root is None:
        args.train_root = [f"s4={os.path.join(args.scratch, 'crosswalk274-root_v4')}",
                           f"s5={os.path.join(args.scratch, 'crosswalk274-root_v5')}"]
    if args.check:
        return check(args)
    summary, order_doc, chunks = build(args)
    for bundle, doc in summary.items():
        print(f"{bundle}: {doc['n_panos']} panos, strata {doc['strata_counts']}, "
              f"overlaps {doc['strata_overlaps']}, model data {doc['crosswalk_model_data_counts']}")
    print(f"order: {len(order_doc['order'])} panos in {len(chunks)} chunks; "
          f"ground-truth-bearing Juneau panos first: {order_doc['ground_truth_bearing_juneau']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
