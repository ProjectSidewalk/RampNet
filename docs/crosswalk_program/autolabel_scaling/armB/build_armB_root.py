"""Arm B: build root_v4rB = root_v4r + capped sequence-physics rig negatives (S8 merged plan, arm B).

Inputs: the miner CSVs (mine_rig_static.py), Jon's verdicts (armB_rig_spots_verdicts.json, 12-11) with two
overrides from the sanity check (spot 13 Hopen111 x0.98 -> drop: crosshair on the hood/road line; Juneau
kinneyeng -> excluded: Juneau is the test region). For every kept spot's candidate pano: fetch the 4096x2048
image, run the Vistas paint check (Mask2Former, pinned revision) on a crop around each negative point, and
drop a point whose disc (radius 30/1024 of the width, the training negative's disc) holds >= PAINT_FRAC
lane-marking pixels. At most PER_SEQ panos per sequence, then a seeded cap of TOTAL panos. Writes sparse
JSONs (no positives, supervision.negative_points) into DST/train beside hardlinks of the source root.

Run on klone from a labeler checkout (PYTHONPATH=., .env with the Mapillary token present; never printed):
    python build_armB_root.py <src_root> <dst_root> <verdicts.json> <manifest.json> <csv>...
"""
import collections, csv, json, os, random, shutil, subprocess, sys
import numpy as np
from dotenv import load_dotenv
load_dotenv(".env")
from PIL import Image
from sources import mapillary as M

SRC, DST, VERD, MAN, CSVS = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
SEED, PER_SEQ, OVERSAMPLE, TOTAL, PAINT_FRAC = 20261212, 2, 5, 124, 0.01
OVERRIDE_DROP = {"evansdale|GoPro Max|Hopen111|0.98|0.58"}
EXCLUDE_RUNS = {"juneau_crosswalk", "juneau_expansion_crosswalk"}
CITY = {"rio_linda": "rio-linda-ca", "evansdale": "evansdale-ia"}
VISTAS = ("facebook/mask2former-swin-large-mapillary-vistas-semantic", "4772b6bf101d91f2534c106dc524d906aeb3c68a")
PAINT = {"Lane Marking - Crosswalk", "Lane Marking - General"}

verd = json.load(open(VERD))["verdicts"]
keep = {k for k, v in verd.items() if v == "keep"} - OVERRIDE_DROP
keep = {k for k in keep if k.split("|")[0] not in EXCLUDE_RUNS}
print("kept spots:", sorted(keep), flush=True)

by_pano = collections.defaultdict(list)          # pano -> kept candidate rows (several spots can share a pano)
for f in CSVS:
    run = os.path.basename(f).split(".")[0]
    if run in EXCLUDE_RUNS:
        continue
    for r in csv.DictReader(open(f)):
        k = "|".join([run, r["rig"], str(round(round(float(r["x"]) / 0.02) * 0.02, 2)),
                      str(round(round(float(r["y"]) / 0.02) * 0.02, 2))])
        if k in keep:
            r["run"], r["spot"] = run, k
            by_pano[r["pano_id"]].append(r)
by_seq = collections.defaultdict(list)
for pid, rows in by_pano.items():
    by_seq[rows[0]["sequence_id"]].append(pid)
rng = random.Random(SEED)
order = {s: rng.sample(sorted(p), len(p)) for s, p in sorted(by_seq.items())}
print(f"{sum(map(len, by_pano.values()))} candidates on {len(by_pano)} panos in {len(by_seq)} sequences", flush=True)

import torch
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
proc = AutoImageProcessor.from_pretrained(VISTAS[0], revision=VISTAS[1])
model = Mask2FormerForUniversalSegmentation.from_pretrained(VISTAS[0], revision=VISTAS[1]).cuda().eval()
paint_ids = [i for i, n in model.config.id2label.items() if n in PAINT]
assert len(paint_ids) == 2, model.config.id2label

def paint_frac(img, x, y):
    """Lane-marking share inside the negative disc, from a 768x768 crop (horizontal wrap) at native res."""
    W, H = img.size; a = np.asarray(img)
    cx, cy, half, rad = int(x * W), int(y * H), 384, 30 / 1024 * W
    a = np.roll(a, W // 2 - cx, axis=1)            # point to the centre column: no seam cut
    y0 = min(max(cy - half, 0), H - 2 * half)
    crop = a[y0:y0 + 2 * half, W // 2 - half:W // 2 + half]
    with torch.no_grad():
        out = model(**{k: v.cuda() for k, v in proc(images=Image.fromarray(crop), return_tensors="pt").items()})
    seg = proc.post_process_semantic_segmentation(out, target_sizes=[crop.shape[:2]])[0].cpu().numpy()
    yy, xx = np.mgrid[0:2 * half, 0:2 * half]
    disc = (xx - half) ** 2 + (yy - (cy - y0)) ** 2 <= rad ** 2
    return float(np.isin(seg[disc], paint_ids).mean())

os.makedirs(DST, exist_ok=True)
if not os.path.isdir(f"{DST}/train"):
    subprocess.run(["cp", "-al", f"{SRC}/train", f"{SRC}/val", f"{SRC}/test", DST], check=True)
chosen, log = [], []
for seq, pids in order.items():
    got = 0
    for pid in pids[:OVERSAMPLE]:
        if got >= PER_SEQ:
            break
        if os.path.exists(f"{SRC}/train/{pid}.json"):
            raise SystemExit(f"{pid} already in the source root")
        res = M.fetch_pano(pid, 0, 0)
        img = res.get("image") if isinstance(res, dict) else None
        if img is None:
            log.append({"pano_id": pid, "status": "fetch_failed", "reason": str(res.get("reason") if isinstance(res, dict) else res)})
            continue
        img = img.convert("RGB")
        if img.size != (4096, 2048):
            img = img.resize((4096, 2048), Image.BILINEAR)
        pts = []
        for r in by_pano[pid]:
            x, y = float(r["x"]), float(r["y"])
            fr = paint_frac(img, x, y)
            log.append({"pano_id": pid, "spot": r["spot"], "x": x, "y": y, "paint_frac": round(fr, 4),
                        "status": "ok" if fr < PAINT_FRAC else "paint"})
            if fr < PAINT_FRAC and all(abs(x - p[0]) > 0.005 or abs(y - p[1]) > 0.005 for p in pts):
                pts.append([round(x, 4), round(y, 4)])
        if not pts:
            continue
        pano, run = res["pano"], by_pano[pid][0]["run"]
        chosen.append((seq, pid, img, pts, pano, run))
        got += 1
    print(f"seq {seq}: {got} panos", flush=True)

rng.shuffle(chosen)
chosen = sorted(chosen[:TOTAL], key=lambda c: c[1])
for seq, pid, img, pts, pano, run in chosen:
    img.save(f"{DST}/train/{pid}.jpg", quality=95)
    json.dump({"pano_id": pid, "curb_ramp_points_normalized": [], "pano_coord": [pano["lat"], pano["lng"]],
               "capture_date": pano["capture_date"],
               "supervision": {"city": CITY[run], "label_type": "Crosswalk", "sources": ["armB_rig_static"],
                               "point_ids": [], "mode": "sparse", "ignore_points": [], "negative_points": pts,
                               "negative_ids": [f"rig:{pid}:{x:.3f}:{y:.3f}" for x, y in pts]}},
              open(f"{DST}/train/{pid}.json", "w"))
summary = {"seed": SEED, "per_seq": PER_SEQ, "total_cap": TOTAL, "paint_frac": PAINT_FRAC, "vistas": VISTAS,
           "kept_spots": sorted(keep), "n_panos": len(chosen), "n_points": sum(len(c[3]) for c in chosen),
           "per_run": collections.Counter(c[5] for c in chosen),
           "n_paint_dropped": sum(1 for l in log if l.get("status") == "paint"),
           "n_fetch_failed": sum(1 for l in log if l.get("status") == "fetch_failed"),
           "panos": [{"pano_id": c[1], "sequence_id": c[0], "run": c[5], "points": c[3]} for c in chosen], "log": log}
json.dump(summary, open(MAN, "w"), indent=1)
print({k: summary[k] for k in ("n_panos", "n_points", "per_run", "n_paint_dropped", "n_fetch_failed")}, flush=True)
