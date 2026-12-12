"""Arm B held-out check: a seeded draw of Rio Linda panos NOT used as arm B training negatives, fetched at
4096x2048 for flat inference (score_274.slurm BPRIME=1). Same rig and mostly the same sequences as training,
so it measures "does the model stop firing on this rig", not cross-rig generalization.

Run on klone from a labeler checkout (PYTHONPATH=., .env present):
    python fetch_rio_eval.py <results.jsonl> <armB_manifest.json> <out_dir> <ids.txt> [n=400]
"""
import json, os, random, sys
from dotenv import load_dotenv
load_dotenv(".env")
from PIL import Image
from sources import mapillary as M

res_path, man_path, out, ids_path = sys.argv[1:5]
n = int(sys.argv[5]) if len(sys.argv) > 5 else 400
train = {p["pano_id"] for p in json.load(open(man_path))["panos"]}
pids = sorted({json.loads(l)["pano"]["panorama_id"] for l in open(res_path)} - train)
draw = random.Random(20261213).sample(pids, min(len(pids), n + 60))   # spare draws cover fetch failures
os.makedirs(out, exist_ok=True)
got = []
for pid in draw:
    if len(got) >= n:
        break
    f = f"{out}/{pid}.jpg"
    if not os.path.exists(f):
        r = M.fetch_pano(pid, 0, 0)
        img = r.get("image") if isinstance(r, dict) else None
        if img is None:
            print("fail", pid, r.get("reason") if isinstance(r, dict) else r, flush=True)
            continue
        img = img.convert("RGB")
        if img.size != (4096, 2048):
            img = img.resize((4096, 2048), Image.BILINEAR)
        img.save(f, quality=95)
    got.append(f"{pid}.jpg")
open(ids_path, "w").write("\n".join(sorted(got)) + "\n")
print("fetched", len(got), "of", len(pids), "eligible", flush=True)
