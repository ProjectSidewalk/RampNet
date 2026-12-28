"""Count what Stage 1 label version 2's edge rule would do to the published 1.0 labels (#130).

Result (analysis_out/stage1_label_v2_count.json), dataset revision ee882e3f:

  6,312 label pairs face each other across the seam less than 15 px apart
  6,188 of 849,904 labels (.73%) would be dropped, on 6,172 of 214,385 panoramas

The rule keeps the first of two such labels, and the generator writes the strongest first. This count
takes the stored order to be that order, which nobody has checked on the published files. Read
backwards, the rule drops 6,272. Nothing is written to the dataset, and nothing was regenerated:
version 2's other repairs would move the points themselves.

Reads only the label column from the Hugging Face parquet files (network, a few MB, no images).

    python scripts/analysis/stage1_label_v2_count.py
"""
import argparse
import json
import pathlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

from rampnet.geometry import dist_sq, merge_seam_duplicates
from rampnet.stage1_labels import MATCH_GRID, SEAM_MERGE_PX

OUT = pathlib.Path(__file__).resolve().parents[2] / "analysis_out" / "stage1_label_v2_count.json"
REPO = "projectsidewalk/rampnet-dataset"
REVISION = "ee882e3f3c779dc13182f307bca616e50d9b8c5c"
COLUMN = "curb_ramp_points_normalized"
LIMIT_SQ = SEAM_MERGE_PX ** 2


def count_photo(points):
    """Counts for one panorama's normalized (x, y) labels, in stored order."""
    kept = merge_seam_duplicates(points, LIMIT_SQ, *MATCH_GRID)
    pairs = sum(abs(a[0] - b[0]) > .5 and dist_sq(*a, *b, *MATCH_GRID, wrap_x=True) < LIMIT_SQ
                for i, a in enumerate(points) for b in points[:i])
    backwards = merge_seam_duplicates(points[::-1], LIMIT_SQ, *MATCH_GRID)
    return Counter(panoramas=1, labels=len(points), pairs_under_limit=pairs,
                   labels_dropped=len(points) - len(kept),
                   panoramas_changed=len(kept) < len(points),
                   labels_dropped_in_reverse_order=len(points) - len(backwards))


def count_file(path):
    total = Counter()
    with HfFileSystem().open(f"datasets/{REPO}@{REVISION}/{path}", block_size=2**16,
                             cache_type="none") as f:
        parquet = pq.ParquetFile(f)
        meta = parquet.metadata
        for g in range(meta.num_row_groups):
            for c in range(meta.num_columns):
                column = meta.row_group(g).column(c)
                if column.path_in_schema.startswith(COLUMN):
                    total["label_column_bytes"] += column.total_compressed_size
        for points in parquet.read(columns=[COLUMN]).column(0).to_pylist():
            total += count_photo([(float(x), float(y)) for x, y in points or []])
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json-out", default=str(OUT))
    args = ap.parse_args()
    files = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset", revision=REVISION)
                   if f.endswith(".parquet"))
    with ThreadPoolExecutor(16) as pool:
        total = sum(pool.map(count_file, files), Counter())
    out = {"repo": REPO, "revision": REVISION, "files": len(files), "limit_px": SEAM_MERGE_PX, **total}
    with open(args.json_out, "w", newline="") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
