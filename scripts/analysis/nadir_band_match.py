"""Measure a burned-in nadir patch that is identical across a bundle's panos.

Some producers stamp the same opaque graphic over the nadir of every pano (Rio Linda's
Mapillary panos carry a coloured logo patch). Unlike bayonne's white band
(``bayonne_159.py band``), the patch is not one colour, so this finds it by what makes it
a patch: its pixels are the same in every pano while the imagery is not.

For pano i and every other pano j, a row "matches" when the mean absolute RGB difference
between the two is under ``--tol``. The band top for i is the topmost row from which every
row down to the bottom matches j, minimised over all j. A mount that places the patch
higher (Rio Linda has two) still finds its own match, as long as two panos share it.

Limits (review 1 of #309; none warns): a mount with only one pano has no partner of its own,
so it can take the other mount's top (where the patches' bottom rows agree) or ``None``; imagery that
happens to match above the patch, or a patch that starts above ``first_row``, reads as
``first_row`` (y 0.586 at the defaults); and taking the minimum over every other pano biases
a top upward. ``--tol`` is the only knob on the command line. Treat tops as +-0.01.

Writes ``benchmark/<split>/nadir_band.json`` in the format ``gt_gallery.py`` reads.

Usage::

    python scripts/analysis/nadir_band_match.py rio_linda \
        --label "burned-in nadir logo patch (producer's)"
"""
import argparse
import json
import os

import numpy as np
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def band_tops(panos_dir, width=1024, height=512, first_row=300, tol=4.0):
    """Return ``{pano_id: band_top_y}`` (normalised) for every ``<id>.jpg`` in ``panos_dir``."""
    files = sorted(f for f in os.listdir(panos_dir) if f.endswith(".jpg"))
    stack = np.stack([
        np.asarray(Image.open(os.path.join(panos_dir, f)).convert("RGB")
                   .resize((width, height), Image.BILINEAR), dtype=np.float32)[first_row:]
        for f in files])
    tops = {}
    for i, f in enumerate(files):
        diff = np.abs(stack - stack[i]).mean(axis=(2, 3))  # (n_panos, rows)
        best = None
        for j in range(len(files)):
            if j == i:
                continue
            ok = diff[j] < tol
            if not ok[-1]:
                continue
            k = len(ok) - 1
            while k > 0 and ok[k - 1]:
                k -= 1
            best = k if best is None else min(best, k)
        tops[f[:-4]] = None if best is None else (best + first_row) / height
    return tops


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("split")
    p.add_argument("--panos-root", default=REPO,
                   help="Checkout holding benchmark/<split>/panos (git-ignored, so in a "
                        "worktree it may live in the main checkout).")
    p.add_argument("--label", default=None, help="What the overlay is, shown by the gallery.")
    p.add_argument("--caveat", default=None, help="Free-text note stored in the file.")
    p.add_argument("--tol", type=float, default=4.0)
    args = p.parse_args(argv)

    bundle = os.path.join(REPO, "benchmark", args.split)
    tops = band_tops(os.path.join(args.panos_root, "benchmark", args.split, "panos"),
                     tol=args.tol)
    credit = {}
    with open(os.path.join(bundle, "records.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            pano = json.loads(line)["pano"]
            credit[pano["panorama_id"]] = pano.get("copyright")
    missing = set(tops) - set(credit)
    if missing:
        raise SystemExit(f"panos not in records.jsonl: {sorted(missing)[:5]}")

    panos = {}
    for pid, y in sorted(tops.items()):
        entry = {"band_top_y": None if y is None else round(y, 4),
                 "copyright": credit[pid], "method": "auto"}
        if args.label and y is not None:
            entry["label"] = args.label
        panos[pid] = entry
    vals = np.array([y for y in tops.values() if y is not None])
    out = {
        "band_top_y_max": round(float(vals.max()), 4),
        "band_top_y_median": round(float(np.median(vals)), 4),
        "band_top_y_min": round(float(vals.min()), 4),
        "method": {
            "downsample": "1024x512 bilinear, rows from 300 down",
            "row_match": f"mean abs RGB difference < {args.tol} against another pano",
            "band_top": "topmost row from which every row to the bottom matches, "
                        "minimised over all other panos",
            "script": "scripts/analysis/nadir_band_match.py",
        },
        "n_measured_by_hand": 0,
        "n_with_band": int(len(vals)),
        "n_without_band": int(sum(y is None for y in tops.values())),
        "panos": panos,
    }
    if args.caveat:
        out["caveat"] = args.caveat
    path = os.path.join(bundle, "nadir_band.json")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print(f"{args.split}: {out['n_with_band']} panos with a band, "
          f"top y {out['band_top_y_min']}..{out['band_top_y_max']} "
          f"(median {out['band_top_y_median']}) -> {path}")


if __name__ == "__main__":
    main()
