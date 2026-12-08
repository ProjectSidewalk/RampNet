"""The figure for docs/vlm_prompt_276_neon.md, from ``analysis_out/prompt_opt_276/neon_results.json``
alone: no cache, no network, no model. ``prompt_276_neon.py`` regenerates that JSON.

``neon_runs.png``, two panels over the complete runs of each split:

1. F1 (raw output) per run for each arm: Neon in blue (zs hollow, r1 filled); #288's three
   Argon runs on the same panos in grey, drawn only when the JSON carries them.
2. r1 minus zs per Neon run with its paired pano-bootstrap 95% interval; the shaded band is
   the floor (the larger same-arm range across runs) when there are at least two runs.

Arm is carried by marker fill and model by colour (blue, or grey for the reference), so the
figure reads without colour. Every plotted number is also in ``neon_results.md``.

Usage::

    python scripts/analysis/prompt_276_neon_figures.py           # writes docs/figures/prompt_276/
    python scripts/analysis/prompt_276_neon_figures.py --out-dir /tmp/f
"""
import argparse
import json
import os

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RESULTS = os.path.join(REPO, "analysis_out", "prompt_opt_276", "neon_results.json")
FIG_DIR = os.path.join(REPO, "docs", "figures", "prompt_276")
NEON = "#2a78d6"
ARGON_GREY = "#898781"
INK = "#0b0b0b"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
SURFACE = "#fcfcfb"


def plot(res, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in res["per_run"] if r["complete"]]
    splits = sorted({r["split"] for r in rows})
    fig, axes = plt.subplots(len(splits), 2, figsize=(9, 3.2 * max(1, len(splits))),
                             squeeze=False, facecolor=SURFACE)
    for i, s in enumerate(splits):
        mine = [r for r in rows if r["split"] == s]
        ax, bx = axes[i]
        for ax_ in (ax, bx):
            ax_.set_facecolor(SURFACE)
            ax_.grid(axis="y", color=GRID, lw=0.8)
            for side in ("top", "right"):
                ax_.spines[side].set_visible(False)
        xs = [int(r["run"]) for r in mine]
        ax.plot(xs, [r["f1"]["zs"] for r in mine], "o", mfc="none", mec=NEON, mew=1.6, ms=8,
                label="Neon zs")
        ax.plot(xs, [r["f1"]["r1"] for r in mine], "o", color=NEON, ms=8, label="Neon r1")
        argon = [a for a in (res.get("argon_same_panos") or []) if a["split"] == s
                 and mine[0]["run"] in a["neon_runs"]]
        if argon:
            ax_x = [0.0 + 0.15 * (k - 1) for k in range(len(argon))]
            ax.plot(ax_x, [a["f1"]["zs"] for a in argon], "s", mfc="none", mec=ARGON_GREY,
                    mew=1.4, ms=7, label="Argon zs (#288 runs)")
            ax.plot(ax_x, [a["f1"]["r1"] for a in argon], "s", color=ARGON_GREY, ms=7,
                    label="Argon r1 (#288 runs)")
        ax.set_xticks(([0] if argon else []) + xs)
        ax.set_xticklabels((["Argon"] if argon else []) + ["Neon run %d" % x for x in xs])
        ax.set_ylabel("F1, raw output", color=INK)
        ax.set_title(f"{s}: F1 by arm and run", color=INK, fontsize=10)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        bx.axhline(0, color=BASELINE, lw=1)
        floor = res["primary"]["floor"]
        if floor is not None and s in res["primary"]["splits"]:
            bx.axhspan(-floor, floor, color=GRID, alpha=0.7, lw=0, label="floor (same-arm range)")
        for r in mine:
            x = int(r["run"])
            bx.errorbar([x], [r["delta"]], yerr=[[r["delta"] - r["ci95"][0]], [r["ci95"][1] - r["delta"]]],
                        fmt="o", color=NEON, capsize=4, ms=7)
        bx.set_xticks(xs)
        bx.set_xticklabels(["run %d" % x for x in xs])
        bx.set_ylabel("r1 minus zs (F1)", color=INK)
        bx.set_title(f"{s}: difference with 95% interval", color=INK, fontsize=10)
        if floor is not None:
            bx.legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("#276 on Gemini 4 Neon: reading = %s" % res["primary"]["reading"], color=INK)
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "neon_runs.png")
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    print("wrote", os.path.relpath(path, REPO))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", default=FIG_DIR)
    args = ap.parse_args(argv)
    with open(RESULTS, encoding="utf-8") as f:
        plot(json.load(f), args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
