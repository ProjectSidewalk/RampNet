# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Research code for the RampNet paper (ICCV'25 workshop): a two-stage pipeline that (1) auto-generates a large curb ramp detection dataset by translating open government curb-ramp GPS locations into pixel coordinates on Google Street View panoramas, and (2) trains a curb ramp detection model on that dataset. Published artifacts: `projectsidewalk/rampnet-dataset` and `projectsidewalk/rampnet-model` on Hugging Face.

## CRITICAL: never delete a directory tree on Windows without listing its junctions first

`git worktree remove --force`, `rm -rf` and `Remove-Item -Recurse` **follow NTFS junctions and
delete the target's contents**. On 2026-11-11 this emptied 14 `benchmark/<split>/panos` folders
(2,339 panoramas, 15.4 GB) in the main checkout. The pixels are git-ignored, so git could not
restore them, and the reviewed `laurens_gsv` bytes are gone for good
(`benchmark/laurens_gsv/IMAGERY_NOTE.md`).

- **Do not junction or symlink data into a worktree.** Pass absolute paths (`--panos-root`,
  `--cache-dir`, `--bundle`), or run from the main checkout.
- **Before removing any worktree or directory**, run `cmd /c "dir /AL /S /B <path>"`. `rmdir`
  every link it lists (that removes the link, not the target), run it again until it prints
  nothing, and only then remove the tree. Count the files in each former target before and
  after.
- **Git-ignored data that cannot be regenerated needs a second copy before any cleanup:**
  `benchmark/*/panos`, `.model_cache*`, `analysis_out/usage_log.jsonl`.

## Record scientific progress in GitHub, as it happens

**This is a research repo, and the notes are part of the result.** Every experiment, negative result, caveat, and methodological decision gets written into GitHub — a committed doc, a PR body, or an issue comment — *at the time it is produced*, not batched up at the end. The paper is written from these notes; a finding nobody can find later did not happen.

**Why this is a standing rule and not a preference:** **uncommitted** results are one cleanup away from gone. Scratch worktrees under `%TEMP%` get removed when the session that owned them ends, and a removed worktree is also deregistered from `.git/worktrees` — so anything not committed at that moment is unrecoverable, and `git` cannot even tell you it existed. (Committed-and-pushed work in such a worktree is perfectly safe; the branch outlives the directory. Before concluding a branch is gone, check `git ls-remote --heads origin <branch>` — a missing local worktree proves nothing.)

In practice:

- **Commit and push early.** A WIP commit on a branch is free. Never let hours of analysis sit uncommitted, and never leave the *only* copy of uncommitted work in a directory something else controls.
- **Findings go in `docs/*.md`, committed**, with numbers reproducible from a committed script plus the committed bundles / `.model_cache`. If a number can't be re-derived from the repo, say where it came from (which split, which script, which run date).
- **Run status and in-flight experiments go in issue comments** as they happen — what was submitted, where, and what it's expected to show. A run whose result you are waiting on should be discoverable by someone who isn't you.
- **Negative results are results.** "We tried X and it didn't work" is the most commonly lost and among the most valuable — it's why nobody re-proposes it. See `scripts/analysis/peak_nms_check.py` (#62) for the shape: the answer was "no", and the script that proves it is committed.
- **Gaps are content.** If a split, model, or analysis was *not* run, say so explicitly and say why. An omission is indistinguishable from a withheld result — that ambiguity is exactly what the coverage matrix in `docs/model_comparison.md` exists to remove.
- **Caveats travel with the numbers**, in the same document, not in a separate "limitations" note nobody reads alongside the table.

## Every experiment must be replicable by someone else, from a clean clone

**This is not a nice-to-have and it is not "later".** The test for whether an experiment is
finished: *could a new student clone this repo, follow written instructions, obtain every input,
re-run it, and get our numbers?* If the answer is no, the experiment is not done — it is a result
that happens to live on one machine.

Before an experiment counts as complete:

- **The script is committed and configured from CLI args or committed constants** — never from
  edits made during a session. A number produced by a script that no longer exists in that form is
  not reproducible, it is a memory.
- **Every input is retrievable by someone else**: committed in the repo, or published to Hugging
  Face with the exact identifier written down. `.model_cache/`, `benchmark/*/panos/`, `~/Downloads`
  and "it's on the lab box" are **local conveniences, not inputs**. If an input cannot be published
  (size, licence), say so **explicitly, in the doc, next to the number**, and name what would
  unblock it.
- **Human judgments are committed per-rater**, and the **rubric they were made under travels in the
  same file**. A verdict whose scheme is unknown cannot be reused, compared, or trusted — and a
  rubric that changed mid-pass silently averages two definitions into one rate.
- **Derived artifacts carry a content hash**, so a regenerated copy can be *proven* identical
  rather than assumed to be. Regeneration that silently drifts is worse than no regeneration.
- **The run instructions live in the repo**, as exact commands in order, not in a chat log or a PR
  comment. Someone who was not in the room is the audience.
- **Deliberate omissions are content.** "Requires the native-res panos from HF #21, not yet
  published" belongs beside the result, not in someone's head. An unstated gap is indistinguishable
  from a hidden one.

When a task involves human raters, assume from the start that **a second rater will repeat it and
the two will be compared** — per-rater files, a stable item list, and an agreement script, not a
single blob that has to be reverse-engineered later.

## Record what every experiment cost — time *and* money — as it runs

**Any experiment on a non-free model or non-free compute records both its wall-clock time and
its spend, at the time it runs.** A paper reports cost alongside accuracy, and neither number
survives being left for later: a re-run reads the detection cache, makes no calls, and returns
in seconds, so it reproduces neither the token counts nor the runtime.

- **Paid APIs.** `compare.py` appends one row per leg to `analysis_out/usage_log.jsonl`
  (committed): tokens, dollars, wall-clock, seconds-per-panorama, the rig, and the build that
  actually served it. `--usage-log none` requires `--allow-unrecorded-spend`. Prices live in
  `scripts/model_comparison/pricing.py` and are **verified-only** — each rate carries the date
  it was checked and, for compute, the page it came from, never memory.
- **Free models still cost time.** OWLv2, Grounding DINO, Qwen, Molmo and the YOLO arms bill no
  tokens and burn real GPU-hours. They write the same row with `paid: false`, because "what did
  this cost" has two units and only one of them is dollars.
- **Cluster jobs.** `scripts/analysis/slurm_usage.py` scrapes `sacct` into
  `analysis_out/compute_log.jsonl` — elapsed, GPUs, GPU-hours, and dollars on the clusters that
  bill. Run it after a cluster run, not at the end of the project.
- **A ledger is not a commit, and it has to outlive the run.** Both default into the **main
  checkout**, never a scratch worktree: a worktree is deleted when its session ends, and that is
  exactly how one leg spent $70.41 and left no row (#139, #143). Committing the ledger is part
  of finishing the experiment.
- **A missing record is an emergency with a deadline.** Vertex telemetry retains ~6 weeks
  (`scripts/analysis/vertex_usage.py`) and `sacct` retention is finite too, so recover a missing
  number the day you notice it. Recovery is per-model per-day, so **per-split attribution is
  permanently gone** even after a successful pull — layer 3 rescues the total, never the
  breakdown.
- **A recovered number belongs in the ledger, and belongs marked.** Write it as a row with
  `kind: "recovered"` (`rampnet.ledger.RECOVERED`) carrying the billed total *minus what the
  surviving rows already account for*, so the ledger sums to the bill rather than double
  counting. Two rules follow and they pull opposite ways: **cost totals include it** — omitting
  #139's $70.41 under-reported the benchmark's Claude spend by ~200x when it was found (measured
  Claude rows in `analysis_out/usage_log.jsonl` totalled $0.34 on 2026-08-19; with the Laurens
  legs of 2026-09-04 they total $13.12 and the same omission would be ~5x) — but **reconciliation must
  never count it as logged**, because a recovered row was read off that same bill, so counting it
  that way compares the bill against itself and reports `ok` for the exact gap the check exists to
  find. `--reconcile` totals it in a separate column and subtracts it before the verdict, so a gap
  already found and written down reads as `ok (1 recovered)` and only the unexplained remainder is
  called out — a check that reports the same handled gap as an emergency every run is a check
  people stop reading. A recovered row carries no `bundle` and no `elapsed_s`; those were never in
  the telemetry.
- **Token counts and GPU-hours are the durable facts; dollars are estimates** and the billing
  console is authoritative. Estimate input tokens from geometry when you must (deterministic —
  it came within 0.02% for a 984-panorama leg); **never estimate output**, which is thinking
  plus box count and ran 62% high when tried. Both figures are from the #139 recovery, worked in
  the body of #146; they are not re-derived by any committed script.

## Environment & commands

- Conda env (Linux + CUDA 11.8; env file pins linux-64 packages — this does not run natively on Windows):
  ```bash
  conda env create -f environment.yml
  conda activate sidewalkcv2
  ```
- There is a pytest suite in `tests/` — run it with `pytest -q` (about 10 minutes locally, 8-9 on CI). It is CPU-only, needs no network, and reads only committed fixtures (`manual_labels/`, `benchmark/*/records.jsonl`, `benchmark/*/verdicts.json`), because models are built with `pretrained_backbone=False`. **Keep it that way**: a test that needs a GPU, a checkpoint, or a network call belongs behind a skip, not in the default run. `requirements-dev.txt` is the minimal dependency set for it, and `.github/workflows/tests.yml` runs it on Python 3.10 and 3.12 for every PR. CI installs CPU-only pip wheels, so a green run verifies the code, **not** that `environment.yml` still solves.
- **Run every analysis check together**: after merging any analysis PR, and after merging main into an analysis PR, run `python scripts/check_all.py --all`. Scripts pin each other's outputs, so two PRs that each pass their own `--check` can break each other once merged, and `--only` on the analysis you changed is not enough. `python scripts/check_all.py --touching <path> --list` shows every entry that pins a file. The fast, committed-inputs-only subset `--ci` runs in the `checks` CI job. The registry, what each entry proves and the known gaps are in `docs/replication.md` ("Running every check").
- There is no lint or formatting config, and no build step beyond `pip install -e .` for the `rampnet` package. Older scripts are configured by editing constants at the top of the file (e.g. `MODEL_CHECKPOINT_PATH`, `CONSIDER_MANUAL`); newer ones (`stage_two/evaluate.py`, most of `scripts/`) take CLI args instead — check the file before assuming.
- Every long-running script has a matching `.slurm` launcher (the paper's runs used a Slurm cluster; Stage 2 training used 16x L40s). Stage 2 training is DDP — locally it's launched via `torchrun` (see `stage_two/run_train.slurm`); single-process fallback works since `setup_distributed()` defaults to world_size 1.
- `download_dataset.py` (repo root) downloads the pre-generated Stage 1 dataset from Hugging Face into `./dataset/{train,val,test}` — the shortcut that skips all of Stage 1.

## Pipeline order (Stage 1 → Stage 2)

Stage 1 has two halves — the crop model, then dataset generation, which must run in this order:

1. **Crop model, round 1** (`stage_one/crop_model/ps_model/`): `data/download_data.py`, then `./splititup.sh dataset_1` to split, then `model/train.py` → `best_model.pth`. Trains on Project Sidewalk crops.
2. **Crop model, round 2** (`stage_one/crop_model/ps_and_manual_model/`): copy round-1 `best_model.pth` here **renamed to `ps_model.pth`**, put the manual crop dataset in `dataset_1/`, run `train.py` → `best_model.pth`. This final model is what dataset generation loads (hardcoded path in `dataset_generation/inference_isolator.py`).
3. **Dataset generation** (`stage_one/dataset_generation/`), in order: `combine_location_data.py` (→ `all_locations.csv`) → `generate_dataset_meta.py` (→ `dataset.jsonl`) → `generate_negative_panos.py` (→ `negativepanos.jsonl`) → manually merge into `finaldataset.jsonl` (paper used ~20% negatives) → `download_dataset.py` (fetches GSV tiles, runs the crop model to place points; → `../../dataset/`) → `split_dataset.py` (→ `dataset_split`, then delete `dataset` and rename). Requires city location/street geojson files in `location_data/` and `street_data/` (see README for sources). Set `CONSIDER_MANUAL = True` in `split_dataset.py` if the generated dataset will be evaluated against `manual_labels` — otherwise the random split leaks eval panos into train/val.
   `RAMPNET_STAGE1_LABELS=2` repairs three known label faults in steps 1 to 3 (`rampnet/stage1_labels.py`, `docs/seam.md` section 3). Off by default: version 1 made the published data and must stay byte-identical.
4. **Stage 1 evaluation**: `stage_one/dataset_evaluation/evaluate.py` compares generated labels against `manual_labels/`.
5. **Stage 2** (`stage_two/`): `train.py` (1 epoch default, saves `best_model.pth`), `evaluate.py` (prints metrics and writes PR curves to `evaluation_results/`), `demo.py`. Toggle `EVALUATE_ON_MANUAL_DATASET` in `evaluate.py` to pick the benchmark; **delete `evaluate_cache/` whenever you change eval settings** — stale caches silently corrupt results. Note `evaluation_results/` is committed from past runs, so its presence doesn't mean an eval succeeded.

## Architecture notes

- **One model architecture, now consolidated in `rampnet/model.py`**: `KeypointModel` — a timm `convnextv2_base.fcmae_ft_in22k_in1k_384` backbone with a small conv + bilinear-upsample head producing a single-channel keypoint heatmap. It is **defined once** in `rampnet/model.py` and imported everywhere else (`stage_two/{train,evaluate,demo}.py`, `stage_one/crop_model/*/train.py`, `ps_and_manual_model/evaluate.py`, `dataset_generation/inference_isolator.py`, `scripts/export_hf_model.py`). The crop-vs-pano difference is a **constructor argument**, not a copy: `heatmap_size`, with named constants `CROP_INPUT_SIZE`/`CROP_HEATMAP_SIZE` (1024×352 input → 256×88 heatmap) and `PANO_INPUT_SIZE`/`PANO_HEATMAP_SIZE` (2048×4096 input → 512×1024 heatmap). A change to the architecture only needs to touch `rampnet/model.py` — **except** the HF package's `scripts/hf_package/modeling_rampnet.py`, a verbatim copy synced from `rampnet/model.py` by the exporter, which must be kept in step or published-model checkpoints won't load. (Historical note: this class used to be copy-pasted across ~7 files; it was consolidated, so older "propagate to all copies" guidance no longer applies.)
- **Labels are points, not boxes**: JSON metadata alongside each pano jpg holds normalized (x, y) curb ramp coordinates; training targets are Gaussian heatmaps (sigma 10 on 512×1024). Detections are extracted from predicted heatmaps with `skimage.feature.peak_local_max` (min_distance=10, threshold 0.5). Evaluation matches predictions to ground truth within a normalized radius (0.022 for panos).
- **Dataset layout on disk**: `dataset/{train,val,test}/<pano_id>.jpg` + `<pano_id>.json`. `manual_labels/*.txt` are YOLO-format (`class cx cy w h`, normalized) gold-standard labels for 1,000 panos; the images themselves live in the HF dataset, not this repo.
- `stage_one/dataset_generation/search_panos.py` and the tile-fetching code in its `download_dataset.py` talk directly to unofficial Google Street View endpoints (tile server + `streetlevel`-style search), so they're network-heavy and can break if Google changes the API.
