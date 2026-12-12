# Crosswalk detector program: the map (START HERE)

Written 2026-12-11 by Claude Opus 5.5 (claude-opus-5-5) because Jon asked that none of this be forgotten. Every
crosswalk session should read this first and update it when something changes. Goal (Jon): "the best crosswalk
detector ever", with as little of Jon's rating time as possible.

## Where things stand (2026-12-11)

- **Detector of record: `crosswalk_s4`** (checkpoint sha `ebad379b5f7c`, threshold 0.23, range gate 5.625 deg, rig
  mask 49 deg). Not on HF. Seattle GSV test F1 0.83 (P 0.80-0.83, R 0.84-0.85); RampNet curb ramps are about 0.93.
- **Mapillary is the gap.** Juneau recall 63/110 (0.57; seeds 59-77); Juneau precision as sent 0.72 [0.65, 0.79]
  (Jon's votes, 11-17). Paint gate `crosswalk_gate_v1` (Vistas Mask2Former) makes gated precision Teaneck 66/66,
  St. Louis 27/27, but drops many real ones (Petersburg 26.7% of sendable; Des Moines keeps only 0.436).
- **Count pages (Jon-drawn crosswalk lines from aerials, model-independent GT):** St. Louis, Richmond (20 cards, 71
  crosswalks), Petersburg (25 cards, 52). FROZEN covers 80% / 75%. Reusable to score any model automatically.
- **Rig artifacts:** Rio Linda's Labpano Pilot One (`marker_geo1`): 7,411 of 12,595 sendable crosswalk detections
  (59%) are static in the image (sequence physics, 2026-12-11). Evansdale Hopen111 GoPro: hood glare.

## Training history: what each round taught (do not repeat)

| Round | Change | Result |
|---|---|---|
| s1/s2 | crowd-label root, v2 labels | s1 stays; s2 P 0.975 but R 0.81 |
| s3 | 166 Jon-rated hard negatives | Seattle look-alikes 13.3 -> 5.0 /100 panos: negatives work |
| s4 | brick positives + 124 Laurens car-top negatives | Laurens look-alikes 41.2 -> 11.2: rig-specific negatives work. **Adopted.** |
| s5 | 164 Juneau positives, 53 negatives | +49% Juneau crosswalks found, look-alikes flat: positives buy recall, not precision |
| s6 | 3,040 OSM auto positives (sparse) | Juneau recall +0.115 but guard 6 false alarms 6.7 -> 112; **at matched false alarms s6 finds 18-36 FEWER marks than s4** (12-11): no threshold rescues it |
| s7 | positive-unlabeled whole-frame background | stopped: leaked 15 of 121 (12.4%) of Jon's missed crosswalks |
| arm A (12-11) | root_v4 + `--yaw-shift`, 3 seeds | Seattle test F1 0.841 / 0.840 / 0.838 vs s4 0.830 / 0.840 / 0.834 (flat); Juneau marks at matched rig-masked false alarms **-5 / -6 / +0** vs paired s4 seed; all-region false alarms on empties 29 -> 4-6 (it stops learning fixed image positions, but the rig mask already removed those). **Not adopted** (12-11). Code kept on branch `crosswalk-yaw-shift` for combination with arm B. |
| arm B (12-11/12) | root_v4rB = root_v4r + 101 rig-static negative panos (102 points; Rio Linda 99, Evansdale Hopen111 2; Jon's sheet + 2 overrides; <=2 panos/sequence; Vistas paint check dropped 60 of 162 points). 3 seeds | Seattle test F1 at 0.23: 0.848 / 0.827 / 0.838 vs s4 0.830 / 0.830 / 0.834 (flat to slightly up). Juneau marks at matched rig-masked false alarms **+13 / +13 / +0** vs paired s4 seed (76/72/77 of 110; in-sample threshold, diagnostic). Rio Linda held-out 400 panos (same rig, not in training), roof-rack-zone dets: s4 208/57/103 panos -> arm B 1/0/0 at 0.23; elsewhere 42/24/33 -> 29/43/21 panos (not silent). **Promising; adoption test pending** (`s6_fa_matched/armb_fa_match.json`, `armB/rio_score.py`). |
| s8 | Juneau in training, held-out slice, Jon-verified negatives | pre-registered 11-17, NOT run; merged plan below |

## Plans and decisions (2026-12-11)

- `sal-scratch-keep/autolabel_scaling/PROPOSAL.md` (drafts 1-3 + section 8): scaling training without Jon's oversight,
  RampNet's recipe (`RampNetPaper.md`: 214,376 auto panos from NYC/Portland/Bend inventories, fully labelled within
  35 m, 20% null panos, inventories rated for location precision, learned crop localiser, 1,000-pano Stage-1 audit).
  Reviewed by Carbon and Neon (`carbon_review/`, `neon_review/` TRIAGE.md).
- `sal-scratch-keep/autolabel_scaling/S8_MERGED_PLAN.md` draft 2, **approved by Jon 12-11**: s8 as pre-registered plus
  a fast-grid mined-negative page and a two-stage primary (Jon's time about 16-36 min, was 45-62); arm A and arm B
  as separate arms. Neon review in `neon_s8/TRIAGE.md`.
- Vote account `29vs30oz1c7daxjc` = Jon logged out (confirmed 12-11).
- Evaluation bans: never train or calibrate on Seattle test, St. Louis, Richmond, Petersburg, Juneau slice, Laurens,
  Teaneck, Vancouver, Des Moines, or the **E5 vault** (Honolulu `hmhtb`, Delavan `GIS_ISG` FLIR Ladybug: counts only,
  nobody looks at crops).

## Running / next (update as it moves)

- **Arm A: root_v4 + `--yaw-shift`** (random circular yaw roll of image, target and weight; own RNG). Code: RampNet
  branch `crosswalk-yaw-shift` (local, uncommitted), worktree `D:/Git/RampNet-wt/crosswalk-yaw-shift`, 67 tests pass;
  klone checkout `/gscratch/scrubbed/jfroehli/RampNet_yaw`; slurm passes `EXTRA_ARGS`. Three seeds vs s4 seeds;
  no rating needed (every Juneau check is clean for a root_v4 model).
- **Arm B: sequence-physics rig negatives.** Miner `armB/mine_rig_static.py` (tol 0.005, >= 8 panos, >= 100 m,
  >= 30 deg turn, send band); klone `armB_rig_static/`. Pools: Rio Linda 7,411, Evansdale 34, Juneau non-slice 5;
  18 rig spots -> one-minute sheet `armB_rig_spots.html` for Jon. Then root_v4 + capped negatives.
- **s8** after arms A/B report; needs Jon about 16-36 min total.
- **Storage:** klone scrubbed purged every crosswalk root (12-11). Restored root_v4 inputs to
  `/gscratch/scrubbed/jfroehli/crosswalk274/restore` (Jon ran the recycle -> klone copy 12-11). Durable copies: makelab2
  `/projects/makeabilitylab/RampNet/archives/stage1_crosswalk_detector_274/` (stage2_root images + labels v1-v6,
  checkpoints s1-s6, store natives 90 GB) and klone `/gscratch/makelab/jonf/archives/` (Juneau natives + validator
  crops, crosswalk274 toplevel). `/gscratch/makelab` is 99% full.

## Ideas queue (not yet run)

- From the NoSidewalk session (12-11): their second-lowest-view pooling (min2) lifted GSV AUC 0.853 -> 0.933. Crosswalk analogue:
  score a fused site by its second-strongest view instead of the max. Test on stored predictions, on DEV areas only
  (count pages and vault are evaluation).
- OSM census (NoSidewalk, labeler PR 221, docs/nosidewalk-phase0/census.md): OSM sidewalk tags are reliable for
  PRESENCE (Maryland 2026: 99.2% real) and useless for ABSENCE (shows 30.2% of real sidewalks; untagged-side kappa
  0.06-0.08 outside Seattle/DC). Same shape expected for `highway=crossing`, not yet measured. Consistent with s6: OSM
  crossings are fine as sparse positives, but never treat an untagged corner as a negative.
- Thresholds travel worse than rankings across rigs (their Seattle tau halved recall in Laurens): refit per rig on dev.
- Arm A runs on our 2 L40S (`-A makelab -p gpu-l40s`); see memory `use-makelab-l40s-first`.

## Where everything lives

- RampNet branches: `stage1-label-type-274` (study doc `docs/stage1_crosswalk_sdot_274.md`), `crosswalk-followups-285`
  (`docs/crosswalk_followups_285.md`, A4 = s6), `crosswalk-supervision-s7`, `crosswalk-s8` (`docs/crosswalk_s8.md`),
  `docs/crosswalk-benchmark-plan` (benchmark plan + `docs/crosswalk_prior_work/`, inventory survey: LA, Austin,
  Paris, Bend, Calgary, Portland, Arlington), `crosswalk-gt-phase1` (320-row GT page), `crosswalk-yaw-shift` (new).
- Labeler: Crosswalk plumbing merged (#168 family); untracked `reports/Public crosswalk datasets and models.md` and
  `research_notes/`.
- Count pages + 6117 step 4: `sal-scratch-keep/6117_step4/` (count_page/, heldout/desmoines/, FROZEN.md, PART_B_PROPOSAL_v2.md).
- Session memories: `crosswalk-followups-285.md`, `juneau-crosswalk-pilot.md` (labeler project),
  `crosswalk-status-2026-11-25.md` (RampNet project).
- **`sal-scratch-keep` is NOT a git repo and not backed up**: this map and the plans live only on the desktop until
  copied somewhere durable.
