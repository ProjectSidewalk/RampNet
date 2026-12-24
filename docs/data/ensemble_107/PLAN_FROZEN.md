# Frozen pre-registration: do the V2 and DINOv3 arms err differently, and which second member is better?

Planner: Fable 5.2 (`claude-fable-5-2`), 2026-12-13. Replaces `PLAN.md` and `PLAN_v2.md`; answers to both
reviews are in `ANSWERS.md`. Includes the reviewer's replacements V1 to V8 (`OPUS_REVIEW.md`, "Exchange on v2"). No fused or cross-model number on the real caches has been computed by anyone.

**Exploratory. It changes no open decision by itself.** No multi-checkpoint teacher is planned and
production runs one model. The most it can do is say whether a V+D pair is worth a GPU pilot.
Every split has been read many times, so nothing here is a held-out test.

## 1. Two questions, two endpoints

- **Q1, errors.** Do the two arms make different errors beyond what seeds of one arm do?
  Endpoint `D_div` = mean(VD) - (mean(VV) + mean(DD)) / 2.
- **Q2, second member.** With two forward passes at equal weight, is a V or another D the better
  partner for a D? Endpoint `D_mix` = mean(VD) - mean(DD).

Both on pair max-F1 (`benchmark_power_135.max_f1`, swept over observed scores), raw-mean fusion,
pool all 14. "Arm", not "backbone": the arms also differ in dataset copy, topology for D seeds 1
and 2, `train.py` commit and head init.

## 2. Members and families

- **D** = `a1_e1`, `a1s1_e1`, `a1s2_e1`. **V** = `rampnet_s1`..`rampnet_s9`. All one epoch.
- **DD** 3 pairs. **VV** 36 pairs. **VD** 25 pairs: the 27 cross pairs minus the two that share a
  seed number and so a sample order (`a1s1_e1`+`rampnet_s1`, `a1s2_e1`+`rampnet_s2`); those two are
  printed beside the family. Family value = unweighted mean over its pairs.
- Side rows, point estimates, no outcome: `released`+D (3 pairs) against DD and against a single D;
  `runa_e1`+V (9) and `runa_e1`+`a1s1_e1`, `runa_e1`+`a1s2_e1` (placebo, section 5).
- Pools (micro, `bp.stack`): **all 14** (designated), and three disjoint ones printed side by side:
  **open-rig 4** (`control_arm_263.POOLS`), **manual_gold**, **other 9** (the remaining splits).
  manual_gold is 51% of all-14 GT. Three extra pools are three extra chances; said beside the table.

## 3. Fusion of a pair (a, b): exact definition

Frame: x * 1024, y * 512 (`PANO_SCALE_X`, `PANO_SCALE_Y`); distance = `rampnet.geometry.dist_sq`
with `wrap_x=True`. All peaks at or above the 0.05 floor, raw scores, no calibration, no dev split.

1. Candidate links: every (peak of a, peak of b) on the pano with distance < `r_f` = **13.0 px**.
   (Peaks sit on an 8-px grid in this frame; 13 px covers one cell including the diagonal, 12.73.)
2. Sort links by (distance, -max score, x of a's peak, y of a's peak); accept greedily, each peak
   in at most one link. Score plays no part before ties.
3. Output list: a linked pair gives one peak at the **higher-scoring member's position** (tie: a's,
   with members ordered by label) with score `(s_a + s_b) / 2`; an unlinked peak keeps its position
   with score `s / 2`.
4. Score the list with `aug_finetune_82._scored` (the repo scorer, unchanged).

Sensitivity rows (point estimates of both endpoints, all 14): `r_f` = R/2 (11.264) and R (22.528);
rule U (`max(s_a, s_b)`, unlinked `s`). The rows apply to the all-14 letter only. A becomes I if any row has `D_mix` <= 0 or moves `D_mix` by
more than 0.005. B becomes I if any row has `D_div` <= 0 or moves `D_div` by more than 0.005. N becomes
I if any row has `D_div` >= +0.005. Otherwise the letter stands. All rows are printed.

Limits stated in the write-up: a raw mean weights the hotter-scaled member (seeds differ in
calibration: at 0.30 `a1_e1` P 0.871 / R 0.855, `a1s2_e1` P 0.898 / R 0.829); a silent member may
have a peak under 0.05; 156 GT pairs on all 14 lie inside 13 px, so a link can join two real ramps.
Nine of V's splits were scored on makelab2 and five on klone; every D cache is klone, so VD pairs are
cross-host on nine splits and VV pairs are not. Re-scoring `rampnet_s1` and `rampnet_s2` on klone gave
identical counts at 0.30 and 0.55; seeds 3 to 9 were not checked. Averaging two score lists also
smooths the curve that max-F1 is read from, so part of any pair's gain over a single model is not
complementarity.

## 4. Statistics

- **Pano interval.** Stratified pano bootstrap, 2,000 draws, rng seed 82, one weight matrix per pool
  (`bp.bootstrap_weights`) shared by every pair; percentile 95% interval of `D_div` and `D_mix`.
  Models are fixed: it says nothing about new seeds. Only the 64 family pairs are bootstrapped.
  A fresh `np.random.default_rng(82)` per pool; splits in `control_arm_263.SPLITS` order; weights drawn
  in four chunks of 500.
- **Seed consistency** (a check, not a test; 3 D seeds support no p-value): leave-one-D-seed-out,
  recomputing each endpoint on the two remaining D seeds (DD is then 1 pair). Also every pair as a
  dot, and leave-one-V-seed-out (9 values) printed.
- **Bar.** 0.005 F1, about one V seed SD of all-14 F1 at 0.30 (0.0051, `ddof=1`). One bar for every
  pool; on the small pools the interval is what binds.
- **Null offset of `D_div`.** With no arm-specific errors `D_div` is not exactly 0, because D is the
  stronger arm and its raw scores run hotter. In the reviewer's synthetic worlds (six score models) it
  averages up to +0.002 at the all-14 gap and +0.005 at the open-rig gap. Hence B needs the interval
  above 0.001, or 0.006 on open-rig 4. These floors rest on a synthetic model, not on data.

## 5. Explanatory reads (gate nothing, except the placebo cap)

- **Joint-miss ratio at matched recall.** Per pool, `R*` = the lowest recall at raw 0.30 among the
  12 members; each model is cut at the highest threshold whose recall is at least `R*` (always
  reachable). Per pair: `P(both miss) / (P(a miss) * P(b miss))` from `Scored.hit_gt`. Printed per
  family with its range. No comparison with other documents' ratios.
- **Placebo.** The same ratio for `runa_e1`+V (9 pairs). If their mean lies outside the range of the
  36 VV pairs, a different campaign alone moves the statistic: outcome B is then reported as I.
  (`runa_e1` shares the V seeds' dataset copy, so it does not test that difference.)
- **Found-by-k table**, all 14 and open-rig 4, each model cut at its `R*` threshold for that pool: GT
  ramps by (k of 9 V) x (j of 3 D), split by GT origin: confirmed V2 detection, reviewer mark,
  manual_gold. In a bundle the first n points of a pano's `gt_points` are the confirmed detections,
  with n the number of `true` entries in `dets` in `verdicts.json` (`build_ground_truth` appends them
  first); the rest are reviewer marks. The D-only and V-only counts are not comparable: 3 models
  against 9.
- **Ensemble against a threshold move**, per pool, one line each for DD, VD, `released`+D: mean
  over pairs of [pair max-F1] minus [F1 of the pair's reference single at the highest threshold
  whose recall is at least the pair's]. The reference is the member with the higher max-F1 on that pool.
  If it cannot reach that recall the pair is left out and counted. Beside it: mean of [pair max-F1]
  minus [the reference's own max-F1]. Printed as a value with "above 0: yes/no". Context: flip-TTA
  (`operating_point.md`, #78) and two-scale (`two_scale_197.md`, #197) were threshold moves.
- **Audit lists** (CSV, split-qualified pano ids, no rating page): GT ramps missed by all 9 V and
  found by at least 2 D at its all-14 `R*` threshold, and the mirror; unmatched peaks at its all-14 `R*` threshold from at least 2 D with no V
  peak within 13 px. The GT outside manual_gold is largely the released V2 model's own confirmed
  detections (reviewer: 63%), so a real ramp that only D finds scores as a false positive. A DD pair keeps that peak's score and a
  VD pair halves it, so this bias raises `D_mix` (toward A) and lowers `D_div` (toward N). manual_gold
  was labelled independently of any model and does not have it. This goes beside the outcome.

No false-positive overlap statistic is computed.

## 6. Outcome table (per pool; the all-14 row is the result)

| Outcome | Condition | Sentence |
|---|---|---|
| **A, mixing pays** | `D_mix` >= +0.005, pano interval above 0, and `D_mix` > 0 in all 3 leave-one-D-seed-out recomputations | "At one epoch and equal weight, a V+D pair beat two DINOv3 seeds on this benchmark." Next: propose a GPU pilot to the PI only if `D_mix` is also above 0 on manual_gold; otherwise add "the gain may come from ground truth anchored on the V2 model" and propose nothing. |
| **B, different errors, not worth the weaker member** | not A; `D_div` >= +0.005, lower end of its interval above 0.001 **(0.006 on open-rig 4)**, `D_div` > 0 in all 3 leave-one-D-seed-out recomputations, placebo inside the VV range | "Cross-arm pairs gained more from pairing than same-arm pairs; a mixed pair was not shown to beat two DINOv3 seeds." No next step. |
| **N, no more complementary, to within 0.005** | not A, not B; upper end of the `D_div` interval below +0.005, and `D_div` < +0.005 in all 3 leave-one-D-seed-out recomputations | "Cross-arm pairs were no more complementary than same-arm seed pairs, to within 0.005 F1." The question closes. |
| **I, inconclusive** | anything else | "This benchmark and these 12 checkpoints do not settle it." No next step. |

A answers Q2 and implies nothing about Q1 being settled; `D_div` is printed with its interval under
every outcome. Never claimed: a backbone effect; anything beyond one epoch; significance across
seeds; that an unmatched peak is a model error; heatmap-level averaging; teacher quality on
unlabeled imagery; a production change (two models are two forward passes per pano).

## 7. Where it lives

Branch **`exp/ensemble-107` from `origin/main`**, own worktree (`git -C D:\Git\RampNet worktree add
D:\Git\RampNet-ensemble-107 -b exp/ensemble-107 origin/main`). Not stacked on PR 302, and nothing is
written in `D:\Git\RampNet-dinov3-107`. Inputs not on `main` are taken as the same blobs, at the
same paths: `git checkout exp/dinov3-convnext-107 -- docs/data/dinov3_107/caches/{a1_e1,a1s1_e1,a1s2_e1,runa_e1} docs/data/dinov3_107/caches_seedvar`
(101 files), plus the line `docs/data/dinov3_107/** -text` in `.gitattributes`, committed first.
The other nine V splits (`docs/data/seed_variance_51_135/`) and `released`
(`analysis_out/control_arm_263/caches/released/`) are on `main`. Tonight: commit, push the branch if
gates pass; **no PR, no comment**.

| File | What |
|---|---|
| `scripts/analysis/ensemble_107.py` | `build` (default), `--check`, `figures`; docstrings with a usage example |
| `docs/data/ensemble_107/results.json`, `results.md`, `figure_*.csv`, `audit_*.csv`, `INPUTS_SHA256SUMS` | every number; the `outcome` block is computed by code from section 6 |
| `docs/figures/ensemble_107/*.png` + `.svg` | section 9 |
| `tests/test_ensemble_107.py` | section 8 |
| `docs/ensemble_107.md`, one row in `docs/README.md` | status line "exploratory", key takeaways, outcome, where each number lives, replication (commands, input hashes, seed, package versions, runtime) |

Reuse, do not re-implement: `operating_point_curve.read_cache`; `aug_finetune_82._scored`, `N_REPS`,
`SEED`; `benchmark_power_135.stack`, `metrics`, `max_f1`, `bootstrap_weights`;
`control_arm_263.SPLITS`, `POOLS`; `rampnet.geometry.dist_sq`. Do not reuse `two_scale_197.dedupe`
(two lists, drops, no one-to-one link).

## 8. Gates and tests (`build` writes no fused block unless the gates pass)

Gates on the real caches:
1. Single-model F1 at raw 0.30, all 14, 4 decimals: D 0.8626 / 0.8589 / 0.8625; V mean 0.8432, SD
   0.0051 (`ddof=1`), max 0.8512; `released` 0.8501; `runa_e1` 0.8508. 2,539 panos, 7,627 GT.
2. Pano ids and embedded GT identical across all 14 labels on every split.
3. Blob ids of the 101 copied files equal `exp/dinov3-convnext-107`'s; sha256 written to
   `INPUTS_SHA256SUMS`.
4. Every fused score is finite; every fused list has at least max(n_a, n_b) and at most n_a + n_b peaks.
5. Copy: a model paired with itself, under the mean and under U, reproduces its own `Scored` arrays
   exactly (every peak links at distance 0; mean of s and s is s).

Tests on synthetic peaks, each failing on a specific wrong implementation:
- one-cell diagonal (9, 9) px links; (16, 0) px does not; a seam pair at x = 0.001 and 0.999 links;
- two ramps 18 px apart, each found by one member: two output peaks;
- a has G1 (0.90) and G2 (0.60) 12 px apart, b has only G2 (0.80) at a's G2 position: b links to
  a's G2, not G1 (fails for score-ordered greedy);
- an unlinked 0.8 comes out as 0.4 under the mean and 0.8 under U;
- swapping a and b gives the same output list;
- **planted effect:** synthetic members with known cross and within error correlation (generator
  adapted from `scratch/opus_review/sim3.py`, 7,600 ramps, 15,000 clutter sites, 2,500 panos, 200 draws, fixed seed): `D_div` within 0.003 of 0 at ratio 1.00 and
  above 0.010 at 0.80; the outcome function returns N and A or B at 0.80;
- the outcome function on hand-made inputs: one case per letter, plus the placebo cap and one
  leave-one-out sign failure, each giving I;
- `--check` equals the committed `results.json` and CSVs.

Stop and report, rather than improvise, if a gate fails.

## 9. Figures (two; load the `dataviz` skill; Okabe-Ito, shape as well as hue, alt text, CSV beside each)

1. Every pair's max-F1 as a dot by family (VV, VD, DD, the 2 seed-matched, `released`+D), four
   pool panels, singles beside them, family means marked. Caption states the outcome letter.
2. Joint-miss ratio by family with the placebo marked, and `D_div` / `D_mix` with intervals and the
   leave-one-D-seed-out values.

CPU: about 80 lists x 2.1 s x 4 pools for the bootstrap, under 10 minutes; the rest under 2.

## 10. Cut from v1

Triples; Platt calibration and any calibrated row; the sao_paulo dev split, `t_dev` and the fitted
radius; outcome T as an outcome and A-open; rule U as a co-rule (now one sensitivity row); phi; the
220-relabelling rank; the V-triple seed null; every false-positive overlap statistic;
matched-precision; the epoch-5 pair (E1); `runa_e1` as a tenth V; pools open-rig 3, GSV 4, GSV tier,
US pooled, the leave-out pools; the PR-plane figure; bootstrap for anything but the 64 family pairs.
