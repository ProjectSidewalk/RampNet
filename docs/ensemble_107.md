# Pairing DINOv3 and ConvNeXt V2 detectors: do the two arms err differently? (#107)

**Status: exploratory, final (2026-12-13).** It changes no open decision. No multi-checkpoint teacher
is planned and production runs one model. Every split has been read many times, so nothing here is a
held-out test. The plan was frozen and [pre-registered on the issue][prereg] before any fused number
was computed, and is committed verbatim as
[`PLAN_FROZEN.md`](data/ensemble_107/PLAN_FROZEN.md) (sha256 `3fd346ff…cc64e`). Planned, reviewed and
run by Claude agents (Fable 5.2, Opus 5.5).

Issue: [#107][i107]. Script: `scripts/analysis/ensemble_107.py`. Test: `tests/test_ensemble_107.py`.
The tables below are copied from [`results.md`](data/ensemble_107/results.md), and the test compares
them.

## Key takeaways

> 1. **All-14 outcome: B.** "Cross-arm pairs gained more from pairing than same-arm pairs; a mixed pair
>    was not shown to beat two DINOv3 seeds." No next step.
> 2. **The two arms make partly different errors (Q1).** Pairing across arms gives 0.0076 more max-F1
>    than the average of the two same-arm pairings, pano interval +0.0063 to +0.0088. It holds with any
>    one seed left out and in every sensitivity row.
> 3. **That does not make a ConvNeXt V2 model the better partner (Q2).** A mixed pair scores 0.0018
>    *below* two DINOv3 seeds, interval -0.0040 to +0.0003. On the open-rig splits and on manual_gold the
>    whole interval is below 0. The extra variety at most offsets the weaker member.
> 4. **Either way a second model buys little.** Two DINOv3 seeds are 0.0032 max-F1 above their stronger
>    member on all 14, for twice the compute.

Here **D** is one of three one-epoch DINOv3 seeds, **V** one of nine one-epoch ConvNeXt V2 seeds, and a
pair is the raw mean of two peak lists. `D_div` = mean(VD) - (mean(VV) + mean(DD)) / 2 asks Q1.
`D_mix` = mean(VD) - mean(DD) asks Q2. "Arm", not "backbone": the arms also differ in the copy of the
training images, the GPU layout of D seeds 1 and 2, the training commit and the head initialisation.

## Result

| pool | panos / GT | VV (36) | VD (25) | DD (3) | D_div [95% pano interval] | D_mix [95% pano interval] | outcome |
|---|---|---|---|---|---|---|---|
| all 14 | 2,539 / 7,627 | 0.8501 | 0.8670 | 0.8688 | +0.0076 [+0.0063, +0.0088] | -0.0018 [-0.0040, +0.0003] | B |
| open-rig 4 | 469 / 1,147 | 0.7017 | 0.7375 | 0.7468 | +0.0132 [+0.0085, +0.0171] | -0.0094 [-0.0179, -0.0031] | B |
| manual_gold | 1,000 / 3,919 | 0.9082 | 0.9191 | 0.9214 | +0.0043 [+0.0029, +0.0057] | -0.0023 [-0.0048, -0.0002] | I |
| other 9 | 1,070 / 2,561 | 0.8254 | 0.8443 | 0.8437 | +0.0098 [+0.0075, +0.0121] | +0.0007 [-0.0037, +0.0045] | B |

All 14 is the result. The other three pools are three extra chances at a letter. The intervals resample
panoramas with the models held fixed, so they say nothing about new seeds.

| pool | outcome | sentence | notes |
|---|---|---|---|
| all 14 | B | Cross-arm pairs gained more from pairing than same-arm pairs; a mixed pair was not shown to beat two DINOv3 seeds. No next step. | none |
| open-rig 4 | B | Cross-arm pairs gained more from pairing than same-arm pairs; a mixed pair was not shown to beat two DINOv3 seeds. No next step. | none |
| manual_gold | I | This benchmark and these 12 checkpoints do not settle it. No next step. | none |
| other 9 | B | Cross-arm pairs gained more from pairing than same-arm pairs; a mixed pair was not shown to beat two DINOv3 seeds. No next step. | none |

manual_gold is I because `D_div` is positive but under the 0.005 bar, and its interval reaches past the
bar, so neither B nor N applies.

![Four panels, one per pool, of max-F1 for every single model and pair. On all 14, V+D pairs sit level
with D+D pairs and well above V+V pairs. On the open-rig splits the V+D mean is below the D+D
mean.](figures/ensemble_107/pair_max_f1.png)

**Figure 1. Every single model and every pair (all-14 outcome: B).** Each dot is one model or one pair,
and the bar is the family mean. The panels share one scale, shifted per pool. Data:
`docs/data/ensemble_107/figure_pairs.csv`.

![Top row: the joint-miss ratio is lower for V+D pairs than for V+V, D+D and placebo pairs in every
pool. Bottom row: D_div is above 0 in every pool, and D_mix is near or below
0.](figures/ensemble_107/joint_miss_and_endpoints.png)

**Figure 2. Why B.** Top: how much more often two models miss the same ramp than they would by chance,
each cut to the same recall. V+D pairs share fewer misses; the placebo behaves like a V+V pair. Each pool
has its own scale, because the ratio depends on the miss rate. Bottom: the two endpoints with their pano
intervals. Data: `figure_joint_miss.csv`, `figure_endpoints.csv`.

### Seed consistency

A check, not a test: three D seeds support no p-value.

| pool | endpoint | without a1_e1 | without a1s1_e1 | without a1s2_e1 | nine leave-one-V-out values (min to max) |
|---|---|---|---|---|---|
| all 14 | D_div | +0.0080 | +0.0068 | +0.0078 | +0.0074 to +0.0077 |
| all 14 | D_mix | -0.0003 | -0.0033 | -0.0018 | -0.0021 to -0.0015 |
| open-rig 4 | D_div | +0.0114 | +0.0132 | +0.0146 | +0.0127 to +0.0137 |
| open-rig 4 | D_mix | -0.0085 | -0.0110 | -0.0089 | -0.0102 to -0.0090 |
| manual_gold | D_div | +0.0043 | +0.0039 | +0.0047 | +0.0041 to +0.0044 |
| manual_gold | D_mix | -0.0027 | -0.0033 | -0.0009 | -0.0027 to -0.0019 |
| other 9 | D_div | +0.0099 | +0.0095 | +0.0099 | +0.0095 to +0.0104 |
| other 9 | D_mix | +0.0024 | +0.0004 | -0.0009 | +0.0004 to +0.0011 |

### Sensitivity rows

None voids the letter. B would become I if any row had `D_div` at or below 0 or moved it by more than
0.005.

| row | D_div | moved | D_mix | moved |
|---|---|---|---|---|
| primary: r_f = 13 px, raw mean | +0.0076 | | -0.0018 | |
| r_f = R/2 (11.264 px) | +0.0074 | -0.0001 | -0.0019 | -0.0002 |
| r_f = R (22.528 px) | +0.0077 | +0.0001 | -0.0017 | +0.0001 |
| rule U (max) | +0.0062 | -0.0013 | -0.0037 | -0.0019 |

### Placebo

`runa_e1` is a ConvNeXt V2 run from a different campaign. Paired with the V seeds it stays inside the
range of the 36 V+V pairs in every pool, so a change of campaign alone does not produce the cross-arm
effect. It shares the V seeds' copy of the training images, so it does not test that difference.

| pool | R* | VV mean (range) | VD mean (range) | DD mean (range) | placebo runa_e1+V mean | inside the VV range |
|---|---|---|---|---|---|---|
| all 14 | 0.7764 | 3.779 (3.676 to 3.878) | 3.394 (3.316 to 3.476) | 3.699 (3.649 to 3.752) | 3.814 | yes |
| open-rig 4 | 0.5519 | 1.972 (1.928 to 2.027) | 1.791 (1.737 to 1.836) | 1.883 (1.845 to 1.910) | 1.981 | yes |
| manual_gold | 0.8752 | 6.499 (6.277 to 6.736) | 5.813 (5.605 to 5.982) | 6.392 (6.310 to 6.507) | 6.559 | yes |
| other 9 | 0.7220 | 3.024 (2.935 to 3.112) | 2.711 (2.642 to 2.794) | 2.991 (2.955 to 3.031) | 3.057 | yes |

## Side reads (they gate nothing)

| pool | single V mean | single D mean | released | seed-matched VD (2) | released+D (3) | minus DD | minus single D | runa_e1+V (9) | runa_e1+D (2) |
|---|---|---|---|---|---|---|---|---|---|
| all 14 | 0.8450 | 0.8643 | 0.8510 | 0.8659 | 0.8678 | -0.0009 | +0.0035 | 0.8532 | 0.8669 |
| open-rig 4 | 0.6950 | 0.7389 | 0.6956 | 0.7277 | 0.7356 | -0.0112 | -0.0033 | 0.7024 | 0.7315 |
| manual_gold | 0.9060 | 0.9207 | 0.9067 | 0.9192 | 0.9195 | -0.0019 | -0.0011 | 0.9083 | 0.9194 |
| other 9 | 0.8176 | 0.8384 | 0.8325 | 0.8433 | 0.8455 | +0.0019 | +0.0071 | 0.8324 | 0.8445 |

| pool | pairs | minus the member at matched recall | above 0 | pairs left out | minus the member's max-F1 |
|---|---|---|---|---|---|
| all 14 | DD | +0.0048 | yes | 0 of 3 | +0.0032 |
| all 14 | VD | +0.0033 | yes | 0 of 25 | +0.0025 |
| all 14 | released+D | +0.0041 | yes | 0 of 3 | +0.0035 |
| open-rig 4 | DD | +0.0110 | yes | 0 of 3 | +0.0039 |
| open-rig 4 | VD | +0.0027 | yes | 0 of 25 | -0.0017 |
| open-rig 4 | released+D | +0.0004 | yes | 0 of 3 | -0.0033 |
| manual_gold | DD | +0.0038 | yes | 0 of 3 | -0.0001 |
| manual_gold | VD | +0.0012 | yes | 0 of 25 | -0.0015 |
| manual_gold | released+D | +0.0022 | yes | 0 of 3 | -0.0011 |
| other 9 | DD | +0.0046 | yes | 0 of 3 | +0.0021 |
| other 9 | VD | +0.0075 | yes | 0 of 25 | +0.0057 |
| other 9 | released+D | +0.0086 | yes | 0 of 3 | +0.0071 |

In the second table the reference is the stronger member of each pair, and the first number compares at
the pair's own recall. Every pairing beats moving that member's threshold to the same recall. Against the
member's best threshold the gain is smaller, and for V+D pairs it is negative on open-rig 4 and
manual_gold. Flip-TTA ([`operating_point.md`](operating_point.md), #78) and two-scale inference
([`two_scale_197.md`](two_scale_197.md), #197) were threshold moves.

The found-by-k tables (how many of 9 V and 3 D find each ramp, by where its ground truth came from) are in
[`results.md`](data/ensemble_107/results.md). Three audit lists are exported for anyone who wants to look:
106 ramps that all 9 V miss and at least 2 D find, 304 that all 3 D miss and at least 2 V find, and 4
unmatched peaks that at least 2 D share with no V peak within 13 px. **The first two counts are not
comparable**: 3 models against 9.

## Limits, and which way each one pushes

- **Ground truth anchored on the V2 model raises `D_mix` and lowers `D_div`.** Outside manual_gold the
  ground truth is largely the released V2 model's own confirmed detections, so a real ramp that only D
  finds scores as a false positive. A D+D pair keeps that peak's score and a V+D pair halves it. Both
  pushes run against the letter found here: toward A on `D_mix` and toward N on `D_div`. manual_gold was
  labelled independently of any model and does not have this bias. Its `D_div` is the smallest of the four
  pools (+0.0043) and did not reach the bar.
- **`D_div` is not exactly 0 under no effect.** D is the stronger arm and its raw scores run hotter. In the
  plan reviewer's synthetic worlds the offset averages up to +0.002 at the all-14 gap and +0.005 at the
  open-rig gap. That is why B needs an interval above 0.001, or 0.006 on open-rig 4. Those floors rest on a
  synthetic model, not on data.
- **A raw mean weights the hotter-scaled member**, and seeds differ in calibration. No calibration was
  applied. A member with no peak above the 0.05 cache floor counts as silent.
- **Two real ramps can be linked.** 156 ground-truth pairs on all 14 lie inside the 13 px link radius.
- **Two scoring hosts.** Nine of V's splits were scored on one host and five on another, and every D cache
  is from the second. V+D pairs are therefore cross-host on nine splits and V+V pairs are not. Re-scoring
  `rampnet_s1` and `rampnet_s2` gave identical counts at 0.30 and 0.55; seeds 3 to 9 were not checked.
- **Part of any pair's gain over a single model is not variety.** Averaging two score lists smooths the
  curve that max-F1 is read from.
- **Not claimed:** a backbone effect, anything beyond one epoch, significance across seeds, that an
  unmatched peak is a model error, heatmap-level averaging, teacher quality on unlabeled imagery, or a
  production change.

## Deviations from the plan

No rule, radius, floor or pool changed, and no bug was found after the run. All of these are dated
2026-12-13.

| When | What |
|---|---|
| Before the run, in the code | The plan's link order (distance, higher score, position of a's peak) can tie when one peak sits exactly between two others. The position of b's peak was added as a last key. |
| Before the run, in the code | Two audit-list readings: "no V peak" means none at the 0.05 cache floor, and "the mirror" is ramps that all 3 D miss and at least 2 V find. |
| Before the run, in the tests | The planted-effect letters are read before the sensitivity rows, as in the reviewer's power table. The plan's null tolerance of 0.003 held as written (`D_div` +0.0004 at ratio 1.00, outcome N; +0.0197 at 0.80, outcome A). |
| After the run | The full `--check` takes about 4 minutes, so it runs in `check_all.py --all`, not in pytest. The pytest version checks that the committed letters, endpoints and doc tables follow from the committed numbers. |
| After the run, drawing only | The top row of Figure 2 got one scale per pool; a shared one flattened the ratios. |

## Replicate

CPU only, no network, no GPU, no spend. Everything read is committed.

```bash
python scripts/analysis/ensemble_107.py gates     # about 45 s: gates 1 to 5, prints no pair score
python scripts/analysis/ensemble_107.py           # about 4 min: results.json, results.md, CSVs
python scripts/analysis/ensemble_107.py --check   # the same, compared byte for byte
python scripts/analysis/ensemble_107.py figures   # both figures, from the committed CSVs
pytest tests/test_ensemble_107.py                 # about 90 s: fusion, outcome table, planted effect
```

- **Code at the run:** commit `67a2691c1a895197afa286c328e00ba949682efd`, pushed before the first fused
  number existed. [`provenance.json`](data/ensemble_107/provenance.json) has the time and versions
  (Python 3.12.13, numpy 2.5.1, matplotlib 3.11.2, Windows 11, 4 threads, 256 s).
- **Randomness:** one `np.random.default_rng(82)` per pool, 2,000 draws in chunks of 500, shared by all 64
  family pairs.
- **Inputs:** 196 score caches and 13 `verdicts.json`, with hashes in
  [`INPUTS_SHA256SUMS`](data/ensemble_107/INPUTS_SHA256SUMS). 101 of the caches are byte-identical copies
  of the files in [PR #302][pr302], at the same paths; gate 3 compares their blob ids.
- **Gates, all passed before the run:** single-model F1 at 0.30 matches the plan to 4 decimals (2,539
  panos, 7,627 ramps); panos and ground truth identical across the 14 models; the 101 blobs; every fused
  list finite and within its length bounds; a model paired with itself reproduces itself exactly.

## Where each number lives

| Number | File |
|---|---|
| outcome letters, conditions, endpoints, intervals, leave-one-out | `results.json`: `outcome`, `pools.<pool>.outcome`, `pools.<pool>.endpoints` |
| sensitivity rows | `results.json`: `sensitivity_all_14` |
| every pair's and single's max-F1 | `figure_pairs.csv`; `results.json`: `pools.<pool>.pair_max_f1`, `singles_max_f1` |
| joint-miss ratios and the placebo | `figure_joint_miss.csv`; `results.json`: `joint_miss_ratio`, `placebo` |
| side rows, threshold move, found-by-k | `results.json`: `families`, `threshold_move`, `found_by_k` |
| audit lists | `audit_gt_missed_by_all_v.csv`, `audit_gt_missed_by_all_d.csv`, `audit_unmatched_d_peaks.csv` |
| gate values | `results.json`: `gates` |
| commit, time, versions of the run | `provenance.json` |
| planted-effect values | printed by `pytest tests/test_ensemble_107.py -s` |
| 156 close ramp pairs, the synthetic null offsets, the two-host re-scoring | quoted from `PLAN_FROZEN.md`; not re-derived here |

All files are in `docs/data/ensemble_107/`.

[i107]: https://github.com/ProjectSidewalk/RampNet/issues/107
[prereg]: https://github.com/ProjectSidewalk/RampNet/issues/107#issuecomment-7687919378
[pr302]: https://github.com/ProjectSidewalk/RampNet/pull/302
