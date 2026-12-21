# Pairing DINOv3 and ConvNeXt V2 detectors: do the two arms err differently? (#107)

**Status: exploratory, final (2026-12-14 UTC).** It changes no open decision. No multi-checkpoint teacher
is planned and production runs one model. Every split has been read many times, so nothing here is a
held-out test. The plan was frozen and [pre-registered on the issue][prereg] before any fused number
was computed, and is committed verbatim as
[`PLAN_FROZEN.md`](data/ensemble_107/PLAN_FROZEN.md) (sha256 `3fd346ff…cc64e`). Planned, reviewed and
run by Claude agents (Fable 5.2, Opus 5.5).

Issue: [#107][i107]. Script: `scripts/analysis/ensemble_107.py`. Test: `tests/test_ensemble_107.py`.
The tables below are copied from [`results.md`](data/ensemble_107/results.md), and the test compares
them.

## Key takeaways

> 1. **As a second model for a DINOv3 detector, a ConvNeXt V2 model was not shown to beat another DINOv3
>    seed, and neither adds much.** On all 14, a mixed pair scores 0.0018 max-F1 *below* two DINOv3 seeds
>    (pano interval -0.0040 to +0.0003). Over its own stronger member a mixed pair gains +0.0025 and two
>    DINOv3 seeds gain +0.0031, for twice the compute. On the open-rig splits and on manual_gold the mixed
>    pair is worse than its stronger member (-0.0017 and -0.0016), and worse than two DINOv3 seeds.
> 2. **All-14 outcome: B.** "Cross-arm pairs gained more from pairing than same-arm pairs; a mixed pair
>    was not shown to beat two DINOv3 seeds." No next step.
> 3. **"Gained more" is against the average of a pair's two members, not against the better one.** By that
>    yardstick a mixed pair gains about 0.0075 more than the same-arm pairs do (`D_div`, interval +0.0063 to
>    +0.0088). It holds with any one seed left out and in every sensitivity row. Up to about +0.002 of it is
>    expected even if the arms had no errors of their own.
> 4. **The two arms still miss mostly the same ramps.** Two models miss the same ramp 3.39 times as often
>    as independent misses would (a ratio of 1) in a mixed pair, against 3.78 for two V2 seeds and 3.70 for
>    two DINOv3 seeds. The ranges do not overlap, but the gap is small.
> 5. **The one ground truth that is independent of any model does not confirm it.** On manual_gold `D_div`
>    is +0.0043, under the 0.005 bar, and the outcome is I. Elsewhere much of the ground truth comes from the
>    V2 model itself (see the limits).

Here **D** is one of three one-epoch DINOv3 seeds, **V** one of nine one-epoch ConvNeXt V2 seeds, and a
pair is the raw mean of two peak lists. Question 1, do the arms err differently:
`D_div` = mean(VD) - (mean(VV) + mean(DD)) / 2. Question 2, which second member is better:
`D_mix` = mean(VD) - mean(DD). "Arm", not "backbone": the arms also differ in the copy of the training
images, the GPU layout of D seeds 1 and 2, the training commit and the head initialisation.

## Result

| pool | panos / GT | VV (36) | VD (25) | DD (3) | D_div [95% pano interval] | D_mix [95% pano interval] | outcome |
|---|---|---|---|---|---|---|---|
| all 14 | 2,539 / 7,627 | 0.8501 | 0.8670 | 0.8687 | +0.0075 [+0.0063, +0.0088] | -0.0018 [-0.0040, +0.0003] | B |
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
each cut to the same recall (1 would be independent misses). V+D pairs share fewer misses; the placebo
behaves like a V+V pair. Each pool
has its own scale, because the ratio depends on the miss rate. Bottom: the two endpoints with their pano
intervals; the dashed line is the 0.005 bar and the dotted one the floor that B's interval must clear. Data:
`figure_joint_miss.csv`, `figure_endpoints.csv`.

### Gain of a pair over its own members

Mean over pairs of the pair's max-F1 minus that of its stronger member, then minus the average of its two members.
Post hoc, added in review.

| pool | V+V, over the stronger | V+D, over the stronger | D+D, over the stronger | V+V, over the average | V+D, over the average | D+D, over the average |
|---|---|---|---|---|---|---|
| all 14 | +0.0024 | +0.0025 | +0.0031 | +0.0051 | +0.0123 | +0.0044 |
| open-rig 4 | +0.0016 | -0.0017 | +0.0039 | +0.0067 | +0.0202 | +0.0079 |
| manual_gold | +0.0004 | -0.0016 | -0.0001 | +0.0022 | +0.0058 | +0.0007 |
| other 9 | +0.0030 | +0.0057 | +0.0021 | +0.0078 | +0.0165 | +0.0053 |

`D_div` compares the right half of this table: how much a pair gains over the average of its members. The
left half is the practical question. Only on the other 9 splits does a mixed pair gain more over its
stronger member than two DINOv3 seeds do. (On all 14, 0.0123 minus the mean of 0.0051 and 0.0044 is 0.0076,
not 0.0075, because the two seed-matched pairs are left out of V+D.)

### Seed consistency

A check, not a test: three D seeds support no p-value.

| pool | endpoint | without a1_e1 | without a1s1_e1 | without a1s2_e1 | nine leave-one-V-out values (min to max) |
|---|---|---|---|---|---|
| all 14 | D_div | +0.0080 | +0.0068 | +0.0078 | +0.0074 to +0.0077 |
| all 14 | D_mix | -0.0002 | -0.0033 | -0.0018 | -0.0021 to -0.0015 |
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
| primary: r_f = 13 px, raw mean | +0.0075 | | -0.0018 | |
| r_f = R/2 (11.264 px) | +0.0074 | -0.0002 | -0.0020 | -0.0002 |
| r_f = R (22.528 px) | +0.0077 | +0.0002 | -0.0017 | +0.0001 |
| rule U (max) | +0.0062 | -0.0013 | -0.0037 | -0.0019 |

### Placebo

`runa_e1` is a ConvNeXt V2 run from a different campaign. Paired with the V seeds it stays inside the
range of the 36 V+V pairs in every pool, so a change of campaign alone does not produce the cross-arm
effect. It shares the V seeds' copy of the training images, so it does not test that difference.

| pool | R* | VV mean (range) | VD mean (range) | DD mean (range) | placebo runa_e1+V mean | inside the VV range |
|---|---|---|---|---|---|---|
| all 14 | 0.7765 | 3.779 (3.676 to 3.878) | 3.394 (3.316 to 3.476) | 3.699 (3.649 to 3.752) | 3.814 | yes |
| open-rig 4 | 0.5519 | 1.972 (1.928 to 2.027) | 1.791 (1.737 to 1.836) | 1.883 (1.845 to 1.910) | 1.981 | yes |
| manual_gold | 0.8752 | 6.499 (6.277 to 6.736) | 5.813 (5.605 to 5.982) | 6.392 (6.310 to 6.507) | 6.559 | yes |
| other 9 | 0.7220 | 3.024 (2.935 to 3.112) | 2.711 (2.642 to 2.794) | 2.991 (2.955 to 3.031) | 3.057 | yes |

## Side reads (they gate nothing)

| pool | single V mean | single D mean | released | seed-matched VD (2) | released+D (3) | minus DD | minus single D | runa_e1+V (9) | runa_e1+D (2) |
|---|---|---|---|---|---|---|---|---|---|
| all 14 | 0.8450 | 0.8644 | 0.8510 | 0.8659 | 0.8678 | -0.0009 | +0.0035 | 0.8532 | 0.8669 |
| open-rig 4 | 0.6950 | 0.7389 | 0.6957 | 0.7277 | 0.7356 | -0.0112 | -0.0033 | 0.7024 | 0.7315 |
| manual_gold | 0.9060 | 0.9207 | 0.9067 | 0.9192 | 0.9195 | -0.0019 | -0.0012 | 0.9083 | 0.9194 |
| other 9 | 0.8176 | 0.8384 | 0.8325 | 0.8433 | 0.8455 | +0.0018 | +0.0071 | 0.8324 | 0.8445 |

| pool | pairs | minus the member at matched recall | above 0 | pairs left out | minus the member's max-F1 |
|---|---|---|---|---|---|
| all 14 | DD | +0.0048 | yes | 0 of 3 | +0.0031 |
| all 14 | VD | +0.0033 | yes | 0 of 25 | +0.0025 |
| all 14 | released+D | +0.0041 | yes | 0 of 3 | +0.0035 |
| open-rig 4 | DD | +0.0110 | yes | 0 of 3 | +0.0039 |
| open-rig 4 | VD | +0.0027 | yes | 0 of 25 | -0.0017 |
| open-rig 4 | released+D | +0.0004 | yes | 0 of 3 | -0.0033 |
| manual_gold | DD | +0.0038 | yes | 0 of 3 | -0.0001 |
| manual_gold | VD | +0.0012 | yes | 0 of 25 | -0.0016 |
| manual_gold | released+D | +0.0022 | yes | 0 of 3 | -0.0012 |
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

### Post hoc: the same endpoint with no second arm

Not in the plan; suggested by a reviewer after the results were known, and it decides nothing. The three V
seeds with the best max-F1 of a pool play the part of D against the other six, so there is a stronger "arm"
but no second architecture. `D_div` should then be near 0.

| pool | pseudo-arm | single-model gap | D_div | smallest of all 84 ways to pick 3 of 9 | largest |
|---|---|---|---|---|---|
| all 14 | rampnet_s2+rampnet_s5+rampnet_s8 | 0.0085 | +0.0009 | -0.0008 | +0.0010 |
| open-rig 4 | rampnet_s4+rampnet_s5+rampnet_s7 | 0.0153 | -0.0022 | -0.0030 | +0.0030 |
| manual_gold | rampnet_s2+rampnet_s5+rampnet_s8 | 0.0054 | +0.0003 | -0.0005 | +0.0007 |
| other 9 | rampnet_s2+rampnet_s5+rampnet_s8 | 0.0120 | +0.0018 | -0.0010 | +0.0018 |

The offset is between -0.0022 and +0.0018, against a measured `D_div` of +0.0043 to +0.0132. The gap is
smaller than the real one between the arms (0.0194 on all 14, 0.0439 on open-rig 4) and the seeds were picked
on the data they are scored on, so this supports the synthetic offsets without replacing them.

## Limits, and which way each one pushes

- **Ground truth anchored on the V2 model raises `D_mix` and lowers `D_div`.** Outside manual_gold, 2,357
  of 3,708 ground-truth ramps (64%) are the released V2 model's own confirmed detections (the plan quotes
  63%, 2,167 of 3,427, counted without sao_paulo), so a real ramp that only D finds scores
  as a false positive. A D+D pair keeps that peak's score and a V+D pair halves it. Both pushes run against
  the letter found here: toward A on `D_mix` and toward N on `D_div`. manual_gold was labelled independently
  of any model and does not have this bias. Its `D_div` is the smallest of the four pools (+0.0043) and did
  not reach the bar.
- **`D_div` is not exactly 0 under no effect.** D is the stronger arm and its raw scores run hotter. In the
  plan reviewer's synthetic worlds the offset averages up to +0.0022 at the all-14 gap (largest single world
  +0.0032) and up to +0.0050 at the open-rig gap (largest +0.0093). That is why B needs an interval above
  0.001, or 0.006 on open-rig 4. The all-14 floor is below the largest average offset, but the all-14
  interval starts at +0.0063 and clears both. On open-rig 4 the interval starts at +0.0085, above the 0.006
  floor and below the largest single world, so that letter is the less secure one. The floors rest on a
  synthetic model, not on data. The simulator was not committed with the plan and now is,
  `scripts/analysis/ensemble_107_null.py`. It reproduced all 36 rows of the reviewer's output when it was
  committed, but that output is not in the repo, so what the repo can show is that the script reproduces
  its own committed [`null_offsets.csv`](data/ensemble_107/null_offsets.csv) (`--check`, in `check_all.py`).
- **A raw mean weights the hotter-scaled member**, and seeds differ in calibration: at the 0.30 threshold
  `a1_e1` has precision 0.871 and recall 0.855, `a1s2_e1` 0.898 and 0.829. No calibration was applied. A
  member with no peak above the 0.05 cache floor counts as silent.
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

No rule, radius, floor or pool changed. After the run one display bug was found, double rounding (below):
no computed value, condition or outcome changed. All of these are dated 2026-12-14 UTC.

| When | What |
|---|---|
| Before the run, in the code | The plan's link order (distance, higher score, position of a's peak) can tie when one peak sits exactly between two others. The position of b's peak was added as a last key. |
| Before the run, in the code | Two audit-list readings: "no V peak" means none at the 0.05 cache floor, and "the mirror" is ramps that all 3 D miss and at least 2 V find. |
| Before the run, in the tests | The planted-effect letters are read before the sensitivity rows, as in the reviewer's power table. The plan's null tolerance of 0.003 held as written (`D_div` +0.0004 at ratio 1.00, outcome N; +0.0197 at 0.80, outcome A). |
| After the run | The full `--check` takes about 4 minutes, so it runs in `check_all.py --all`, not in pytest. The pytest version checks that the committed letters, endpoints and doc tables follow from the committed numbers. |
| After the run, drawing only | The top row of Figure 2 got one scale per pool; a shared one flattened the ratios. |
| In review | **Display rounding.** `results.json` stored 5 decimals and the tables printed 4 of them, so some values were rounded twice. It now stores 10. All 804 stored decimals in the pools and sensitivity rows equal the old ones when rounded to 5 decimals. These printed cells moved by one in the last digit. All 14: `D_div` +0.0076 to +0.0075, DD 0.8688 to 0.8687, `D_mix` without a1_e1 -0.0003 to -0.0002, R* 0.7764 to 0.7765, single D 0.8643 to 0.8644, D+D minus its stronger member +0.0032 to +0.0031; sensitivity rows R/2 `D_div` moved -0.0001 to -0.0002, R/2 `D_mix` -0.0019 to -0.0020, R `D_div` moved +0.0001 to +0.0002. Open-rig 4: released 0.6956 to 0.6957. manual_gold, against the stronger member: V+D -0.0015 to -0.0016, released+D -0.0011 to -0.0012; released+D minus single D -0.0011 to -0.0012. Other 9: released+D minus DD +0.0019 to +0.0018. |
| In review, in the tests | The planted-effect test in pytest uses a quarter of the plan's size (1,900 ramps, 3,750 clutter sites, 625 panos, 200 draws) to keep CI short, with the plan's tolerances and letters: `D_div` +0.0002 at ratio 1.00, outcome N; +0.0205 at 0.80, outcome A. The plan's size ran and passed before the first fused number, and still runs with `ENSEMBLE_107_FULL=1`. |
| In review, post hoc | Added the simulator behind the floors, the pseudo-arm table, and the table of each pair's gain over its own members. Figure 2 now draws B's floors. |

## Replicate

CPU only, no network, no GPU, no spend. Everything read is committed.

```bash
python scripts/analysis/ensemble_107.py gates     # about 45 s: gates 1 to 5, prints no pair score
python scripts/analysis/ensemble_107.py           # about 4 min: results.json, results.md, CSVs
python scripts/analysis/ensemble_107.py --check   # the same, compared byte for byte
python scripts/analysis/ensemble_107.py figures   # both figures, from the committed CSVs
python scripts/analysis/ensemble_107_null.py --check   # about 15 s, 4 processes: null offsets, pseudo-arm
pytest tests/test_ensemble_107.py                 # about 40 s: fusion, statistics, outcome table, planted effect
```

- **Code at the run:** commit `67a2691c1a895197afa286c328e00ba949682efd`, pushed before the first fused
  number existed. [`provenance.json`](data/ensemble_107/provenance.json) has the time and versions
  (Python 3.12.13, numpy 2.5.1, matplotlib 3.11.2, Windows 11, 4 threads, 256 s). The committed outputs
  were rebuilt in review with more stored digits (see the deviations); `provenance.json` is the first run's.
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
| a pair's gain over its members | `results.md`, from `pair_max_f1` and `singles_max_f1` in `results.json` |
| synthetic null offsets, pseudo-arm | `null_offsets.csv`, `pseudo_arm.csv` (`ensemble_107_null.py`) |
| planted-effect values | printed by `pytest tests/test_ensemble_107.py -s` |
| 156 close ramp pairs, the two-host re-scoring | quoted from `PLAN_FROZEN.md`; not re-derived here |

All files are in `docs/data/ensemble_107/`.

[i107]: https://github.com/ProjectSidewalk/RampNet/issues/107
[prereg]: https://github.com/ProjectSidewalk/RampNet/issues/107#issuecomment-7687919378
[pr302]: https://github.com/ProjectSidewalk/RampNet/pull/302
