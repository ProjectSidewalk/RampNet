# DINOv3-ConvNeXt as the RampNet backbone (#107)

**Status:** runs scored 2026-11-24 and 2026-11-25, written up 2026-12-13. The comparison specified
in advance was five epochs, per split, against Run A of [#84][i84]. No decision rule was written. The
one-epoch read was chosen after the epoch curve was seen, then repeated on two new seeds. The
analysis plan was amended on 2026-12-13, after a second critique and after the data were read (see
[What was specified in advance](#what-was-specified-in-advance)). **The default backbone is
unchanged, and this document makes no adoption decision.** The frozen-backbone arms of the issue (A2,
A3) were not run. Run, analysed and written up by Claude agents (Fable 5.2, Opus 5.5).

Scripts: `stage_two/run_train_dinov3_107.slurm` (training), `scripts/analysis/control263_score.slurm`
(scoring), `scripts/analysis/dinov3_107.py` (this read). Test: `tests/test_dinov3_107.py`. Every
result below is in `docs/data/dinov3_107/results.json`; the lettered tables are copied from
`docs/data/dinov3_107/results.md`. The test compares the tables and the takeaways' numbers with it.

## Key takeaways

> 1. **After five epochs, the budget specified in advance, the comparison is inconclusive: one seed
>    per arm.** On all 14 splits DINOv3 minus ConvNeXt V2 is -0.003 F1 at confidence 0.30 and -0.004
>    at max-F1, well inside the 95% band of +/-0.017 for two seeds of one recipe. DINOv3 is ahead on 7
>    of 14 splits at 0.30 and on 3 of 14 at max-F1. (Figure 1 right, Table A)
> 2. **After one epoch DINOv3 leads, and the lead is not a threshold effect.** All three DINOv3 runs
>    are above all ten one-epoch ConvNeXt V2 runs on all 14: +0.017 at 0.30, +0.019 at max-F1, +0.018
>    at the threshold each run picks for itself on sao_paulo. Giving every split equal weight, the gap
>    is +0.031. The gain is recall (0.807 to 0.845) at nearly equal precision (0.885 to 0.879). The
>    two later seeds were trained after the first result was seen, and the summaries were chosen after
>    all three were read, so this is a repeated observation, not a confirmatory test. (Figure 2,
>    Tables B to F)
> 3. **The lead is largest off Google Street View, with laurens_gsv as the exception.** The largest
>    gaps are laurens_mapillary (+0.14), laurens_gsv (+0.07) and morgantown (+0.05). Seed 42, whose
>    result prompted the other two runs, is the highest of the three on each. The two later seeds
>    alone give +0.114 on laurens_mapillary and +0.044 on the four open-rig splits (+0.050 with all
>    three), and the same +0.017 on all 14. Without the two Laurens splits the all-14 gap is +0.013.
>    On the three-split GSV tier the gap is +0.009 and no DINOv3 seed is above the best V2 run. (Table
>    G)
> 4. **Against the released checkpoint**, which is one hand-picked one-epoch run about 1.4 standard
>    deviations above its recipe's average, the mean DINOv3 run is ahead on the four open-rig splits
>    (+0.040), on all 14 (+0.011) and on manual_gold (+0.010), and level on the seven US splits
>    (+0.002) and the GSV tier (-0.005). (Table H)
> 5. **The comparison is of two arms as run, not of the backbone alone.** The DINOv3 runs also trained
>    on a different copy of the same training images, and the learning rate was never tuned for
>    DINOv3. The issue warned that a short budget favours the faster-converging pretraining. The
>    result has that shape, but these runs do not isolate it. (Table 2)

![Two panels with one row per benchmark split. Left: after one epoch the three DINOv3 runs lie to the
right of the range of ten ConvNeXt V2 runs on laurens_mapillary, laurens_gsv, morgantown and
manual_gold, and overlap it elsewhere. Right: after five epochs the difference between the two runs
lies inside the single-seed band on every split.](figures/dinov3_107/per_split.png)

**Figure 1. Is DINOv3 better, split by split?** F1 at confidence 0.30; panorama counts in brackets.
Left: every one-epoch run. Right: epoch 5 minus epoch 5, one run per arm at seed 42. The thin line
resamples panoramas and asks whether these two checkpoints differ on this benchmark. The blue band is
the 95% band for the difference between two training seeds of one recipe, borrowed from the one-epoch V2
seeds. LR 1e-5 in both arms, chosen for V2. Left, the released checkpoint is drawn above its row and Run
A below. Data: `docs/data/dinov3_107/figure_per_split.csv`.

## What was specified in advance

[The issue][i107] asked for F1 at a peak threshold of 0.30, single pass, "reported per-split, not
pooled", at the budget [#84][i84] settled on, against a control trained to the same epoch and "not the
released checkpoint". It set no pass mark. It named two risks: a short schedule "biases the
comparison" towards whichever pretraining converges faster, and an LR chosen for one backbone may not
suit the other.

The order in which the results were seen matters for how much they can carry (times are Pacific, from
`docs/data/dinov3_107/jobs.txt` and the dated JSONs):

| When | What was known or decided |
|---|---|
| 2026-11-19 | The five-epoch run (A1, seed 42) was launched. |
| 2026-11-24, morning | Epochs 1 to 4 of A1 and Run A were scored and read. DINOv3 was ahead most at epoch 1. |
| 2026-11-24, 15:25 | Epoch 5 was read: no lead left. |
| 2026-11-24, 18:10 | The nine V2 seeds were sent for scoring on the five splits they lacked, for a seed spread. |
| 2026-11-25, 04:31 | DINOv3 seeds 1 and 2 were launched, one epoch each, because of the epoch-1 result. No prediction was written down. |
| 2026-11-25, 15:17 | Both seeds were read. |
| 2026-12-09 | The pools "all 14 minus manual_gold", "all 14 minus Laurens", "GSV 4" and the leave-one-out were named. |
| 2026-12-13 | After a second critique: max-F1 beside every 0.30 number, the equal-weight split mean, the leave-one-out table, and Run A's epoch 1 counted among the V2 runs. Significance tests were dropped, because the pools and the metric were chosen after the runs were read. |

Table A and Table B are therefore the presentation the issue asked for. Everything pooled is descriptive.

## Design and inputs

**Runs.** Same head, loss, data split, augmentation (horizontal flip), batch size (16 panoramas per
optimizer step) and constant LR of 1e-5. One epoch is 9,378 steps over 150,063 panoramas.

**Table 1. Checkpoints.** The full hashes are in `results.json` (`provenance`).

| Label | Backbone | Seed | Epochs | Trained as | Checkpoint sha256 |
|---|---|---|---|---|---|
| `a1_e1` ... `a1_e5` | DINOv3 | 42 | 1 to 5 of 5 | klone job 43407603, 4 nodes x 4 A40 | `ec2a63d9`, `8e4b182f`, `b5d1a363`, `a608e8a1`, `0a287265` |
| `a1s1_e1` | DINOv3 | 1 | 1 | klone job 43527574, 1 node x 4 A100, gradient accumulation 4 | `a0500c73` |
| `a1s2_e1` | DINOv3 | 2 | 1 | klone job 43527575, 1 node x 4 A40, gradient accumulation 4 | `c3d32b86` |
| `runa_e1` ... `runa_e8` | ConvNeXt V2 | 42 | 1 to 8 of 8 | Run A of [#84][i84], 4 nodes x 4 GPUs | `e0231879` ... `6c8c2115` |
| `v2_s1` ... `v2_s9` | ConvNeXt V2 | 1 to 9 | 1 | [`seed_variance_51_135.md`](seed_variance_51_135.md), 4 nodes x 4 GPUs | `9245b674`, `cde8d889`, ... |
| `released` | ConvNeXt V2 | - | 1 | `projectsidewalk/rampnet-model` | - |

DINOv3 here is timm's `convnext_base.dinov3_lvd1689m` (Hub revision `8e953102`, 87.6 M parameters),
distilled from the DINOv3 ViT-7B. ConvNeXt V2 is the default, `convnextv2_base.fcmae_ft_in22k_in1k_384`.
The licence reading is on [the issue][verdict].

**The ten V2 runs.** The one-epoch comparison group is the nine seeds plus Run A at epoch 1. The LR
never changes in any run. The committed DINOv3 and seed-sweep logs print `LR schedule: constant (no
decay, as in the paper)`, and Run A was launched three days before `train.py` gained a schedule option
([`2cdb01cd`][c-2cdb]). So the first epoch of a longer run is a one-epoch run. Run A's epoch 1 and the
released checkpoint both sit high in the V2 group: 1.5 and 1.4 SDs above the nine seeds' mean on all 14.
That is not explained.

**Checked before spending compute:** both backbones give 1,024 channels at stride 32; the model refuses a
backbone whose pretraining mean and standard deviation differ from this repo's constants; a strict load
across the two backbones raises (`tests/test_model.py`).

**Table 2. What differs between the arms besides the backbone's name.**

| Difference | Which runs | Evidence on its size |
|---|---|---|
| Architecture, pretraining data and pretraining resolution change together: ConvNeXt V1 (no GRN, LayerScale on), distilled on LVD-1689M, against ConvNeXt V2, FCMAE then IN-22k then IN-1k at 384 | all | none; this is the arm |
| Copy of the training images. DINOv3 read `rampnet_dataset_v2`, the Hub parquet's own JPEG bytes ([`restage_263.md`](restage_263.md)). V2 read `rampnet_dataset`, written by a script that re-encodes each JPEG at quality 95. Same images, ids and order | every DINOv3 run against every V2 run | suggestive only: in [#263][i263], the same fine-tune recipe and seed on the two copies (also another commit and GPU) differed by -0.002 and -0.005 F1 at 0.30 for seed 1 (US pool, open-rig 4) and by +0.013 max-F1 on open-rig 4 for seed 2 ([`control_arm_263.md`](control_arm_263.md)). Nobody has measured which way the re-encode pushes a full epoch |
| GPU layout: 1 node x 4 with gradient accumulation, against 4 x 4 | DINOv3 seeds 1 and 2 | DINOv3 seed 42 ran at 4 x 4 and scores 0.8626 on all 14, against 0.8589 and 0.8625 |
| `train.py` commit: [`e3337dbd`][c-e333] for A1, August and September versions for V2 | all | the options added since are off by default, and the default path is pinned by `tests/test_train_augment_82.py` and `tests/test_train_lr_schedule.py` |
| GPU model, preemptions, checkpoint file kind, head initialisation, flip draws | varies | part of the seed spread |

**The epoch-5 resume.** A1 was requeued once, in epoch 5. Only the log of the resumed part is in the
repo; the evidence for epochs 1 to 4 is the `sacct` record and the checkpoint time stamps in
`docs/data/dinov3_107/run_dir_listing.txt`. The resumed log says `Resumed training from epoch 4,
global_step 41000, batch_idx 3488`; 4 x 9,378 + 3,488 = 41,000, and the run ended at step 46,890 = 5 x
9,378. The code restores the weights, optimizer, gradient scaler, step and sampler position. Only the
flip draws after the resume are re-drawn. Run A was requeued too, several times.

## Scoring

Every cache comes from one command, `operating_point_curve.py extract --score-floor 0.05
--min-distance 10`, in fp32 with no flip-TTA, on the 14 reviewed splits (2,539 panoramas, 7,627 ramps).
Detections are matched to ground truth by the repo's frozen matcher. "max-F1" is the best F1 over all
thresholds above the floor, so it does not depend on calibration.

- The DINOv3 runs, Run A and the released checkpoint were scored on klone. The nine V2 seeds were scored
  on makelab2 (nine splits, September 2026) and on klone (the other five, 2026-11-24).
- **Mixing the two hosts is safe here.** Two of the V2 seeds were re-scored on klone on the nine
  makelab2 splits, under a pass rule written beforehand. All 36 counts (tp, fp and fn at 0.30 and
  0.55) are identical, and so is max-F1 on every split.
- For the released checkpoint, the two hosts give the same peaks on the four splits cached since the
  2026-08-18 seam fix ([#132][i132]). The older makelab2 caches of that checkpoint miss peaks beside the
  360-degree seam (Table K), so this study uses its klone caches throughout.
- For 11 of the 16 checkpoints scored entirely on klone, the annapolis cache comes from an earlier
  submission that scored only that split (its split list was cut at the first comma).
- Every cache embeds the same ground truth, checked per split across all checkpoints and against
  `analysis_out/op_cache/`.

**Table K. The released checkpoint on two hosts.**

| split | panos | same peak count | peaks >= 0.30, makelab2 / klone | peaks >= 0.55, makelab2 / klone | makelab2 cache written after the extractor fix |
|---|---:|---:|---:|---:|---:|
| annapolis | 125 | 119 | 270 / 272 | 227 / 228 | no |
| bayonne | 125 | 125 | 212 / 212 | 150 / 150 | yes |
| bend | 110 | 103 | 307 / 314 | 257 / 263 | no |
| budapest_district5 | 125 | 82 | 291 / 302 | 189 / 190 | no |
| clovis | 125 | 110 | 203 / 206 | 164 / 165 | no |
| gainesville | 125 | 112 | 252 / 253 | 197 / 198 | no |
| juneau | 125 | 125 | 259 / 259 | 217 / 217 | yes |
| laurens_gsv | 86 | 86 | 161 / 161 | 111 / 111 | yes |
| laurens_mapillary | 94 | 94 | 153 / 153 | 111 / 111 | yes |
| manual_gold | 1000 | 910 | 3834 / 3868 | 3487 / 3507 | no |
| morgantown | 125 | 107 | 254 / 259 | 209 / 210 | no |
| paterson | 125 | 113 | 309 / 312 | 281 / 283 | no |
| richmond | 124 | 113 | 324 / 328 | 267 / 270 | no |
| sao_paulo | 125 | 109 | 320 / 320 | 228 / 228 | no |

## Results per split

**Budget: five epochs in Table A, one epoch in Table B. The
LR (1e-5) is the recipe's, chosen for ConvNeXt V2 and not tuned for DINOv3.**

**Table A. Five epochs, epoch 5 against epoch 5.** One run per arm, seed 42.

| split or pool | DINOv3 P / R / F1 at 0.30 | ConvNeXt V2 P / R / F1 at 0.30 | dF1 | 95%, panos only | single-seed band +/- | d max-F1 | its band +/- |
|---|---:|---:|---:|---:|---:|---:|---:|
| annapolis (Mapillary) | 0.905 / 0.813 / 0.8566 | 0.935 / 0.789 / 0.8561 | +0.0005 | [-0.0257, +0.0245] | 0.0474 | +0.0000 | 0.0449 |
| bayonne (Panoramax) | 0.718 / 0.525 / 0.6065 | 0.785 / 0.545 / 0.6431 | -0.0366 | [-0.0740, +0.0015] | 0.0874 | -0.0440 | 0.0456 |
| bend (GSV) | 0.877 / 0.786 / 0.8290 | 0.935 / 0.792 / 0.8576 | -0.0286 | [-0.0551, -0.0023] | 0.0348 | -0.0228 | 0.0244 |
| budapest_district5 (Mapillary) | 0.696 / 0.610 / 0.6501 | 0.667 / 0.607 / 0.6353 | +0.0148 | [-0.0298, +0.0579] | 0.0343 | +0.0088 | 0.0397 |
| clovis (Mapillary) | 0.808 / 0.841 / 0.8241 | 0.850 / 0.754 / 0.7989 | +0.0252 | [-0.0217, +0.0792] | 0.0856 | -0.0013 | 0.0827 |
| gainesville (GSV) | 0.829 / 0.750 / 0.7876 | 0.875 / 0.743 / 0.8032 | -0.0155 | [-0.0562, +0.0254] | 0.0673 | -0.0096 | 0.0461 |
| juneau (Mapillary) | 0.906 / 0.748 / 0.8192 | 0.923 / 0.727 / 0.8136 | +0.0056 | [-0.0208, +0.0312] | 0.0537 | -0.0022 | 0.0312 |
| laurens_gsv (GSV) | 0.926 / 0.686 / 0.7885 | 0.957 / 0.700 / 0.8084 | -0.0199 | [-0.0607, +0.0214] | 0.0797 | -0.0520 | 0.0243 |
| laurens_mapillary (Mapillary) | 0.916 / 0.610 / 0.7325 | 0.899 / 0.570 / 0.6978 | +0.0347 | [-0.0017, +0.0743] | 0.1452 | +0.0322 | 0.0804 |
| manual_gold (GSV) | 0.911 / 0.910 / 0.9105 | 0.923 / 0.906 / 0.9144 | -0.0039 | [-0.0092, +0.0011] | 0.0131 | -0.0019 | 0.0098 |
| morgantown (Mapillary) | 0.879 / 0.790 / 0.8323 | 0.907 / 0.768 / 0.8316 | +0.0007 | [-0.0315, +0.0337] | 0.0314 | -0.0097 | 0.0329 |
| paterson (GSV) | 0.900 / 0.727 / 0.8039 | 0.933 / 0.709 / 0.8058 | -0.0018 | [-0.0214, +0.0187] | 0.0342 | -0.0157 | 0.0252 |
| richmond (Mapillary) | 0.860 / 0.813 / 0.8358 | 0.880 / 0.803 / 0.8398 | -0.0040 | [-0.0298, +0.0220] | 0.0222 | -0.0020 | 0.0264 |
| sao_paulo (GSV) | 0.754 / 0.808 / 0.7801 | 0.789 / 0.758 / 0.7731 | +0.0069 | [-0.0281, +0.0423] | 0.0473 | +0.0132 | 0.0365 |
| all 14 | 0.880 / 0.822 / 0.8502 | 0.899 / 0.812 / 0.8536 | -0.0034 | [-0.0085, +0.0014] | 0.0165 | -0.0037 | 0.0154 |
| split mean (14) | 0.849 / 0.744 / 0.7898 | 0.875 / 0.727 / 0.7913 | -0.0016 | - | 0.0313 | -0.0076 | 0.0193 |
| open-rig 4 | 0.800 / 0.623 / 0.7006 | 0.805 / 0.614 / 0.6967 | +0.0040 | [-0.0144, +0.0219] | 0.0477 | +0.0016 | 0.0310 |
| GSV tier | 0.872 / 0.752 / 0.8078 | 0.917 / 0.746 / 0.8224 | -0.0146 | [-0.0298, +0.0013] | 0.0406 | -0.0135 | 0.0297 |
| GSV 4 | 0.880 / 0.741 / 0.8045 | 0.924 / 0.737 / 0.8200 | -0.0155 | [-0.0301, -0.0010] | 0.0388 | -0.0196 | 0.0196 |

The interval asks whether these two checkpoints differ on these panoramas. It excludes zero on bend and
on the GSV 4 pool, both in favour of ConvNeXt V2. The band is a 95% prediction interval for the
difference between two new seeds of one recipe: t(8) x √2 x the SD of the nine one-epoch V2 seeds. It
assumes that DINOv3 has V2's seed SD, and that five epochs give the same SD as one; neither was
measured. One of the 38 unadjusted comparisons in this table is outside the band, which is no more than
chance alone would give: laurens_gsv at max-F1, in favour of ConvNeXt V2. GSV 4, which contains that
split, is on the edge. (This band was corrected in review, after the data were read. It first used 1.96
where t(8) is 2.31, and then four were outside.) With one seed per arm, this budget neither shows nor
rules out a difference of the size seen at one epoch.

**Table B. One epoch, per split.** Three DINOv3 runs against ten ConvNeXt V2 runs. The last column gives
the gap at max-F1 and, in brackets, how many DINOv3 seeds are above the best V2 run.

| split | V2 mean (SD), 10 runs | V2 max | DINOv3 seeds 42 / 1 / 2 | gap of means | DINOv3 above V2 max | gap at max-F1 |
|---|---:|---:|---:|---:|---:|---:|
| annapolis (Mapillary) | 0.8547 (0.0137) | 0.8790 | 0.8763 / 0.8754 / 0.8849 | +0.0242 | 1 of 3 | +0.0188 (2 of 3) |
| bayonne (Panoramax) | 0.6193 (0.0266) | 0.6531 | 0.6464 / 0.6775 / 0.6719 | +0.0459 | 2 of 3 | +0.0350 (3 of 3) |
| bend (GSV) | 0.8593 (0.0101) | 0.8797 | 0.8585 / 0.8629 / 0.8694 | +0.0043 | 0 of 3 | +0.0057 (0 of 3) |
| budapest_district5 (Mapillary) | 0.6461 (0.0112) | 0.6609 | 0.6901 / 0.6408 / 0.6606 | +0.0177 | 1 of 3 | +0.0174 (1 of 3) |
| clovis (Mapillary) | 0.7975 (0.0276) | 0.8333 | 0.8273 / 0.8294 / 0.8250 | +0.0297 | 0 of 3 | +0.0324 (1 of 3) |
| gainesville (GSV) | 0.7870 (0.0219) | 0.8155 | 0.8015 / 0.8154 / 0.8213 | +0.0257 | 1 of 3 | +0.0315 (3 of 3) |
| juneau (Mapillary) | 0.8159 (0.0159) | 0.8394 | 0.8387 / 0.8551 / 0.8290 | +0.0250 | 1 of 3 | +0.0221 (3 of 3) |
| laurens_gsv (GSV) | 0.7500 (0.0243) | 0.7812 | 0.8494 / 0.8241 / 0.7833 | +0.0690 | 3 of 3 | +0.0413 (3 of 3) |
| laurens_mapillary (Mapillary) | 0.6273 (0.0456) | 0.7198 | 0.8146 / 0.7476 / 0.7353 | +0.1385 | 3 of 3 | +0.1352 (3 of 3) |
| manual_gold (GSV) | 0.9030 (0.0039) | 0.9068 | 0.9116 / 0.9109 / 0.9168 | +0.0102 | 3 of 3 | +0.0146 (3 of 3) |
| morgantown (Mapillary) | 0.8221 (0.0111) | 0.8405 | 0.8885 / 0.8691 / 0.8566 | +0.0493 | 3 of 3 | +0.0472 (3 of 3) |
| paterson (GSV) | 0.8109 (0.0100) | 0.8245 | 0.8128 / 0.8159 / 0.8067 | +0.0009 | 0 of 3 | +0.0014 (0 of 3) |
| richmond (Mapillary) | 0.8491 (0.0072) | 0.8581 | 0.8558 / 0.8325 / 0.8383 | -0.0069 | 0 of 3 | -0.0101 (0 of 3) |
| sao_paulo (GSV) | 0.7797 (0.0154) | 0.8000 | 0.7736 / 0.7733 / 0.7986 | +0.0022 | 0 of 3 | +0.0059 (0 of 3) |

The DINOv3 mean is above the V2 mean on 13 of 14 splits, at 0.30 and at max-F1; richmond is the
exception. All three seeds are above all ten V2 runs on four splits at 0.30 (laurens_gsv,
laurens_mapillary, manual_gold, morgantown) and on seven at max-F1 (those four, bayonne, gainesville and
juneau).

## The one-epoch lead

![Six small panels, one per group of splits, showing every one-epoch run as a point at confidence 0.30
and at its best threshold. The three DINOv3 triangles are above all ten ConvNeXt V2 points in every
panel except the GSV tier, where they sit inside the spread of the V2
points.](figures/dinov3_107/one_epoch_pools.png)

**Figure 2. How does the DINOv3 lead compare with the spread between training runs?** Each point is one
trained model. Every panel spans the same F1 range, so heights compare across panels. Data:
`docs/data/dinov3_107/figure_one_epoch_pools.csv`.

**Pools.** Every pool adds up true positives, false positives and misses over its panoramas, so large
splits weigh more: manual_gold is 51% of the ramps in "all 14". The "split mean (14)" is the plain average
of the 14 per-split values. These two are the summaries; the rest are descriptive.

| pool | splits | panos | GT ramps | manual_gold share of GT |
|---|---:|---:|---:|---:|
| all 14 | 14 | 2,539 | 7,627 | 51% |
| all 14 minus manual_gold | 13 | 1,539 | 3,708 | 0% |
| all 14 minus Laurens | 12 | 2,359 | 7,158 | 55% |
| all 14 minus manual_gold minus Laurens | 11 | 1,359 | 3,239 | 0% |
| open-rig 4 | 4 | 469 | 1,147 | 0% |
| open-rig 4 minus laurens_mapillary | 3 | 375 | 898 | 0% |
| open-rig 3 | 3 | 344 | 847 | 0% |
| GSV tier | 3 | 360 | 994 | 0% |
| GSV 4 | 4 | 446 | 1,214 | 0% |
| US pooled | 9 | 1,078 | 2,606 | 0% |
| US7 | 7 | 859 | 2,060 | 0% |
| manual_gold | 1 | 1,000 | 3,919 | 100% |

Open-rig 4 is laurens_mapillary, bayonne, juneau and budapest_district5. Open-rig 3 leaves out
budapest_district5, whose labels are rated low confidence. The GSV tier is bend, paterson and
gainesville, and GSV 4 adds laurens_gsv.

**Table C. One epoch, summaries and pools, F1 at 0.30.**

| pool | V2 mean (SD), 10 runs | V2 max | DINOv3 seeds 42 / 1 / 2 | gap of means | DINOv3 above V2 max |
|---|---:|---:|---:|---:|---:|
| all 14 | 0.8440 (0.0054) | 0.8512 | 0.8626 / 0.8589 / 0.8625 | +0.0174 | 3 of 3 |
| split mean (14) | 0.7801 (0.0102) | 0.7974 | 0.8175 / 0.8093 / 0.8070 | +0.0311 | 3 of 3 |
| all 14 minus manual_gold | 0.7769 (0.0090) | 0.7909 | 0.8090 / 0.8018 / 0.8011 | +0.0271 | 3 of 3 |
| all 14 minus Laurens | 0.8526 (0.0047) | 0.8580 | 0.8645 / 0.8632 / 0.8684 | +0.0128 | 3 of 3 |
| all 14 minus manual_gold minus Laurens | 0.7881 (0.0078) | 0.7972 | 0.8060 / 0.8040 / 0.8066 | +0.0174 | 3 of 3 |
| open-rig 4 | 0.6817 (0.0142) | 0.7148 | 0.7426 / 0.7278 / 0.7237 | +0.0496 | 3 of 3 |
| open-rig 4 minus laurens_mapillary | 0.6948 (0.0125) | 0.7135 | 0.7242 / 0.7229 / 0.7207 | +0.0278 | 3 of 3 |
| open-rig 3 | 0.6956 (0.0180) | 0.7394 | 0.7627 / 0.7614 / 0.7476 | +0.0616 | 3 of 3 |
| GSV tier | 0.8206 (0.0122) | 0.8357 | 0.8248 / 0.8315 / 0.8319 | +0.0087 | 0 of 3 |
| GSV 4 | 0.8088 (0.0119) | 0.8235 | 0.8291 / 0.8302 / 0.8236 | +0.0188 | 3 of 3 |
| US pooled | 0.8103 (0.0105) | 0.8244 | 0.8419 / 0.8360 / 0.8323 | +0.0264 | 3 of 3 |
| US7 | 0.8279 (0.0095) | 0.8394 | 0.8453 / 0.8425 / 0.8428 | +0.0157 | 3 of 3 |
| manual_gold | 0.9030 (0.0039) | 0.9068 | 0.9116 / 0.9109 / 0.9168 | +0.0102 | 3 of 3 |

With an equal-variance t interval, the gap on all 14 is +0.0174 [+0.0103, +0.0245], and on the split
mean +0.0311 [+0.0173, +0.0450]. They are descriptive: both summaries were chosen after the runs were
read. Each kind of interval here holds something fixed: the t interval varies the training seed over the
same 2,539 panoramas and assumes one seed SD for both arms, and the bootstrap varies the panoramas for
the same trained models. Nothing covers both, so both are too narrow.

**On the summaries, the lead is not an operating-point effect.** A fixed threshold of 0.30 could favour
the model whose scores happen to suit it, so Table D repeats the comparison with three other ways of
setting the threshold. On both summaries the gap is about the same at each run's own best threshold and
at the threshold each run picks on sao_paulo, and at least twice as large at 0.55, the stricter
production threshold.

**Table D. Four ways of setting the threshold.** Gap of means, and how many DINOv3 seeds are above the
best V2 run.

| pool | 0.30 | max-F1 | chosen on sao_paulo | 0.55 |
|---|---:|---:|---:|---:|
| all 14 | +0.0174 (3 of 3) | +0.0188 (3 of 3) | +0.0179 (3 of 3) | +0.0369 (3 of 3) |
| split mean (14) | +0.0311 (3 of 3) | +0.0285 (3 of 3) | +0.0283 (3 of 3) | +0.0644 (3 of 3) |
| open-rig 4 | +0.0496 (3 of 3) | +0.0434 (3 of 3) | +0.0417 (2 of 3) | +0.0838 (2 of 3) |
| GSV tier | +0.0087 (0 of 3) | +0.0101 (0 of 3) | +0.0134 (0 of 3) | +0.0461 (3 of 3) |
| US7 | +0.0157 (3 of 3) | +0.0168 (3 of 3) | +0.0157 (3 of 3) | +0.0426 (3 of 3) |
| manual_gold | +0.0102 (3 of 3) | +0.0146 (3 of 3) | +0.0130 (3 of 3) | +0.0215 (3 of 3) |

**Same seed against same seed.** A pair shares the order of the training panoramas; every difference in
Table 2 remains. The gap is positive for all three pairs on both summaries, and slightly negative at
0.30 for all three on the GSV tier. For the seed-42 pair on all 14 the panorama bootstrap gives +0.0118
[+0.0066, +0.0170].

**Table E. Same-seed pairs.** DINOv3 minus ConvNeXt V2, at 0.30 and at max-F1.

| pool | seed 42: 0.30, max-F1 | seed 1: 0.30, max-F1 | seed 2: 0.30, max-F1 |
|---|---:|---:|---:|
| all 14 | +0.0118, +0.0155 | +0.0169, +0.0198 | +0.0143, +0.0132 |
| split mean (14) | +0.0237, +0.0228 | +0.0335, +0.0245 | +0.0219, +0.0241 |
| open-rig 4 | +0.0506, +0.0457 | +0.0495, +0.0479 | +0.0458, +0.0401 |
| GSV tier | -0.0057, +0.0022 | -0.0014, -0.0002 | -0.0038, -0.0020 |
| US7 | +0.0058, +0.0104 | +0.0106, +0.0103 | +0.0051, +0.0028 |
| manual_gold | +0.0061, +0.0130 | +0.0106, +0.0151 | +0.0101, +0.0117 |

**Table F. One epoch, precision and recall at 0.30.** Means of the runs.

| pool | V2 P, 10 runs | DINOv3 P | dP | V2 R, 10 runs | DINOv3 R | dR |
|---|---:|---:|---:|---:|---:|---:|
| all 14 | 0.8846 | 0.8790 | -0.0056 | 0.8073 | 0.8447 | +0.0374 |
| split mean (14) | 0.8546 | 0.8507 | -0.0039 | 0.7269 | 0.7823 | +0.0555 |
| open-rig 4 | 0.7988 | 0.8088 | +0.0101 | 0.5963 | 0.6687 | +0.0724 |
| GSV tier | 0.8996 | 0.8714 | -0.0281 | 0.7550 | 0.7914 | +0.0364 |
| US7 | 0.8773 | 0.8649 | -0.0124 | 0.7843 | 0.8236 | +0.0393 |
| manual_gold | 0.9125 | 0.9107 | -0.0018 | 0.8938 | 0.9157 | +0.0219 |

**What thirteen runs can support.** Three DINOv3 seeds are few. The pools overlap (laurens_mapillary is
in all 14, in open-rig 4 and in US pooled), and nothing is corrected for looking at several. sao_paulo
is a development split only for the sao_paulo-selected columns.

**The parity protocol.** [`seed_variance_51_135.md`](seed_variance_51_135.md) reads models at the
threshold each selects on sao_paulo, averaged over the seven US splits (US7). On that scale the nine V2
seeds average 0.8227 (SD 0.0094) and the three DINOv3 seeds 0.8431. The thresholds are in Table J.

**Table J. Parity protocol.**

| run | threshold chosen on sao_paulo | US7 macro F1 |
|---|---:|---:|
| v2_s1 | 0.45 | 0.8188 |
| v2_s2 | 0.40 | 0.8340 |
| v2_s3 | 0.40 | 0.8124 |
| v2_s4 | 0.30 | 0.8247 |
| v2_s5 | 0.40 | 0.8290 |
| v2_s6 | 0.25 | 0.8254 |
| v2_s7 | 0.35 | 0.8050 |
| v2_s8 | 0.40 | 0.8322 |
| v2_s9 | 0.35 | 0.8232 |
| runa_e1 | 0.30 | 0.8392 |
| a1_e1 | 0.55 | 0.8419 |
| a1s1_e1 | 0.45 | 0.8441 |
| a1s2_e1 | 0.30 | 0.8432 |
| released | 0.30 | 0.8409 |
| nine V2 seeds, mean (SD) | - | 0.8227 (0.0094) |
| three DINOv3 seeds, mean (SD) | - | 0.8431 (0.0011) |

## Where the gain is

**Table G. What each group of splits contributes.** One-epoch gap of means, and how many DINOv3 seeds
are above the best V2 run. The last column leaves out seed 42, whose result prompted the other two runs.

| pool | gap at 0.30 | gap at max-F1 | at 0.30, seeds 1 and 2 only |
|---|---:|---:|---:|
| all 14 | +0.0174 (3 of 3) | +0.0188 (3 of 3) | +0.0167 |
| all 14 minus manual_gold | +0.0271 (3 of 3) | +0.0263 (3 of 3) | +0.0246 |
| all 14 minus Laurens | +0.0128 (3 of 3) | +0.0148 (3 of 3) | +0.0132 |
| all 14 minus manual_gold minus Laurens | +0.0174 (3 of 3) | +0.0175 (3 of 3) | +0.0172 |
| open-rig 4 | +0.0496 (3 of 3) | +0.0434 (3 of 3) | +0.0440 |
| open-rig 4 minus laurens_mapillary | +0.0278 (3 of 3) | +0.0204 (3 of 3) | +0.0270 |
| open-rig 3 | +0.0616 (3 of 3) | +0.0563 (3 of 3) | +0.0589 |
| GSV tier | +0.0087 (0 of 3) | +0.0101 (0 of 3) | +0.0111 |
| GSV 4 | +0.0188 (3 of 3) | +0.0181 (3 of 3) | +0.0181 |

- **The Laurens splits contribute most per panorama, but not all of it.** They are 180 of 2,539
  panoramas. Removing both takes the all-14 gap from +0.017 to +0.013. Removing laurens_mapillary takes
  the open-rig gap from +0.050 to +0.028. All three seeds stay above the best V2 run in both cases.
- **manual_gold dilutes the all-14 gap.** It is the benchmark's only split drawn from the training
  distribution, every model scores about 0.90 on it, and without it the gap is +0.027.
- **The GSV tier does not separate.** The gap is +0.009 with no DINOv3 seed above the best V2 run. Adding
  laurens_gsv makes it +0.019 with all three above, so that reading rests on one split of 86 panoramas.
- Dropping the panoramas that were sampled for review because the released model scored highest on them
  does not change the picture (`results.json`, `unbiased`).

The plan of 2026-12-09 chose this section's wording by a cutoff (all three seeds above the V2 maximum,
or not). It would have said "not concentrated in Laurens", "the open-rig lead holds without Laurens" and
"the GSV lead depends on Laurens". The table replaced it, because it shows how much each group moves the
gap.

**Which ramps.** On laurens_mapillary, the split with the largest gap and therefore not a typical one,
Table L counts the 249 ramps by how many runs find each. 17 ramps are found by all three DINOv3 seeds and
by at most one of nine V2 seeds. One is found by at least eight V2 seeds and by no DINOv3 seed. 55 are
found by no run. The extra recall does not come with extra false positives on this split (Table M).

**Table L. laurens_mapillary: how many runs find each ramp**, at 0.30.

| found by | V2 0 of 9 | V2 1 of 9 | V2 2 of 9 | V2 3 of 9 | V2 4 of 9 | V2 5 of 9 | V2 6 of 9 | V2 7 of 9 | V2 8 of 9 | V2 9 of 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DINOv3 0 of 3 | 55 | 5 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 1 |
| DINOv3 1 of 3 | 11 | 3 | 3 | 0 | 0 | 3 | 2 | 0 | 1 | 1 |
| DINOv3 2 of 3 | 9 | 1 | 2 | 2 | 1 | 1 | 0 | 1 | 1 | 4 |
| DINOv3 3 of 3 | 12 | 5 | 7 | 1 | 6 | 4 | 7 | 8 | 13 | 76 |

**Table M. laurens_mapillary: true and false positives at 0.30.**

| count | DINOv3 s42 | DINOv3 s1 | DINOv3 s2 | V2 s1 | V2 s2 | V2 s3 | V2 s4 | V2 s5 | V2 s6 | V2 s7 | V2 s8 | V2 s9 | Run A e1 | released |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TP | 178 | 157 | 150 | 99 | 119 | 125 | 118 | 149 | 121 | 116 | 130 | 122 | 137 | 131 |
| FP | 10 | 14 | 9 | 15 | 20 | 39 | 16 | 16 | 16 | 9 | 36 | 22 | 18 | 17 |

![Contact sheet of 12 numbered street-level crops, each with a ring on a curb ramp that all three DINOv3
runs find and at most one of nine ConvNeXt V2 runs finds.](figures/dinov3_107/examples_dinov3_only.jpg)

**Figure 3. Ramps that only DINOv3 finds.** 12 of the 17, drawn with a fixed seed. The other splits were
not counted. In crops 4, 10 and 11 leaves or shade hide most of the ramp, so some of the extra hits may
be on marginal labels. Images: GIS_ISG / Mapillary, CC BY-SA 4.0.

![One street-level crop with a ring on a curb ramp that at least eight of nine ConvNeXt V2 runs find and
no DINOv3 run finds.](figures/dinov3_107/examples_v2_only.jpg)

**Figure 4. The one ramp that goes the other way.** Same rule, reversed. Image: GIS_ISG / Mapillary, CC
BY-SA 4.0. The pano, position and image hash of every crop are in
`docs/data/dinov3_107/figure_examples.csv`.

## Against the released checkpoint

The issue says the released model is "a valid budget-matched control at 1 epoch and nothing more". It is
one run, picked by hand, so this table compares an average with a selected run.

**Table H. Against the released checkpoint.** F1 at 0.30; the last column is at max-F1.

| pool | released | released, SDs above the nine V2 seeds | DINOv3 mean | DINOv3 minus released | DINOv3 seeds above it | minus released, max-F1 |
|---|---:|---:|---:|---:|---:|---:|
| all 14 | 0.8501 | +1.35 | 0.8613 | +0.0113 | 3 of 3 | +0.0133 |
| split mean (14) | 0.7933 | +1.53 | 0.8113 | +0.0180 | 3 of 3 | +0.0174 |
| all 14 minus manual_gold | 0.7896 | +1.67 | 0.8040 | +0.0144 | 3 of 3 | +0.0158 |
| all 14 minus Laurens | 0.8578 | +1.26 | 0.8654 | +0.0076 | 3 of 3 | +0.0099 |
| all 14 minus manual_gold minus Laurens | 0.7995 | +1.65 | 0.8056 | +0.0060 | 3 of 3 | +0.0074 |
| open-rig 4 | 0.6910 | +0.72 | 0.7313 | +0.0403 | 3 of 3 | +0.0433 |
| open-rig 4 minus laurens_mapillary | 0.6986 | +0.29 | 0.7226 | +0.0240 | 3 of 3 | +0.0250 |
| open-rig 3 | 0.7032 | +0.45 | 0.7572 | +0.0540 | 3 of 3 | +0.0454 |
| GSV tier | 0.8346 | +1.21 | 0.8294 | -0.0052 | 0 of 3 | +0.0001 |
| GSV 4 | 0.8229 | +1.30 | 0.8276 | +0.0047 | 3 of 3 | +0.0075 |
| US pooled | 0.8254 | +1.69 | 0.8367 | +0.0114 | 3 of 3 | +0.0136 |
| US7 | 0.8417 | +1.65 | 0.8435 | +0.0019 | 3 of 3 | +0.0043 |
| manual_gold | 0.9033 | +0.16 | 0.9131 | +0.0098 | 3 of 3 | +0.0140 |

On the GSV tier, the kind of imagery most Project
Sidewalk cities use, there is no margin: -0.005 at 0.30 and 0.000 at max-F1.

## The epoch curve

![Four panels of F1 against training epoch. The DINOv3 line starts above the ConvNeXt V2 line at epoch 1
on all 14, the split mean and open-rig 4, and the lines meet by epoch 5. On the GSV tier they cross
several times.](figures/dinov3_107/epoch_curve.png)

**Figure 5. Does the lead last with more training?** One seed per line; every panel spans 0.15 F1. Solid
lines are F1 at 0.30, dashed lines F1 at the best threshold. Data:
`docs/data/dinov3_107/figure_epoch_curve.csv`.

**Table I. Epoch by epoch, DINOv3 minus ConvNeXt V2.** Seed 42, one run per arm, at 0.30 and at max-F1.

| pool | e1: 0.30, max-F1 | e2: 0.30, max-F1 | e3: 0.30, max-F1 | e4: 0.30, max-F1 | e5: 0.30, max-F1 |
|---|---:|---:|---:|---:|---:|
| all 14 | +0.0118, +0.0155 | -0.0001, +0.0012 | +0.0054, +0.0051 | +0.0101, +0.0108 | -0.0034, -0.0037 |
| split mean (14) | +0.0237, +0.0228 | +0.0074, +0.0047 | +0.0093, +0.0100 | +0.0237, +0.0119 | -0.0016, -0.0076 |
| open-rig 4 | +0.0506, +0.0457 | +0.0277, +0.0275 | +0.0146, +0.0246 | +0.0260, +0.0176 | +0.0040, +0.0016 |
| GSV tier | -0.0057, +0.0022 | -0.0156, -0.0164 | -0.0023, +0.0011 | +0.0214, +0.0121 | -0.0146, -0.0135 |
| manual_gold | +0.0061, +0.0130 | -0.0036, +0.0018 | +0.0031, +0.0020 | -0.0002, +0.0006 | -0.0039, -0.0019 |

On all 14, the split mean and open-rig 4, A1 is best at epoch 1 and Run A at epoch 3, at 0.30 and at
max-F1, and both lose F1 after that. The differences go up and down, and with one seed per arm no trend
is claimed. If each arm instead uses its epoch of lowest validation loss (3 for A1, 5 for Run A), DINOv3
is +0.0075 [+0.0026, +0.0124] ahead on all 14 and +0.0245 [+0.0062, +0.0424] on open-rig 4, panoramas
resampled only. Run A's lowest-loss epoch is read from its logs; A1's from the time stamp of its
`best_model.pth`, which is that of its epoch-3 checkpoint.

## What this does not show, and what a swap would need

- **The backbone's own effect.** Table 2 lists what else differs. Two V2 runs on the DINOv3 runs' data
  copy and GPU layout would settle the largest item (about 30 to 50 GPU-hours).
- **The best DINOv3 can do.** The LR was never tuned for it.
- **Anything about five epochs across seeds.** More five-epoch seeds would cost about 150 GPU-hours each.
- **Whether frozen DINOv3 features suffice** (arms A2 and A3 of the issue).
- **Independent evidence.** The benchmark has been read many times, one person labelled it, and
  that person rated the budapest_district5 labels low confidence and the bayonne labels medium.
- **A threshold that transfers.** The threshold a run picks on sao_paulo (125 panoramas, 281 ramps) ranges
  from 0.30 to 0.65 across the DINOv3 runs. At epoch 5 A1 picks 0.65, which costs it 0.013 on all 14 against
  its score at 0.30. A swap would have to re-derive both production thresholds (0.30 and 0.55) on more data.
- **Plumbing.** `scripts/export_hf_model.py` cannot export this backbone yet, and the labeler pins a model
  revision. Training used timm 1.0.28; `environment.lock.yml` pins 1.0.15, which does not have this
  backbone's configuration.

## Note on #263 Phase 1

The DINOv3 backbone is ConvNeXt V1 and has no GlobalResponseNorm (GRN), which the [Phase 1
plan](detector_phase1_263.md) lists as an unmeasured risk of its horizon strip. Nothing in this study
measures strip against full panorama, and the missing GRN is not offered as the reason for the lead.

Phase 1 stays on ConvNeXt V2 as written. This result is a reason to rerun this comparison with the
training-data copy matched before Phase 1's decision point.

## Compute

210.82 GPU-hours on klone's free partitions, $0: 194.21 for the three training runs, 16.35 for scoring,
0.26 for the smoke test. The per-job table is in [`compute_cost.md`](compute_cost.md).

## Where each number lives

| Number | `results.json` key | Caches or logs |
|---|---|---|
| Table A, Figure 1 right | `five_epochs`, `paired`, `checkpoints` | `docs/data/dinov3_107/caches/{a1_e5,runa_e5}/` |
| Tables B, C, D, G, Figures 1 left and 2 | `one_epoch`, `leave_one_out`, `per_split_counts` | `docs/data/dinov3_107/caches/`, `docs/data/dinov3_107/caches_seedvar/`, `docs/data/seed_variance_51_135/rampnet_s*/` |
| Intervals on the two summaries | `summary_intervals` | same |
| Tables E, F | `seed_matched`, `one_epoch_pr` | same |
| Table H | `one_epoch` | same, and `analysis_out/control_arm_263/caches/released/` |
| Table I, Figure 5, lowest-loss pair | `epoch_gaps`, `checkpoints`, `paired` | `docs/data/dinov3_107/caches/` |
| Table J, selected thresholds | `parity_protocol`, `checkpoints` | same as Table B |
| Table K, host checks | `determinism` | `analysis_out/op_cache/`, `docs/data/dinov3_107/caches_x1lite/` |
| Tables L, M, Figures 3 and 4 | `found_by` | caches of laurens_mapillary |
| Resume, LR and validation-loss facts | `audits` | `docs/data/dinov3_107/trainlogs/`, `docs/data/seed_variance_51_135/klone_slurm_out/`, `stage_two/run_a_84_events/` |
| Hashes, job ids, GPU per split | `provenance` | `docs/data/dinov3_107/scorelogs/`, `docs/data/dinov3_107/ckpt_SHA256SUMS.txt` |
| GPU-hours | `analysis_out/compute_log.jsonl` | `docs/data/compute/sacct_klone_2026-12-13_dinov3_107.txt` (columns reordered; see [`compute_cost.md`](compute_cost.md)) |

`tests/test_dinov3_107.py` recomputes every key except `paired` (the bootstrap) and compares tables A to
M, the takeaways' numbers and the main intervals with this document. `dinov3_107.py --check` recomputes
`paired` too. The two scripts first used on klone are in `docs/data/dinov3_107/klone_exploratory/` and give
byte-identical output on the committed caches.

## Replication

**(a) The numbers, from a clean checkout.** CPU only, a few minutes, no network.

```bash
python scripts/analysis/dinov3_107.py --check      # results.json, results.md and the CSVs
python scripts/analysis/dinov3_107.py figures      # Figures 1, 2 and 5
python scripts/analysis/dinov3_107.py figures --examples --panos <folder>   # Figures 3 and 4
pytest tests/test_dinov3_107.py
```

`--panos` is the folder of laurens_mapillary panoramas of the benchmark bundle; each file is checked against
`benchmark/laurens_mapillary/imagery_manifest.json`. Without it the sheets are skipped. The committed
outputs were written with Python 3.12.10, numpy 2.5.1, scikit-image 0.26.0 and matplotlib 3.11.1 on Windows.
The images are regenerated, not compared byte for byte. The bootstrap uses 2,000 draws with seed 82. The
sha256 of every input in the folder is in `docs/data/dinov3_107/SHA256SUMS`.

**(b) The caches, from the checkpoints.** One 24 GB or larger GPU, 25 to 49 minutes per checkpoint for
all 14 splits. The jobs ran Python 3.10, torch 2.6.0 and timm 1.0.28 from a clone at
[`bbbe0242`][c-bbbe]:

```bash
RAMPNET_ENV=<conda prefix> CKPTS=<folder of label.pth> LABELS=a1_e1 OUT=<caches> \
    RAMPNET_BACKBONE=convnext_base.dinov3_lvd1689m \
    sbatch --export=ALL scripts/analysis/control263_score.slurm
```

Set a list of splits in the environment (`SPLITS=a,b,c`), never inside `--export`, which cuts it at the
first comma. GPU type per split is in `provenance`. Unset `RAMPNET_BACKBONE` afterwards:
`KeypointModel()` and `train.py` both follow it, and a fresh training run would do so without an error.

**(c) The checkpoints.** The data copy was made by `stage_two/run_download_dataset_107.slurm` and
`scripts/restage_from_parquet.py` (dataset revision `ee882e3f`). The training copy on klone's scratch is
deleted after 21 days, so a new run starts there.

```bash
RAMPNET_ENV=<conda prefix> sbatch --chdir=<run dir> stage_two/run_train_dinov3_107.slurm     # A1, five epochs
RAMPNET_ENV=<conda prefix> RAMPNET_EPOCHS=1 MAX_STEPS=9378 SEED=1 CKPT_INTERVAL=2000 \
    sbatch --chdir=<run dir> --nodes=1 --time=12:00:00 stage_two/run_train_dinov3_107.slurm  # a one-epoch seed
```

Training is not deterministic, so a new run gives different weights. The hashes in Table 1 and the committed
caches are the lasting record. The checkpoints are on the lab's klone volume, in the run folders
`rampnet_dinov3_107{,_s1,_s2}/checkpoints/`, and are not on the Hugging Face Hub.

[i84]: https://github.com/ProjectSidewalk/RampNet/issues/84
[i107]: https://github.com/ProjectSidewalk/RampNet/issues/107
[i132]: https://github.com/ProjectSidewalk/RampNet/issues/132
[i263]: https://github.com/ProjectSidewalk/RampNet/issues/263
[verdict]: https://github.com/ProjectSidewalk/RampNet/issues/107#issuecomment-7029291509
[c-2cdb]: https://github.com/ProjectSidewalk/RampNet/commit/2cdb01cd
[c-e333]: https://github.com/ProjectSidewalk/RampNet/commit/e3337dbd72c8147367011ae27fc093198ae30796
[c-bbbe]: https://github.com/ProjectSidewalk/RampNet/commit/bbbe0242f7c5e61460befb3a8e0213e001009136
