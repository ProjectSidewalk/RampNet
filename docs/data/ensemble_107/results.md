# Ensemble study of the two arms (#107): generated tables

Written by `scripts/analysis/ensemble_107.py`; do not edit. D = DINOv3 one-epoch seeds, V = ConvNeXt V2 one-epoch seeds. Values are pair max-F1 unless a table says otherwise.

**All-14 outcome: B.** Cross-arm pairs gained more from pairing than same-arm pairs; a mixed pair was not shown to beat two DINOv3 seeds. No next step.

## Endpoints and outcome

| pool | panos / GT | VV (36) | VD (25) | DD (3) | D_div [95% pano interval] | D_mix [95% pano interval] | outcome |
|---|---|---|---|---|---|---|---|
| all 14 | 2,539 / 7,627 | 0.8501 | 0.8670 | 0.8687 | +0.0075 [+0.0063, +0.0088] | -0.0018 [-0.0040, +0.0003] | B |
| open-rig 4 | 469 / 1,147 | 0.7017 | 0.7375 | 0.7468 | +0.0132 [+0.0085, +0.0171] | -0.0094 [-0.0179, -0.0031] | B |
| manual_gold | 1,000 / 3,919 | 0.9082 | 0.9191 | 0.9214 | +0.0043 [+0.0029, +0.0057] | -0.0023 [-0.0048, -0.0002] | I |
| other 9 | 1,070 / 2,561 | 0.8254 | 0.8443 | 0.8437 | +0.0098 [+0.0075, +0.0121] | +0.0007 [-0.0037, +0.0045] | B |

All 14 is the result. The other three pools are three extra chances at a letter.

| pool | outcome | sentence | notes |
|---|---|---|---|
| all 14 | B | Cross-arm pairs gained more from pairing than same-arm pairs; a mixed pair was not shown to beat two DINOv3 seeds. No next step. | none |
| open-rig 4 | B | Cross-arm pairs gained more from pairing than same-arm pairs; a mixed pair was not shown to beat two DINOv3 seeds. No next step. | none |
| manual_gold | I | This benchmark and these 12 checkpoints do not settle it. No next step. | none |
| other 9 | B | Cross-arm pairs gained more from pairing than same-arm pairs; a mixed pair was not shown to beat two DINOv3 seeds. No next step. | none |

## Gain of a pair over its own members

Mean over pairs of the pair's max-F1 minus that of its stronger member, then minus the average of its two members. Post hoc, from the values in `results.json`.

| pool | V+V, over the stronger | V+D, over the stronger | D+D, over the stronger | V+V, over the average | V+D, over the average | D+D, over the average |
|---|---|---|---|---|---|---|
| all 14 | +0.0024 | +0.0025 | +0.0031 | +0.0051 | +0.0123 | +0.0044 |
| open-rig 4 | +0.0016 | -0.0017 | +0.0039 | +0.0067 | +0.0202 | +0.0079 |
| manual_gold | +0.0004 | -0.0016 | -0.0001 | +0.0022 | +0.0058 | +0.0007 |
| other 9 | +0.0030 | +0.0057 | +0.0021 | +0.0078 | +0.0165 | +0.0053 |

## Seed consistency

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

## Sensitivity rows (all 14, point estimates)

| row | D_div | moved | D_mix | moved |
|---|---|---|---|---|
| primary: r_f = 13 px, raw mean | +0.0075 | | -0.0018 | |
| r_f = R/2 (11.264 px) | +0.0074 | -0.0002 | -0.0020 | -0.0002 |
| r_f = R (22.528 px) | +0.0077 | +0.0002 | -0.0017 | +0.0001 |
| rule U (max) | +0.0062 | -0.0013 | -0.0037 | -0.0019 |

## Joint-miss ratio at matched recall, and the placebo

| pool | R* | VV mean (range) | VD mean (range) | DD mean (range) | placebo runa_e1+V mean | inside the VV range |
|---|---|---|---|---|---|---|
| all 14 | 0.7765 | 3.779 (3.676 to 3.878) | 3.394 (3.316 to 3.476) | 3.699 (3.649 to 3.752) | 3.814 | yes |
| open-rig 4 | 0.5519 | 1.972 (1.928 to 2.027) | 1.791 (1.737 to 1.836) | 1.883 (1.845 to 1.910) | 1.981 | yes |
| manual_gold | 0.8752 | 6.499 (6.277 to 6.736) | 5.813 (5.605 to 5.982) | 6.392 (6.310 to 6.507) | 6.559 | yes |
| other 9 | 0.7220 | 3.024 (2.935 to 3.112) | 2.711 (2.642 to 2.794) | 2.991 (2.955 to 3.031) | 3.057 | yes |

## Side rows

| pool | single V mean | single D mean | released | seed-matched VD (2) | released+D (3) | minus DD | minus single D | runa_e1+V (9) | runa_e1+D (2) |
|---|---|---|---|---|---|---|---|---|---|
| all 14 | 0.8450 | 0.8644 | 0.8510 | 0.8659 | 0.8678 | -0.0009 | +0.0035 | 0.8532 | 0.8669 |
| open-rig 4 | 0.6950 | 0.7389 | 0.6957 | 0.7277 | 0.7356 | -0.0112 | -0.0033 | 0.7024 | 0.7315 |
| manual_gold | 0.9060 | 0.9207 | 0.9067 | 0.9192 | 0.9195 | -0.0019 | -0.0012 | 0.9083 | 0.9194 |
| other 9 | 0.8176 | 0.8384 | 0.8325 | 0.8433 | 0.8455 | +0.0018 | +0.0071 | 0.8324 | 0.8445 |

## Ensemble against a threshold move

Mean over pairs of the pair's max-F1 minus its stronger member's F1 at the highest threshold reaching the pair's recall; beside it, minus that member's own max-F1.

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

## Found by k of 9 V and j of 3 D, at each model's R* threshold

The D-only and V-only counts are not comparable: 3 models against 9.

**all 14, confirmed V2 detection** (2,357 GT ramps)

| V seeds that find it | 0 of 3 D | 1 of 3 D | 2 of 3 D | 3 of 3 D |
|---|---|---|---|---|
| 0 of 9 | 2 | 0 | 2 | 5 |
| 1 of 9 | 1 | 3 | 0 | 2 |
| 2 of 9 | 3 | 6 | 1 | 4 |
| 3 of 9 | 5 | 2 | 5 | 10 |
| 4 of 9 | 4 | 3 | 5 | 13 |
| 5 of 9 | 10 | 5 | 14 | 20 |
| 6 of 9 | 9 | 5 | 12 | 27 |
| 7 of 9 | 9 | 12 | 16 | 54 |
| 8 of 9 | 18 | 15 | 29 | 108 |
| 9 of 9 | 34 | 50 | 107 | 1727 |

**all 14, reviewer mark** (1,351 GT ramps)

| V seeds that find it | 0 of 3 D | 1 of 3 D | 2 of 3 D | 3 of 3 D |
|---|---|---|---|---|
| 0 of 9 | 678 | 73 | 46 | 18 |
| 1 of 9 | 61 | 26 | 14 | 16 |
| 2 of 9 | 39 | 10 | 11 | 10 |
| 3 of 9 | 23 | 12 | 13 | 13 |
| 4 of 9 | 22 | 7 | 10 | 13 |
| 5 of 9 | 14 | 8 | 8 | 20 |
| 6 of 9 | 8 | 7 | 9 | 22 |
| 7 of 9 | 8 | 5 | 10 | 16 |
| 8 of 9 | 9 | 7 | 5 | 28 |
| 9 of 9 | 6 | 3 | 10 | 33 |

**all 14, manual_gold** (3,919 GT ramps)

| V seeds that find it | 0 of 3 D | 1 of 3 D | 2 of 3 D | 3 of 3 D |
|---|---|---|---|---|
| 0 of 9 | 206 | 30 | 21 | 14 |
| 1 of 9 | 32 | 9 | 8 | 8 |
| 2 of 9 | 15 | 11 | 12 | 7 |
| 3 of 9 | 15 | 9 | 12 | 10 |
| 4 of 9 | 14 | 12 | 11 | 9 |
| 5 of 9 | 8 | 6 | 12 | 23 |
| 6 of 9 | 5 | 10 | 9 | 23 |
| 7 of 9 | 5 | 9 | 19 | 36 |
| 8 of 9 | 4 | 6 | 19 | 82 |
| 9 of 9 | 17 | 17 | 57 | 3087 |

**open-rig 4, confirmed V2 detection** (564 GT ramps)

| V seeds that find it | 0 of 3 D | 1 of 3 D | 2 of 3 D | 3 of 3 D |
|---|---|---|---|---|
| 0 of 9 | 1 | 0 | 0 | 0 |
| 1 of 9 | 0 | 2 | 0 | 0 |
| 2 of 9 | 0 | 3 | 1 | 0 |
| 3 of 9 | 0 | 1 | 0 | 2 |
| 4 of 9 | 2 | 1 | 3 | 3 |
| 5 of 9 | 1 | 1 | 6 | 6 |
| 6 of 9 | 2 | 1 | 2 | 4 |
| 7 of 9 | 1 | 6 | 4 | 15 |
| 8 of 9 | 3 | 7 | 5 | 34 |
| 9 of 9 | 13 | 19 | 50 | 365 |

**open-rig 4, reviewer mark** (583 GT ramps)

| V seeds that find it | 0 of 3 D | 1 of 3 D | 2 of 3 D | 3 of 3 D |
|---|---|---|---|---|
| 0 of 9 | 306 | 33 | 18 | 9 |
| 1 of 9 | 22 | 10 | 9 | 6 |
| 2 of 9 | 12 | 8 | 3 | 7 |
| 3 of 9 | 6 | 7 | 6 | 5 |
| 4 of 9 | 11 | 6 | 2 | 4 |
| 5 of 9 | 5 | 4 | 2 | 8 |
| 6 of 9 | 4 | 1 | 7 | 9 |
| 7 of 9 | 3 | 0 | 4 | 8 |
| 8 of 9 | 2 | 1 | 4 | 11 |
| 9 of 9 | 2 | 2 | 2 | 14 |
