# openrig: the next training run for curb-ramp recall on open imagery (2026-12-23/24)

Branch `overnight/openrig`, local only, nothing pushed. No training run was submitted.

## Decision

**Launch no curb-ramp training run now.** The lab already owns the largest open-imagery gain on record: the
one-epoch DINOv3 RampNet, trained but not adopted (recall +.045 to +.101 at threshold 0.30, F1 +.044 to +.059,
all three seeds). Adopt that first, after one read on a fresh reviewed open-imagery town.

The best training candidate was built and tested to the point of one command, then rejected on its own evidence:
its labels are almost entirely ramps that DINOv3 already reports.

## 1. What has been tried

Open-rig 3 = laurens_mapillary, bayonne, juneau (pooled, 344 panos). F1 at threshold 0.30 unless noted.

| lever | measured effect [95% interval] | where it stands |
|---|---|---|
| **Backbone (DINOv3-ConvNeXt, one epoch, 3 seeds)** | open-rig 3 vs released: recall +.101 / +.091 / +.045, F1 +.059 [+.036,+.083] / +.058 [+.033,+.082] / +.044 [+.021,+.068]; GSV about equal | the only large gain on record. Trained already, not adopted; the default is still ConvNeXt V2 |
| More GSV-only fine-tuning (2,000 steps, LR 1e-5) | open-rig 4 max-F1 -.004 [-.015,+.004]; laurens_mapillary **-.050** [-.073,-.025] | no gain. It is the control every other arm must beat |
| More epochs, augmentation | flat after epoch 1; augmentation shows no transfer gain | closed |
| Resolution, two-scale, road band | far recall up, 0-8 m recall .841 to .611; two-scale no better than a threshold; band: no F1 gain | the open-rig deficit is near field, so zoom is not expected to fix it |
| Second-pass validator (fused, fitted on sao_paulo) | recall at matched precision: open pool +.024 [+.002,+.054], GoPro Max pair +.096 [+.042,+.143] | on the released model; tonight's DINOv3 numbers are in section 5. Needs a second model at run time |
| Threshold | released, leave-one-rig-out thresholds: recall +.069 [+.051,+.087] for precision -.087; F1 +.010 [-.007,+.026] | moves along the curve, does not lift it |
| V2 + DINOv3 ensemble | not shown to beat a second DINOv3 seed | closed |
| Multi-view mined positives (Richmond) | precision .855 [.764,.915], .747 counting offset rings | placement noise; never trained on |
| Lyon self-labels | precision .83-.95 at 0.55, recall .26 | positives the model already has; not approved for training |
| Dense negatives | none measured for curb ramps. Crosswalks: harvest arm found 95 of 110 against 63, but 67 against 64 at equal false points | a precision lever, not a recall lever |

Miss buckets on the GoPro Max pool at 0.30: 52.6% below threshold, 38.5% silent, 5.6% merged.

## 2. Can harvest panos plus city inventories supply training labels? Yes, but not new ones

Inputs: 22,656 Mapillary panos from the crosswalk harvest (after exclusions) and curb-ramp inventories for DC,
Boston, Arlington, Philadelphia and Fairfax/Alexandria. An inventory ramp gives a bearing and a distance; the lab's Stage 1
crop model places the point. The control ("null") aims the same crop model at bearings with no inventory ramp.

| count | value |
|---|---|
| (pano, ramp) pairs within 3-18 m | 18,136 on 7,376 panos, about 12,100 distinct ramps |
| pairs within 15 m | 13,023 strips after the camera-lean correction |
| usable positives (placed, and DINOv3 ensemble also >= .30) | **5,304 on 3,456 panos** (GoPro Max 3,260) |

What the three-seed DINOv3 ensemble says at the placed point:

| ensemble at the point | at inventory bearings | at null bearings | precision of these labels, at least |
|---|---|---|---|
| reports it (>= .30) | 5,894 (45.3%) | 3.0% | .93 |
| weak (.10-.30) | 360 (2.8%) | 0.9% | .69 |
| silent (< .10) | 1,091 (8.4%) | 18.8% | not separable from chance this way |

Looking only at strips where the ensemble is quiet, the inventory does add a little: 25.7% placed against 20.4%
at null bearings (+5.3 points, SE 0.8). That is about 200 real new ramps hidden among 983 placements, so precision
is only about .2, rising to about .3-.45 under stricter settings that leave 100-350 labels.

**New information per student is the number that decides it.** Of 5,765 attested ramps, the single DINOv3 seeds
already score all but 1.3%, 1.0% and 3.3% at .30 or above. For the released model it is 9.9%.
This is partly by construction: a label only counts as attested if the ensemble reports it. The ramps the ensemble
misses are the quiet-strip excess above, and those are the labels we cannot tell from wrong ones.

*Correction made during the night.* My first audit projected with a level camera. 32% of GoPro Max panos lean more than
8 degrees, so many strips were aimed wrong. That version said 5-8% new information and no signal on quiet
strips. The numbers above use pitch and roll, with the sign convention that fits detections best on both halves
of the contributors (`tilt_fit.py`). With the right aim the detector is not hurt much by lean: ensemble >= .30 on
.61 of strips at 8-20 degrees, .64 at 3-8, .53 at 0-3, .49 above 20 (GoPro Max and MAX2, within 12 m, on 87% of the panos). My earlier look at 40 "silent" tiles used
the wrong aim and is withdrawn. 40 new tiles, aimed correctly and viewed by me (a model's read, not ground truth): mostly
a vehicle or the capture car in the way, plain asphalt or sidewalk, or a few poses that are wrong outright;
I saw no clear missed ramp at the aim point.

## 3. The candidates

| run | cost | verdict |
|---|---|---|
| **A. Inventory-attested fine-tune** of DINOv3 (built, smoke-tested) | about 75 GPU-hours for 6 runs, plus 4.5 scoring (estimate) | Rejected. 97-99% of its labels are already detected, so it mostly confirms |
| **B. Distil the 3-seed ensemble** into one model | similar | Rejected. The ensemble itself gains only +.0135 max-F1 [+.006, +.021], below what we can detect, and a student usually keeps part of that |
| **C. No run; adopt DINOv3** | 0 | **Chosen** |
| **D. Larger DINOv3 backbone** | 60-100 GPU-hours (guess) | No evidence that capacity is the limit; needs a 460 GB re-download, over tonight's cap |

**Smallest effect we could see.** Three seed pairs on open-rig 3 detect about +.018 max-F1 or +.035 to +.04 recall
at matched precision (80% power, 95% two-sided).

**Strongest argument for running A anyway:** the audit measures label novelty, not training effect. Confirming
ramps on GoPro pixels could still improve features there, and the GPUs are free. I tested the mechanism
that argument needs, namely that GoPro ramps get squeezed scores. They do not: attested GoPro ramps score a median
.85-.90 with 8-9% in the .30-.55 band, against .83-.87 and 9-11% for GSV true positives. This compares only ramps
above .30, and attested ramps are an easier sample than all ramps.

## 4. Debate record (Fable at medium effort; Neon)

Question put to both: launch A, B, D, or nothing (C)? Both answered **C**.

| point raised | by | what I did |
|---|---|---|
| Silent labels in A are mostly wrong and carry the largest gradients | both | Agreed. Label rule now requires the ensemble at >= .30; 0 silent labels remain |
| `build_roots.py` drew the worst labels most often | Fable | Moot after that change |
| At stricter confidence the inventory does beat the null on quiet strips | Fable | Right. The re-aimed audit confirms a small excess (section 2) |
| "Car roof" cases suggest aim error | Fable | Right. This led to the camera-lean fix |
| Look at 40 GoPro quiet strips; 30% or more clear ramps would justify a click tool | Fable | Done with corrected aim, far below 30% |
| Check whether GoPro scores are compressed | Neon | Done, they are not (section 3) |
| Compare any fine-tune with the untrained DINOv3 seed, since the GSV control regresses | Neon | Added to the draft pre-registration |
| Strongest case against C: run a filtered A, blind until a fresh town exists | both | Declined: 1-3% new labels, and the expected effect is under the detectable size |

Decision: C. The data checks settled it, not the agreement.

## 5. Gains that need no training

All re-read benchmarks that have been read many times, so treat them as provisional.

- **Adopt DINOv3 at threshold 0.30.** Open-rig 3 against the released model (P .852, R .599, F1 .703):

| seed | precision | recall | F1 | F1 gain [95%] |
|---|---|---|---|---|
| 42 | .838 | .700 | .763 | +.059 [+.036, +.083] |
| 1 | .850 | .689 | .761 | +.058 [+.033, +.082] |
| 2 | .892 | .643 | .748 | +.044 [+.021, +.068] |

- **Keep 0.30.** Thresholds chosen on sao_paulo do not transfer to DINOv3 (F1 change -.006, +.041, -.008).
- **Three-seed heatmap average** (3x compute): max-F1 +.0135 [+.006, +.021] and recall at the single seed's
  precision +.027 [+.008, +.041] on open-rig 3; +.007 [+.004, +.011] max-F1 on the GSV pool.
- **Second-pass validator on DINOv3:** still helps GoPro Max towns, by less than on the released model, and not on every seed.
  Recall at matched precision (method unchanged, fitted on sao_paulo only):

| model | GoPro Max pair | open pool (4 splits) | fixed-threshold F1 change, open pool | manual_gold, same |
|---|---|---|---|---|
| released | +.096 [+.042, +.143] | +.024 [+.002, +.054] | +.021 [+.007, +.035] | -.005 [-.009, -.001] |
| DINOv3 s42 | +.051 [+.013, +.102] | +.012 [-.008, +.040] | +.010 [-.002, +.022] | -.010 [-.014, -.007] |
| DINOv3 s1 | +.067 [+.038, +.109] | +.032 [+.014, +.061] | +.021 [+.009, +.034] | -.007 [-.010, -.003] |
| DINOv3 s2 | +.027 [-.024, +.082] | +.018 [-.011, +.038] | +.003 [-.009, +.014] | -.001 [-.005, +.002] |

  Worth considering for GoPro imagery only, since it costs a little on GSV. Control: tonight's environment reproduces the
  committed validator scores within .006 on two splits. Neon's bar for reopening the training question
  (+.025 recall at equal precision) is met on the open pool by one seed of three.

**A warning for the crosswalk harvest:** `project_inventory` in `scripts/harvest_labels.py` (sidewalk-auto-labeler, branch
`244-scaled-builder`) also projects with a level camera at 2.6 m. As far as I read it, labels still need paint confirmed at
the spot, so I expect lost yield on leaning GoPro panos rather than wrong labels. Not measured.

## 6. What is ready if Jon wants run A

- Command, on klone: `bash /gscratch/scrubbed/jfroehli/overnight_1223/openrig/repo/scripts/openrig/submit.sh --yes`
  (six fine-tunes, at most 6 GPUs at once, then scoring). Then `scripts/openrig/analyse.py`.
- Data staged: 24,000 draws per arm; half of the treatment arm's draws are inventory-labelled.
- Leak check PASS: no shared pano, sequence or creator, nothing within 33 km of any reviewed split. One reviewed
  Bend pano sits in the GSV replay pool and is excluded.
- GPU smoke PASS (job 44627064): killed after the first checkpoint, resumed at step 81, wrote the final model.
  It ran on the earlier label version; the code path is the same.
- Missing: the pre-registration (`docs/openrig/preregistration.md`) is a draft and needs freezing. Scoring and
  `analyse.py` have not run on a real fine-tuned checkpoint. Everything lives on scrubbed, which purges after 21 days.

## 7. Not verified

- Precision figures are floors computed from null bearings, not human judgments. Null bearings avoid ramps by 40 degrees, so they
  see fewer corners than inventory bearings do; the size of that bias is unknown.
- The score comparison in section 3 mixes attested ramps with reviewed true positives.
- GPU-hours are estimates from earlier runs. D's cost is a guess.
- Panoramax was not studied separately: every harvest pano is Mapillary.

## 8. Recommended next steps

1. Pick one fresh reviewed open-imagery town, read DINOv3 against the released model once at 0.30, adopt if it holds.
2. If label time exists, spend it on human marks of true misses in GoPro panos. Inventories cannot supply those.

## 9. Where things are

- Worktree `/Users/jonfroehlich/Git/labeler-wt/overnight-1223/openrig`; code `scripts/openrig/`, tests `tests/test_openrig.py`,
  result files `docs/openrig/data/`. Scratch inputs: `/Users/jonfroehlich/Git/labeler-wt/overnight-1223/openrig_work/`.
- klone: `/gscratch/scrubbed/jfroehli/overnight_1223/openrig/` (scrubbed: purged after 21 days).
- `place_study.py`, `rescue_study.py` and `label_study.py` use the level-camera projection; `audit2.py` supersedes the first two.
