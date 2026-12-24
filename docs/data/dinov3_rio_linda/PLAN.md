# Pre-registration: seed 1 DINOv3 against the released RampNet on Rio Linda

Written 2026-12-24 by Claude Opus 5.6 (claude-opus-5-6), overnight, for Jon Froehlich. Frozen after
one critique by a Fable agent, whose four points were all taken: the MIXED row, the yardstick of ordinary false detections,
the second version of the 15 unsure rolled corners, and the rule that the least favourable outcome governs. No DINOv3 or retrained-V2 score on Rio Linda or Lyon existed when it was written: none
was found in this repo, on klone or on the Mac. The released model's 0.55 detections and their verdicts did exist and
were read.

## Question

The one-epoch DINOv3 RampNet beat the released model on three open-camera towns, but those towns were seen before
the claim was made. Does the gain hold on a reviewed open-camera town that nobody has scored it on?

## Models

- **Primary: seed 1**, `final_step_9378.pth`, sha256 `a0500c73a087c463...`. No other seed can replace it.
- Reference: the released model, weights sha256 `f2119e3becb0b551...`.
- Secondary: DINOv3 seeds 2 (`c3d32b86...`) and 42 (`ec2a63d9...`), and the three-seed mean.
- Control for the rolled-curb read: three retrained ConvNeXt V2 models (`seedvar/rampnet_s1..s3_best.pth`,
  `9245b674...`, `cde8d889...`, `f731117d...`).

## Data

**Rio Linda: used.** `benchmark/rio_linda` at commit `4faa1065` (PR 309): 125 Mapillary panoramas from one Labpano
Pilot One, a camera on no other split. Jon reviewed every panorama, including the search for missed ramps
(`no_missed` or a mark on all 125). His rolled-curb ruling is applied. It is not registered as a benchmark split and
the PR is not merged, but nothing in its doc seals or reserves it, and a pre-registered validator read used it on 2026-12-13.
Rater confidence is medium. The separate blind route audit on the production server is not touched. Imagery digest
`b1aaa9c488521a84`; all 125 hashes checked.

**Lyon: left out.** It is fully reviewed: Jon judged all 200 panoramas (export 2026-10-27, scored). But
`docs/lyon_review_159.md` section 1 says "Not a benchmark split. Lyon stays training-only under #158's rule that a city
trains or evaluates, never both", that it "enters no pooled number", and that "if Lyon trains, the same bundle later gives
the in-city held-out read". That is a reservation for another read, so only Jon can release it. `lyon_topup278` is drawn
and not reviewed. No Lyon panorama is copied or scored here.

So there is one town, and the only pooled number is descriptive (last section).

## Scoring

`operating_point_curve.py extract --score-floor 0.05 --min-distance 10`, fp32, one pass, from commit `218639c4` (the code
that made the stored DINOv3 scores). Run once on klone. Matching is the benchmark's: descending confidence, nearest free
ramp within 0.022 of the panorama width; detections by an "unsure" point are dropped.

**Gates, checked before any DINOv3 number on Rio Linda is read:**
1. Released model on Rio Linda: at least 145 of the 148 reviewed detections come back within one heatmap cell and 0.01
   confidence, with at most 3 extra at 0.55 or above.
2. Released model and seed 1 on `laurens_mapillary` (both already scored there): F1 at 0.30 within 0.005 of the stored value.

If a gate fails, the cause is found and written down first. A rerun is allowed only for a technical fault.

## Measures

On the 120 panoramas outside the `top` stratum (the split's own headline set; `top` was picked by the released model's
detections). All 125 are a secondary read.

- **Primary: F1 at 0.30**, seed 1 minus released (dF).
- **Co-measure: recall at equal precision** (dR): seed 1's best recall at a precision no lower than the released model's
  at 0.30, minus the released recall. It does not depend on the threshold.
- Also reported: precision and recall at 0.30, best F1, average precision.
- Intervals: 95% percentile, 10,000 resamples of panoramas, seed 107, paired. The reference precision is recomputed in each.

## Reading (primary set, seed 1)

| outcome | condition | meaning for adoption |
|---|---|---|
| BETTER | dF interval above 0 and dR point above 0 | The gain carries to an unseen camera. Advice stands: use it for new open-camera towns. |
| MIXED | dF interval above 0 and dR interval below 0 | The gain is a threshold effect. Advice weakened as for UNDECIDED with a point below 0. |
| WORSE | dF interval or dR interval below 0 | Withdraw the advice until the three-town test. |
| NO USEFUL GAIN | dF interval's upper end below +0.02 | The gain does not carry here; adopt only where measured. |
| UNDECIDED | anything else | See below. |

Rows are checked in the order BETTER, MIXED, WORSE, NO USEFUL GAIN. UNDECIDED with both points above 0 leaves the advice as it is,
with the three-town test still the deciding one. UNDECIDED with either point at or below 0 weakens it: no wider use
before that test. An upper end below +0.054 also rules out, here, a gain as large as the three-town mean.

**Expected power.** Single towns of this size gave dF intervals of about +/-0.05 and dR intervals of about +/-0.08, on 195 to 310
ramps; Rio Linda has 132 in the primary set, so expect wider. A true gain of +0.05 will probably read UNDECIDED.

## Verdicts still open with Jon

- **Driveway crossing** (`1444864300380976`): the detection and the missed mark beside it are unsure. Answer "counts": both
  become ramps. Answer "does not count": neither is a ramp and a detection there is false.
- **Three borderline detections:** `2437175733372908`[0] and `1670916487228193`[0] (now true; flipped, false) and
  `1408697707119700`[3] (now false; flipped, true; `top` stratum, so it moves only the 125-panorama read).

- **Rolled corners that Jon marked but the released model had not flagged:** 15 (14 in the primary set) are still "unsure", so a
  detection there is dropped, while the 20 it had flagged are false. That charges the released model for rolled corners and
  forgives another model. In the second version these 15 are not ignored, so a detection there is false, as the ruling implies.

The headline is given under both driveway answers with the rest as committed. All 2 x 8 x 2 combinations, and the committed
file as it is, are also scored. If the outcome differs between any of them, the result is "depends on the open verdicts", and
**the least favourable outcome governs the advice** until Jon rules.

## Rolled curbs

Does seed 1 fire more or less often on rolled corners? Points: the 20 detections set to false under the ruling, and the 15
unsure missed marks that `rolled_curb_causes.json` reads as `rolled_curb`; 35 in all. The first 20 were **picked because the released
model fired on them**, so any other model will tend to fire on fewer, even one no better. Three protections:

- the released model is compared on all 35, and seed 1 is also compared with the mean of the three retrained V2 models,
  which had no part in the picking;
- the released model's ordinary false detections are the yardstick: on the eight open towns already scored, seed 1 repeats at
  0.30 only 63 of 103 of the released model's false detections at 0.55. The share of the 20 it repeats is
  compared with that. Shares for true detections and Rio Linda's other false detections are also shown.

A point is fired on when a detection at 0.30 or above, not matched to a ramp, lies within 0.022. Counts at 0.55 and at the
threshold where seed 1 finds as many ramps as the released model does at 0.30 are secondary.

- **FEWER:** seed 1 minus released on the 35, seed 1 minus the V2 mean on the 35, and the repeated share of the 20 minus the
  towns' share all have intervals below 0.
- **MORE:** the first two have intervals above 0 (the picking works against this, so no yardstick is needed).
- Otherwise: **no resolved difference**, with the counts given.

Rolled corners were only partly marked, by one rater, so no rate for Rio Linda as a whole follows.

## Known leans

- Ramps were marked with the released model's detections on screen, and its 0.30 to 0.55 detections were never judged one by one.
  A true ramp nobody marked counts against whichever model finds it. This mostly hurts the model that finds more.
- One town, one camera, one rater, 132 ramps. The result says nothing about Google imagery.

## Descriptive only

The eight open towns already scored plus Rio Linda, pooled, seed 1 minus released. It cannot change the outcome above.

No threshold, checkpoint or model choice is made from this read. No label goes to any server.
