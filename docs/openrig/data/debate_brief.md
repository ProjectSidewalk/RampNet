# Should we launch this detector fine-tune, a different one, or none?

A university lab detects curb ramps in 360-degree street panoramas. The detector is a ConvNeXt-base heatmap model trained for one epoch on 150,000 Google Street View (GSV) panoramas. Recall is weaker on open imagery (Mapillary, Panoramax; mostly GoPro Max 360 cameras). Eight free GPUs are available tonight. The question: which single training run best improves open-imagery recall, or is none worth it?

Test sets, "open-rig 3": three reviewed towns, 344 panoramas, 847 ramps, never trained on, but read many times before. "GSV pool": seven reviewed towns.

## Evidence before tonight (F1 at threshold 0.30; intervals are 95% paired bootstraps over panoramas)
- Swapping the backbone's pretraining to DINOv3 (same size, one epoch, 3 seeds) against the released model, open-rig 3: recall +.101/+.091/+.045, F1 +.059/+.058/+.044, each interval above 0; GSV about equal. By far the largest gain on record. Already trained, not adopted.
- Fine-tuning on more GSV only: open pool -.004 max-F1 [-.015,+.004]; one GoPro town -.050 [-.073,-.025].
- Higher resolution, two scales, road-band crops, augmentation, more epochs: no gain.
- A crop classifier as second pass, fused by logistic regression fitted on one development town: +.024 recall at equal precision [+.002,+.054] on the OLD backbone. On DINOv3: running now, not yet known.

## Candidate run A (fully built: data, launcher, tests, pre-registration draft)
Labels come free from city curb ramp inventories. We hold 23,000 Mapillary panoramas in five metro areas with inventories, none within 33 km of any test town. 10,348 (panorama, inventory ramp) pairs are within 3-15 m. Method: aim a crop at the inventory bearing, let the lab's crop model (which built the original GSV training set this way) place the point, and require the range to agree with the inventory distance. Fine-tune the 3 DINOv3 seeds for 1,500 steps, half inventory-labelled, half GSV replay, loss only near positives; control = GSV replay only. About 75 GPU-hours.

What tonight's label audit measured, with a null (the same crop model aimed at bearings with no inventory ramp):
| what the 3-seed DINOv3 ensemble already says at the placed point | rate at inventory bearings | rate at null bearings | implied precision |
|---|---|---|---|
| reports it, score >= .30 | 42.7% (4,423) | 3.4% | >= .92 |
| weak, .10-.30 | 2.4% (251) | 1.2% | about .5 |
| silent, < .10 | 7.7% (796) | 21.1% | no evidence of any |
- Fair conditional test, strips where the ensemble is silent: the crop model places a "ramp" on 15.1% (n=2,275) at inventory bearings and 14.4% (n=5,831) at null bearings. For ramps another panorama proves are present: 18.9% +- 2.6 (n=222).
- Of 4,674 attested ramps, a single DINOv3 seed scores 5.1%, 5.1% and 8.1% below .30, and about 1% to 2% below .05. So about 95% of the usable labels are ramps the student already reports.
- I viewed 40 of the 222 proven-but-silent cases (a model's read, not ground truth): most are the projected point landing on asphalt, the car roof, a vehicle or plain curb, not a visible ramp the detector missed.

## Candidate run B: distil the 3-seed ensemble into one model on the same panoramas
Ceiling measured tonight: the ensemble beats its own single seeds on open-rig 3 by +.0135 max-F1 [+.006,+.021] and +.027 recall at equal precision [+.008,+.041]. A distilled student would get at most about that.

## Power
Three DINOv3 seeds differ by at most .0035 max-F1 on open-rig 3; bootstrap SD of a 3-pair mean contrast is about .0055. With three pairs the smallest effect detectable at 80% power is about +.018 max-F1, or about +.035 to .04 recall at equal precision.

## Candidate C: launch no training run
Recommend instead: adopt the DINOv3 checkpoint after one read on a fresh reviewed open-imagery town; test the second-pass classifier on it (running); if a label budget exists, spend it on human marks of ramps the detector misses in GoPro panoramas, since no automatic source tested can supply those.

## Candidate D: a larger DINOv3 backbone, one epoch from scratch
Roughly 60-100 GPU-hours plus re-downloading 460 GB of training data, over tonight's storage cap. No evidence yet that size helps.

## My preference: C, do not launch A or B
Strongest argument against C: run A costs nothing but idle GPUs and is ready. Its labels are precise (>= .92) on exactly the cameras we care about, and domain adaptation can come from confirming what the model already sees: raising scores on GoPro imagery could lift ramps that sit just under the threshold, which are half of all misses. The sister crosswalk detector gained a lot of recall from harvested open imagery. The audit measures label novelty, not training effect. A negative result would also be informative.
My answer to that: raising scores uniformly is a threshold move, which we can have for free; the crosswalk gain mostly vanished at an equal number of false detections (67 against 64 found); and the test towns have been read many times, so a small positive would not be believable.

Questions: (1) C, A, B or D, and why? (2) Is the audit's logic sound, or does it have a hole? (3) Is there a cheap check that would change the decision?
