### (1) Recommendation: **C (launch no training run tonight)** — with revisions to C’s own plan

Do not launch A, B, or D tonight. Idle GPUs feel free, but researcher attention and the remaining statistical validity of an over-read 344-panorama test set (`open-rig 3`) are not. Your biggest gain (`+.044` to `+.059` F1, `+.045` to `+.101` recall from DINOv3) is already trained and sitting unadopted.

* **Why not A (worse than the brief admits):**
  1. **High-gradient label poisoning in the built dataset:** Assuming Run A trains on all 5,470 crop-model placements without filtering by DINOv3 *(guess — the brief states A is already built and the audit ran tonight)*, 796 placements (14.6%) sit in the silent `< .10` bucket where the conditional null test (`15.1%` vs `14.4%`) implies ~95% false positives, and another 251 (4.6%) are ~50% noise. Overall precision is roughly **77%–84%**, not `>= .92`. Worse, those 796 false positives carry the **largest** per-example loss gradients (prediction ≈ 0, target = 1), actively teaching the detector to fire on GoPro car roofs, asphalt, vehicles, and plain curbs.
  2. **Structural bias toward score inflation:** "Loss only near positives" on Mapillary paired with full-panorama GSV replay gives global negative supervision only on GSV *(guess: "near positives" may include a tight local negative ring, but still omits panorama-wide GoPro distractors)*. That encourages the model to push GoPro scores up indiscriminately—reproducing the crosswalk detector’s collapse at equal false detections (`67` vs `64`).
  3. **A dangerous control:** Prior evidence shows extra GSV fine-tuning already hurts one GoPro town by `-.050` max-F1 `[-.073, -.025]`. Comparing Run A to `control = GSV replay only` risks a false positive win simply because the control degrades below the untouched DINOv3 checkpoint. Any fine-tune must beat base DINOv3 directly.
  4. **Underpowered on a contaminated test set:** With 80% power only at `>= +.018` max-F1 (`+.035`–`.04` recall at equal precision) on an over-read test set, an ambiguous small positive won’t be believable, and a noisy null won’t even decisively rule out a modest effect.

* **Why not B:**
  1. Its measured ceiling (`+.0135` max-F1, `+.027` recall at equal precision) is **below** `open-rig 3`’s 80% MDE (`+.018` max-F1), and a student typically recovers only part of the ensemble gap *(guess: roughly 50%–80%, i.e., `+.007`–`+.011` max-F1)*.
  2. Unlike A, B is presumably not built or tested yet *(guess)*—rushing distillation code tonight to keep GPUs warm invites bugs.
  3. It may be unnecessary or premature: the brief doesn’t say 3x inference is unaffordable *(guess: if this is offline batch processing, deploying the 3-seed ensemble directly gets 100% of the gain for zero training)*. Even if 1x latency is required, wait for the running 2nd-pass classifier so you know what teacher is actually worth distilling.

* **Why not D:** Over tonight’s storage cap (460 GB re-download), 60–100 GPU-hours, and zero evidence that model capacity—rather than domain shift or labeling—is the bottleneck (higher resolution, two scales, and more epochs gave nothing).

* **Pushback on C’s own next steps:**
  1. Adopt DINOv3 after one clean read on a fresh open-imagery town (and evaluate running the 3-seed ensemble directly if compute allows).
  2. Wait for the running 2nd-pass crop classifier on DINOv3 before designing any new training run.
  3. **Fix the labeling strategy:** C proposes spending human budget only on *missed ramps* in GoPro panoramas. That misses two higher-leverage moves:
     * **Label high-scoring GoPro false positives (hard negatives).** If half of misses sit just under threshold, clearing out the GoPro false positives blocking a threshold drop improves recall at equal precision—and reviewing top predicted detections is far faster per label than hunting for misses.
     * **Keep the city inventories as an active-learning sampler, not an automatic labeler.** Sending humans to bearings where an inventory (or another panorama) attests a ramp and DINOv3 scores `.05–.30` is far cheaper than blind panorama annotation.

---

### (2) Is the audit’s logic sound, or does it have a hole?

The audit’s **main negative result is sound**—where the DINOv3 ensemble is silent, the crop model adds essentially no clean signal (`15.1%` vs `14.4%` null; even on cross-panorama proven ramps, `18.9%` vs `14.4%` implies ~76% false positives at the point estimate). However, the audit has **four real holes**:

1. **Conflating threshold crossing (`>= .30`) with zero learning value / uniform threshold shift.**
   Dismissing the 4,423 `>= .30` ramps because "raising scores uniformly is a threshold move" is a logical jump. A ramp scored `0.35` on GoPro vs `0.85` on GSV still produces substantial positive gradient. Training on clean GoPro positives *can* selectively align GoPro ramp features toward the ramp prototype—lifting sub-threshold GoPro ramps (`.10–.29`) more than GoPro background—which improves max-F1 rather than merely shifting a threshold. The audit measured label novelty above `.30`, not residual loss or representation alignment. (Run A’s positive-only loss makes a uniform shift *likely*, not mathematically guaranteed.)

2. **Non-comparable null bearings and correlated teacher-student biases.**
   The implied-precision ratios (`1 - 3.4/42.7 = .92`, `1 - 1.2/2.4 = .50`) assume null bearings share the same visual distractor distribution as inventory bearings. Inventory bearings point at **intersection corners** (curb cuts, aprons, crosswalks, adjacent ramps), whereas generic non-inventory bearings mostly point away from corners *(guess — the brief doesn’t specify how null bearings were sampled)*. Meanwhile, DINOv3 was trained on GSV labels **produced by this exact crop model**, so the two models share both false-positive biases (which can inflate apparent precision on corner distractors, partially offsetting unlisted real ramps in the `3.4%` null) and GoPro blind spots (which actually reinforces why the crop model can’t rescue DINOv3’s misses).

3. **Unverified visual audit and unexplained count mismatch.**
   Inspecting 40 of the 222 proven-but-silent cases via **"a model’s read, not ground truth"** is a weak link: a model can misread small, dark, weathered, or GoPro-distorted ramps as "plain curb or asphalt"—though Mapillary GPS/heading drift and parked-car/roof occlusions are very plausible physical causes *(guess)*. Separately, the main table reports **796** silent placements (`7.7%` of 10,348), while the conditional silent test reports `15.1%` of `n = 2,275` (~344 placements). That looks like a subsample or a stricter strip-level silence criterion *(guess)*, and should be reconciled to verify no selection bias crept in.

4. **Understating both the label poison in A and the value of the 5%–8% seed disagreement.**
   The brief cites "`>= .92`" precision in its counterargument even though that only describes the `>= .30` slice, omitting the 796 silent false positives. Conversely, dismissing the `5.1%–8.1%` of attested ramps missed by single seeds ("95% already reported") glosses over the fact that single-seed-vs-ensemble disagreement already translates into `+.027` recall at equal precision on `open-rig 3`. The right takeaway isn’t that 5%–8% is trivial; it’s that **if** you want to capture ensemble agreement, full-panorama distillation (B, with GoPro negatives) dominates Run A.

---

### Strongest Case Against C

The strongest argument against C is **not** running unmodified A—it is making a **5-minute filter edit to A** (drop `< .10` placements, keeping only the `>= .30` attested positives where precision is `>= .92`) and launching it on tonight’s expiring GPUs **while forbidding any evaluation on `open-rig 3`** until a fresh reviewed open-imagery town is ready.

Why this steel-man is serious:
* It eliminates the 796 high-gradient false positives and neutralizes the `open-rig 3` multiple-testing objection.
* It directly tests Hole 1 (whether clean GoPro positive supervision yields genuine representation-level domain adaptation rather than a uniform threshold shift) at zero marginal GPU cost.
* If it fails against base DINOv3 on the fresh town, you get a clean empirical refutation of inventory fine-tuning without wasting another month debating it.

**Why I still stick with C tonight:**
* Filtering A on the fly breaks the pre-registration and leaves you with a **strictly weaker version of B**—still hampered by positive-only local loss (no panorama-wide GoPro negatives) and an extra-GSV control that may regress.
* In practice, teams almost never leave a finished 75-GPU-hour run unevaluated on the existing benchmark; it creates immediate pull to peek at `open-rig 3`, slice towns, and spend days rationalizing noise instead of shipping DINOv3 and building a properly powered fresh evaluation set.

---

### (3) Cheap Checks & What Evidence Would Change My Mind

None of these requires 75 GPU-hours or another read of `open-rig 3`:

1. **Wait for the running 2nd-pass crop classifier on DINOv3 (cost: zero extra work).**
   * *What flips my mind:* If it yields a strong gain on DINOv3 (e.g., `>= +.025` recall at equal precision), the crop model genuinely knows something DINOv3 doesn’t on GoPro. Don’t run A—either deploy the 2nd pass directly, or (if 1-pass speed is mandatory) upgrade Candidate B to distill **DINOv3 + 2nd-pass** on the 23k Mapillary panoramas, which would have a much higher ceiling than the 3-seed ensemble alone. If the gain vanishes on DINOv3, Run A is doubly dead.

2. **Check DINOv3’s score distribution on the 4,423 attested Mapillary ramps vs GSV true positives (cost: ~5 minutes on existing outputs).**
   * *What flips my mind:* If GoPro true positives are systematically compressed into low confidence (say median `0.40–0.55` vs `0.85+` on GSV) **and** Run A’s "near positives" loss actually includes local GoPro background negatives (not pure positive pull), that validates Hole 1 enough to justify running **filtered A** (`>= .30` only, benchmarked against base DINOv3, held blind until a fresh eval town exists). If GoPro true positives already score near GSV confidence, domain-adaptation upside is dead.

3. **Human audit (not a model read) of ~150 crops across three slices (cost: ~1 hour):**
   * 50 of the 222 proven-but-silent inventory crops;
   * 50 of the `3.4%` null-bearing `>= .30` agreements;
   * 50 top-scoring GoPro false positives (e.g., on the single development town mentioned for logistic regression *(guess: an open-imagery dev town)* or Mapillary).
   * *What flips my mind:*
     * Toward **A (or revised inventory mining):** Only if humans find that most proven-but-silent crop placements are actually *visible, accurately localized ramps* the model misread **and** that the `14.4%` null rate is mostly unlisted real ramps (unlikely, given `15.1%` vs `14.4%`, but directly testable).
     * Toward **hard-negative fine-tuning or B:** If top GoPro false positives cluster around specific GoPro artifacts (car roofs, stitching seams, lens distortion) while genuine missed ramps are mostly physically occluded/unresolvable—meaning negative supervision on GoPro beats hunting for missed positives.

4. **Verify deployment compute constraints and B’s readiness (cost: 5 minutes).**
   * *What flips my mind toward B (later, not rushed tonight):* Confirmation that 3-seed ensemble inference is genuinely too expensive in production, a larger fresh open-imagery test set is being built (so `+.01` max-F1 is actually measurable), and distillation code is properly tested—ideally after seeing the 2nd-pass classifier result so you distill the strongest available teacher once.

end-marker: c245348e31df
