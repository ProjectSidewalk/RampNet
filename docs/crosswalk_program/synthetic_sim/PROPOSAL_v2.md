# Synthetic data and simulation: proposal v2 (after Carbon's review)

2026-12-10. Draft 1 (`PROPOSAL.md`, unchanged) was written by Opus 5.5 (`claude-opus-5-5`). It was reviewed by
Gemini Carbon (`gemini-4-carbon-high`, via agy, NDJSON on stdin, end marker verified). The raw review is
`carbon_review/carbon_review.json`. Triage and this revision are by Opus 5.5. Nothing here has been run.

## 1. What changed, in one paragraph

Draft 1 recommended building a pixel-free simulator to screen clustering configs. **That recommendation is
withdrawn.** Part B already screens every arm offline on the four cached development cities at no human cost.
A count page is spent only on the one fresh-city test, which a simulator could not replace anyway. So the
simulator's main use was already covered, more faithfully, by real data. Draft 1 also claimed the losses come
"not from missed detections". The files say otherwise:

- St. Louis: 9 of 58 crosswalks were missed on the street-view count page.
- Petersburg: only 26 of the 59 OSM units within 20 m of a camera were seen.
- Petersburg: the paint gate dropped 26.7% of sendable Mapillary detections (3,772 kept of 5,149).

The recommendation still says no to AV simulators for training. What changes is the order: an error
breakdown, split by label pipeline, comes first, and then the cheaper real-data training fixes come before
any generative synthesis.

## 2. Carbon's findings and my verdicts

| # | Finding (Carbon's severity) | Verdict | Reason / check |
|---|---|---|---|
| 1 | "Not from missed detections" is survivorship bias, since step 4's N counts only crosswalks that detections match (blocking) | **Confirmed** | FROZEN.md line 25: Petersburg "5,149 sendable, 3,772 kept. Units within 20 m of a camera: 59 (6/4), 26 seen"; line 126: St. Louis "under-count (missed crosswalks) 9". "Unseen" mixes detector misses, the gate, occlusion and OSM-only units, so it is an upper bound on detector misses, not a count of them |
| 2 | Simulator omits false positives, unmapped legs and the post-re-aim paint gate, which biases selection toward B1/B2 (blocking) | **Confirmed, moot** | Correct that an FP-free model favours merging arms. Moot because the simulator is withdrawn (row 5) |
| 3 | Calibration gate can't be fitted on Richmond (synthetic 12 m bars), leaks, uses the wrong scale for N≈26–36, and ignores per-arm differences (blocking) | **Confirmed, moot** | Richmond's synthetic bars: v2 finding 8. Moot for the same reason |
| 4 | Error breakdown: category 5 is already zero; categories overlap; the paint gate and range envelope are missing; it needs a waterfall order (blocking) | **Confirmed** | Category 5 is zero in all four cities (`partA_splits_allclu.json`). Rebuilt in section 3 |
| 5 | Simulator rationale misstates part B, which spends zero count pages on screening; real cached data does the job better (blocking) | **Confirmed** | PART_B v2 §2.4–2.6: arms are scored offline on four dev cities, and only the winner goes to the fresh city |
| 6 | §4 makes building A depend on the breakdown, but §5 asks Jon to approve building A now (blocking) | **Confirmed** | My inconsistency. Gone with A |
| 7 | Dismisses cheap sensor-domain training fixes: spherical pitch/roll warps, rig artifacts, GSV→Mapillary cross-source supervision (should-fix) | **Partly valid** | A fair gap: both are cheaper than generative inpainting and target the rig gap we actually see. Their value is unmeasured, and Carbon offers no number, so they enter as candidates gated by the breakdown, not as recommendations |
| 8 | Point model ignores multi-peak and end-biased detections on wide crossings, and the error from tilt and grade (should-fix) | **Confirmed, moot** | A correct description of the detector's output, relevant to any future geometric model. Recorded, not acted on |
| 9 | Raising density by duplicating tracks is undone by 5 m thinning (should-fix) | **Confirmed** | Duplicates within 5 m are thinned away. Density studies go downward only, by dropping whole sequences |
| 10 | Conflates the CurbRamp and Crosswalk pipelines (minor) | **Confirmed** | Crosswalk has the paint gate and chainage grouping; CurbRamp has the RampNet#309 rig false positives. Now split |
| 11 | §5 decision 3 contradicts §3C on world-model transfer (minor) | **Confirmed** | Option C is out of scope outright. Image-to-image transfer belongs under option B |

Carbon's alternatives I adopt: the waterfall breakdown, the crosswalk-segment ground truth on count pages, and
real-trace counterfactuals in place of simulation. Carbon's claims about outside practice (that cross-source
distillation and spherical warps are current practice) are its own, unverified by me.

## 3. Revised plan

### Step 1: error breakdown, a waterfall run separately per pipeline (no new runs)

Each failure is assigned to the **first** stage that explains it. Failures are counted in crosswalk
equivalents: a missed crosswalk counts 1, an extra clean cluster counts 1.

**Crosswalk.** The sources:

- St. Louis's 25 street-view cards;
- Richmond's 20 cards, once Jon rates them;
- a 25-intersection Mapillary sample, tagged by camera rig (Petersburg now, Juneau later).

The stages, in waterfall order:

0. Ground-truth audit against the street view (OSM wrong or paint changed): removed before scoring.
1. Not observable from any pano: beyond 25 m, shallower than the 5.625° range gate, inside the 49° rig
   mask, or occluded.
2. Detector miss: visible in ≥1 pano, but no detection at or above the tier.
3. Paint-gate rejection: detections exist, but `crosswalk_gate_v1` dropped them all.
4. Detector false positive: a cluster on no crosswalk (stop lines, etc.).
5. Placement: detections kept, but their placed points fall > X m from the crosswalk.
6. Grouping: placed well, but FROZEN split or merged the crosswalk. Server splits of one FROZEN group are
   already zero, so they are checked here as a single number, not given their own stage.

**CurbRamp.** The same stages without stage 3, on the existing cluster-review GT (Vancouver) and any Mapillary
city with judged labels, tagged by rig (Labpano Pilot One is the RampNet#309 false-positive rig).

What decides next:

- stages 5–6 dominate → stay on clustering and placement (part B and reposition);
- stages 2–4 dominate on one rig or domain → step 3 for that domain;
- stage 1 dominates → coverage, not models.

### Step 2: reusable ground truth from the count pages, instead of a simulator

Change `build_count_page_sv.py` so that on each card Jon clicks one 2-point segment per real crosswalk
(Carbon's estimate: about 20 minutes per 25-card city; unmeasured). This gives permanent ground truth that
doesn't depend on OSM. Any later clustering or placement config is scored against it automatically for
split, lost, extras and no-clean-group, with no further human rating.

Sensitivity questions go to **real-trace counterfactuals** on cached detections, not simulation:

- reposition flagged sequences to street centrelines, then re-score;
- correct the measured range bias, then re-score;
- drop whole sequences to sweep density downward.

### Step 3: training fixes, cheapest first, only for a domain step 1 implicates

1. Real labels from the target domain: validator-confirmed PS labels, multi-view mined positives
   (`mined_precision.py`), and active learning through `review_order.py`.
2. Cross-source supervision: carry confirmed GSV, PS or municipal-GIS objects onto co-located Mapillary panos
   of the target rig, then fine-tune the detector and, for Crosswalk, the paint gate.
3. Sensor-domain augmentation on the existing training set: spherical pitch/roll warps, the target rig's
   nadir mask and seam artifacts, and compression.
4. Last resort: generative inpainting or image-to-image transfer, done on perspective crops and projected back
   to the equirectangular image, with matched hard negatives (erased crosswalks).

Each is evaluated on a held-out set of real target-domain panos, chosen and frozen before training, against
a pass rule set in advance at the operational tier, with no regression on the existing benchmark.

### Out of scope

Full-scene AV simulators (CARLA, NVIDIA Omniverse/Cosmos-class scene simulation, Applied Intuition, Parallel
Domain). We have real street-level imagery for every place we label, and their asset libraries lack the
features we detect.

## 4. Decisions for Jon

1. Approve the step 1 waterfall breakdown, run separately for Crosswalk and CurbRamp. The Mapillary sample
   needs 25 intersections, which is your rating time.
2. Approve adding the segment click to the count page (step 2) before you rate Richmond's 20 cards.
3. Agree that step 3 waits for step 1's result, and that AV simulators are out of scope.

## Addendum 2026-12-11: aerial crosswalk test (Jon approved adding it after the waterfall)

After the waterfall breakdown, and only if placement (stage 5) is a large share of Crosswalk failures: a
crosswalk-only aerial test, no new rating. Ground truth = Jon's drawn lines (Richmond count page, 71 crosswalks)
and the St. Louis count page. Measure (a) aerial-detector recall against the lines, and (b) how many FROZEN
clusters 4-10 m from a line (43 of the 65 dots Jon marked false on the Richmond page) would snap onto a real
crosswalk. Record each tile's capture date (corner_gallery.esri_metadata_at). Short written plan before any build.
