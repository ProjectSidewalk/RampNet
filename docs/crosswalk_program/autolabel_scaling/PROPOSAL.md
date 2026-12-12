# Scaling auto-labeler training with little human oversight (draft 3, 2026-12-11)

Written by Claude Opus 5.5 (claude-opus-5-5) for Jon Froehlich. For review by Gemini 4 Carbon before Jon decides.

Goal (Jon, 2026-12-11): "continue brainstorming ways of scaling our fine-tuning/training without much oversight
from me. I loved that about RampNet ... I want to create the best auto-labelers ever!"

## 0. What made RampNet scale, and the lesson to carry over

RampNet scaled because John re-used **curb-ramp lat/lng from government inventories** and projected each one into
the panoramas that see it, turning a city database into image labels. Humans still labelled, but far less: the crop localiser was pretrained
on 20,698 crowd-labelled panos and fine-tuned on 312 hand-labelled ones, and 1,000 hand-labelled panos measured
the result. Most human work moved to choosing and checking sources and judging a fixed held-out evaluation.

The direct analogue for other label types is: **find an authoritative geographic dataset for the label type,
project it into panoramas, clean it automatically, and gate every trained model on human ground truth nothing
was trained on.**

## 0.5 RampNet's recipe, from the paper (RampNetPaper.md), and how far crosswalks are from it

| | RampNet (curb ramps) | Crosswalk (crosswalk_s4 / s6) |
|---|---|---|
| Auto-labelled panoramas | 214,376 (train split 150,063) | s4 trains on about 4,300 panos; s6 added 1,705 auto panos |
| Labels | 849,895 auto labels (4.96 per pano) | s6 added 3,040 auto positives |
| Source | city inventories of 3 cities (NYC 217,680 ramps, Portland 45,324, Bend 13,611), chosen as the 3 of 8 inventories rated "Good" for location precision against aerial imagery | OSM crossings (Sacramento, Kaysville, Brussels) |
| Placement | a learned crop model (ConvNeXt V2) localises the object in a directional 90-degree crop toward the inventory point; pretrained on crowd labels, fine-tuned on 312 hand-labelled panos (crop P 0.87, R 0.89) | snap to segmented paint near the OSM point (osm_arm) |
| Completeness | every inventory feature within 35 m of the pano is labelled, so each pano is FULLY labelled | auto positives train as `sparse` (no negative signal from the rest of the pano); no auto negatives |
| Negatives | 20% null panos, each >= 60 m from any inventory feature | none automatic (166 hand-confirmed hard negatives in s3/s4) |
| Temporal | inventory install date earlier than pano capture | not applied |
| Leakage | panos within 60 m share a split | (per RampNet#274 splits) |
| Stage-1 quality, measured before training | P 0.940 / R 0.925 against 1,000 hand-labelled panos (3,919 ramps) | auto positives rated on per-city pages (Sacramento, Kaysville) |
| Result | Stage 2 AP 0.924; precision 0.939 at Stage 1's recall | test F1 about 0.83 (Seattle GSV) |

So the crosswalk auto data is **about 88x smaller in training panos (150,063 vs 1,705) and about 195x smaller in
training labels** than RampNet's (RampNet's 4.96 labels per pano excludes its null panos; 3.96 over all panos), and
it differs in the two properties RampNet relied on for precision: **fully labelled panos** (only possible where the
inventory is complete) and **explicit null panos**. A plausible reading of s6's failure (more plain-road false
alarms) is exactly this: positives with no negative signal from the same panos. This is a hypothesis, testable
in 3.3.

What to replicate directly:
1. **Rate inventories for location precision first** and use only the "Good" ones (RampNet kept 3 of 8).
2. **Complete-inventory cities only**, so every pano can be fully labelled within a radius (RampNet: 35 m).
3. **Null panos** (RampNet: 20%, >= 60 m from any feature) from the same cities.
4. **A learned localiser** in directional crops (RampNet's Stage 1), not a nearest-paint snap.
5. **Temporal filter** (feature date before capture date) where the inventory has dates.
6. **Measure Stage-1 label quality on ~1,000 hand-labelled panos before training** (RampNet: P 0.94, R 0.925).
7. **Spatial split** (60 m groups) to avoid one object in two splits.
8. Scale target: **100k+ fully labelled panos**, which means city crosswalk inventories (NYC, DC, Seattle SDOT
   etc.), not OSM alone.

## 1. Where the Crosswalk detector stands (all numbers from existing records)

| Measure | Value | Source |
|---|---|---|
| Per-pano detection, Seattle GSV test GT, crosswalk_s4 at 0.23 | P 0.80-0.83, R 0.84-0.85, F1 0.83 | labeler docs/commands.md (PR 188 follow-up) |
| Recall on Juneau (Mapillary), rated marks | 63 of 110 (0.57; seeds 59-77) | RampNet#285 recall check |
| Precision of paint-gated labels, Jon-rated | Teaneck 66/66, St. Louis 27/27 | 2026-12-07 rating pages |
| Intersection count pages (2026-12-11): Jon's crosswalks covered within 4 m by a FROZEN cluster | Richmond 57/71 (0.80), Petersburg 39/52 (0.75) | count_page/score_*.json |
| Same, by today's (ungrouped) clusters | Richmond 64/71 (0.90), Petersburg 39/52 (0.75) | same |
| FROZEN dots Jon marked as on no crosswalk | Richmond 65/120, Petersburg 35/75; of these 43 and 13 are 4-10 m from a real crosswalk (likely misplaced, not hallucinated), 17 and 17 are >= 10 m or on a card with no crosswalk | same |

For comparison, curb ramps (RampNet) in production: about 0.975 core precision (cross-repo review 2026-10-02) and
0.915 per label on Laurens Mapillary.

Reading: Crosswalk is clearly behind RampNet even on GSV (F1 0.83 vs RampNet's 0.93, different benchmarks), **behind on Mapillary recall**, and its biggest
visible error at the intersection level is **placement** (dots 4-10 m off a real crosswalk), not hallucination.
The waterfall error breakdown (approved, in progress) will put numbers on each stage.

## 2. What has already been tried for crosswalks (do not repeat blindly)

- **Seattle SDOT Marked Crosswalks** were used as a GT-grade oracle inside their coverage; the OSM map-only
  baseline scored F1 0.846. A pano search for SDOT points died when Google decommissioned SingleImageSearch.
- **crosswalk_s6 = s4 + 3,040 automatic positives** placed from OSM crossings in Sacramento, Kaysville and
  Brussels (cuts: snapped region > 100 px, dip <= 40 degrees). Juneau mark recall rose 0.603 -> 0.718 (three-seed
  mean, CI +0.067..+0.169), but **guard 6 failed**: rig-area false alarms on 119 empty panos rose from 6.7 to 112
  (full dose), mostly on Laurens' GoPro rig; the step-matched control stayed at 9, so the auto data caused it. A
  follow-up found the auto positives were not on unpainted pavement more often than human ones (4.3% vs 4.1%);
  the new false alarms are plain road surface, pavers, wire shadows, stitch seams, vehicle roofs. **s4 stayed.**
- Hard negatives mined with an AI pre-screen plus Jon's confirmation (166 negatives) built s3; brick positives
  and GoPro car-top negatives built s4.

So the RampNet move works for recall on crosswalks, and the open problem is **keeping precision while adding auto
positives**.

## 3. Proposal

### 3.1 Sources: an inventory survey, per label type (no GPU)

- **Crosswalks:** cities that publish marked-crosswalk or pavement-marking layers (candidates to verify: Seattle
  SDOT, NYC, Washington DC, Boston, San Francisco, Philadelphia, Los Angeles, Taipei; the RampNet#274 inventory
  list), plus OSM `crossing=marked/zebra` where the count pages say OSM is dense (Richmond: 68 of 68 OSM units
  real; Petersburg: OSM has 9 of Jon's 52).
- **NoSidewalk:** city sidewalk inventories (e.g. Seattle SDOT sidewalks). A street side a camera sees with no
  inventoried sidewalk becomes an automatic NoSidewalk label: the absence becomes a label.
- **Curb ramps:** more city inventories for RampNet, prioritising the rigs it is weakest on (Mapillary GoPro).
- **Surface problems / obstacles:** pavement-condition and sidewalk-condition surveys (noisier; later).
- Output: a table per source with coverage, date, attribute meaning (marked vs any crossing), and a quality check
  against an existing count page or GT set before anything trains on it.

### 3.2 Projection with automatic cleaning

Project each inventory feature into every pano that sees it (existing code: `osm_arm.py` placement, the #104
aerial projection, median error 3.4 px). Keep an auto label only if it passes cheap, automatic checks, each
measured against Jon-rated GT before it is trusted:

1. **Paint check:** the Mapillary Vistas segmenter already used by `crosswalk_gate_v1` sees crosswalk paint at
   the projected point (keeps 0.96-0.97 of real crosswalks with no false positives in 93 rated).
2. **Multi-view agreement:** the feature is supported by the detector or the segmenter in >= 2 panos.
3. **Recency:** the pano is captured after the inventory's edit date for that feature, or the feature is
   confirmed by 1-2.
4. **VLM screen** (Qwen3-VL / Gemma on klone) for what survives, calibrated on Jon's ratings first.

### 3.3 Fixing s6's failure mode before adding more positives

s6 says the auto positives taught the model to fire on plain road. Before any new dose:
- **Fully label the auto panos and add null panos** (0.5, items 2-3), so the auto data carries its own negatives,
  as RampNet's did.
- Pair every auto positive with **automatic hard negatives from the same pano** (road surface at the same range
  with no inventory feature and no segmenter paint) so the dose adds both.
- **Per-rig guard:** report false alarms per rig (Laurens GoPro was most of the failure); a rig the auto data
  hurts gets its own negatives or is excluded.
- **Paired inpainted examples** (optional, measured): the same crop with crosswalk paint removed (negative) or
  realistic paint added on real asphalt with the known ground geometry (positive).

### 3.4 The unattended loop

1. A frozen **held-out evaluation set nothing trains on**: the four count pages (St. Louis, Richmond, Petersburg,
   and the fresh city), the Juneau 110 marks, the Seattle test split, Vancouver curb-ramp GT, RampNet benchmarks.
2. **Pre-registered accept rule** per change (as for part B): primary metric plus fixed guards, including the
   per-rig false-alarm guard; ties keep the incumbent.
3. An agent proposes one change (a source, a cleaning threshold, a negative dose), builds the data, trains on
   klone (`sbatch`, budget cap), scores, and either adopts or logs a rejection, with seeds and a step-matched
   control as s6 had.
4. Jon's role: rate a fresh 20-25 card count page now and then (keeps the evaluation honest), approve sends.

### 3.5 Aerial imagery (added after the waterfall, Jon approved 2026-12-11)

Crosswalk paint from above, projected into panos, is both a second label source (3.1) and a placement fix (snap
clusters to aerial crosswalks; tests whether the 4-10 m dots become hits). Needs each tile's capture date.

### 3.6 Simulators (unchanged verdict)

Full-scene AV simulators stay out of scope: 3.1-3.3 attack the same gaps on real imagery of our cities.

## 4. Order and cost

1. Inventory survey with RampNet's location-precision rating (desk work, no GPU).
2. Stage-1 pilot in one complete-inventory city: learned localiser + full labelling + null panos, scored on
   ~1,000 hand-labelled panos (RampNet's protocol); no training yet.
3. s7 pre-registration: s4 + cleaned auto positives + paired auto negatives, three seeds plus a step control,
   guards include per-rig false alarms. Jon approves before any training job.
4. NoSidewalk pilot from a sidewalk inventory.
5. Then the unattended loop on top of steps 2-4.

## 5. Decisions for Jon

1. Is the order right (crosswalks first, then NoSidewalk), or NoSidewalk first because its labels are hardest?
2. How much rating per month he will give the held-out sets (sets the loop's pace).
3. Which inventory city for the crosswalk pilot (a non-evaluation city; see section 6.1).

## 6. Changes after Carbon's review (draft 2; triage in carbon_review/TRIAGE.md, all 9 findings accepted or partly)

These override sections 1-5 where they conflict.

1. **No evaluation city trains or calibrates anything.** Seattle, St. Louis, Richmond, Petersburg, Juneau,
   Vancouver, Des Moines and every future count-page city are banned (city boundary plus a buffer) from inventory
   pulls, OSM selection and cleaner/VLM calibration. The crosswalk pilot city is a non-evaluation city with a
   complete, dated inventory (candidates to check: NYC, Washington DC, Boston), with RampNet's 60 m
   validation/test groups locked out if NYC.
2. **Cleaning is independent of the detector and of `crosswalk_gate_v1`.** The localiser is an independent
   teacher (a trained directional-crop model like RampNet's, or an open-vocabulary grounding model, calibrated on
   a small hand-labelled set from the pilot city). Multi-view agreement means ray consensus across panos, not
   detector hits. Recency uses install date <= capture date; features without dates are masked, not confirmed.
3. **No false negatives from full labelling.** Full background loss only inside a verified-complete inventory;
   ignore masks around rejected candidates, beyond 35 m and inside the 49-degree rig mask. Negatives include
   painted non-crosswalk markings (stop lines, arrows, bus lanes) and rig/seam areas, not only bare road. A rig
   the auto data hurts gets negatives; it is never excluded to pass a guard.
4. **Claims corrected.** RampNet used human labels for its localiser (section 0). The 4-10 m false dots are not
   mostly displaced detections of missed crosswalks: in Richmond only 14 crosswalks are uncovered, so at least 29
   of those 43 dots are duplicates, split clusters or nearby false positives. The waterfall decides.
   Aerial imagery stays the approved post-waterfall placement test only.
5. **The loop has a dev scoreboard and a blind vault.** The agent selects on dev cities only; the vault (the
   fresh count-page city plus periodic new count pages) is scored only at Jon-gated releases. One accept rule,
   written by Jon, for every change; guards are fixed against s4 and include an intersection-level false-cluster
   guard on dev count pages (the 119-empty-pano guard has no intersections). Cheap single-seed screening runs
   first; three seeds plus a step-matched control only for promotion.
6. **NoSidewalk waits** for its own held-out GT and a defined label geometry; GIS omission is not absence.
7. **New order:**
   1. Finish the approved waterfall breakdown (in progress).
   2. **s6b ablation, no new labels:** s6's existing 1,705 auto panos with only the recipe changed (ignore masks,
      paired automatic negatives incl. painted confusers, rig mask at train time). If guard 6 returns to s4 levels
      with the recall gain kept, the s6 diagnosis holds.
   3. Cheaper target-domain data already planned in synthetic_sim PROPOSAL_v2 step 3: PS validations of AI labels
      (disagree = hard negative, agree = positive, keyed on (city, label_id)), GSV->Mapillary transfer on
      co-located panos for the detector and the paint gate, noisy-pretrain -> clean fine-tune.
   4. Inventory survey with location-precision rating; verify dated pano discovery in the pilot city.
   5. Stage-1 pilot in the pilot city, audited on a stratified sample; then s7 pre-registration (Jon approves).
   6. The unattended loop; NoSidewalk after its GT exists.

## 7. Changes after Neon's review (draft 3; triage in neon_review/TRIAGE.md)

1. **Before any retraining (no new training, a few GPU hours of inference):** score the existing s6 checkpoints
   against s4 at a matched guard-6 false-alarm rate, and score weight averages of s4 and s6 (WiSE-FT). If either
   keeps s6's recall gain at s4's false-alarm level, the fix is a threshold or a merge, not a new dataset.
2. s6b becomes single-factor arms (loss balancing / ignore masks / rig and painted-confuser negatives), with
   paired seed-matched comparison and a minimum effect size.
3. Ban list adds Laurens and Teaneck; rig/uploader-disjoint evaluation (s4's 96 Laurens training negatives make
   guard 6 partly in-sample today). Vault: >= 3 cities across GSV and >= 2 Mapillary rigs.
4. Every step after the waterfall is gated on what the waterfall finds.
5. Crosswalks are segments: project inventory/aerial segments, consensus = rays meeting a segment with a minimum
   baseline angle; audit whether inventories carry install dates.
6. **New label sources with no inventory at all**, added to step 3:
   - **sequence physics:** a hit that stays fixed in image coordinates across a sequence is a rig artifact
     (automatic negative for that rig); one fixed in world coordinates is real, and can be re-projected into the
     far, oblique views of the same sequence as an automatic positive;
   - **augmentation:** random yaw shift of the equirect and pasting real rig patches from problem Mapillary rigs;
   - **RampNet as a prior:** opposing curb ramps across a road mark likely crossings (ignore-mask or positive);
   - **multi-teacher consensus** (point-grounding VLM, segmenter, multi-view) on unlabeled Mapillary panos, with
     disagreements routed to PS validators rather than Jon.
7. Check whether RampNet's 214k NYC/Portland/Bend panos are still stored: they are outside every crosswalk
   evaluation city and need no new scraping.
8. Later, scoped tests: a foundation backbone (DINOv2/v3) with adapters; bird's-eye ground view; dated aerial
   labels in Mapillary-rich cities (needs Jon's approval beyond the placement test).

## 8. Result of 7.1, threshold half (2026-12-11, stored predictions, no GPU)

Raising each s6 model's threshold until its rig-masked false alarms on the 119 confirmed-empty panos equal its
paired s4 seed's (6 / 4 / 10), Juneau marks found within 25 m (of 110):

| model | s4 seed (hits, FA) | s6 at matched FA: threshold, hits | difference |
|---|---|---|---|
| s6 full seed 1 | 63, 6 | 0.59, 45 | -18 |
| s6 full seed 2 | 59, 4 | 0.65, 24 | -35 |
| s6 full seed 3 | 77, 10 | 0.60, 41 | -36 |
| s6 half seed 1 | 63, 6 | 0.63, 30 | -33 |
| s6 half seed 2 | 59, 4 | 0.41, 39 | -20 |
| s6 half seed 3 | 77, 10 | 0.54, 46 | -31 |
| step control (s4 data, 1,397 steps) | 63, 6 | 0.32, 63 | 0 |

So s6 did not just shift its scores: its new false alarms are as confident as its true hits, and at s4's
false-alarm level every s6 model finds fewer crosswalks than s4. **No threshold rescues s6.** The step control
matches s4 exactly, so the cause is the auto data. In-sample (threshold picked on the same empties), which only
makes s6 look better, so the conclusion is safe. Script and numbers: s6_fa_matched/.
Prior work found afterwards that this proposal must build on: crosswalk_s7 (a positive-unlabeled arm, branch
crosswalk-supervision-s7, stopped when its leak gate failed: 15 of 121) and the crosswalk_s8 pre-registration
(Juneau in training, branch crosswalk-s8, awaiting Jon), plus an inventory survey already in the labeler's
untracked reports/ and RampNet docs/crosswalk_prior_work/ (LA, Austin, Paris, Bend, Calgary, Portland, Arlington).
