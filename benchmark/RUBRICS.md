# Rubrics for every human-review pass in this benchmark

**Why this file exists.** A verdict whose definition lives only in a docstring is a verdict nobody
else can reproduce — a second rater would have to read source to learn what they were being asked.
These rubrics were extracted from the tools that produced them so they sit **beside the data they
describe**, and so a rating pass can be repeated without reverse-engineering it.

Four human passes exist, a fifth is drafted (§5), and a sixth — corner-level cluster review (§6) —
is pre-registered with no review done yet. Each is defined below, with the tool that
renders it and the file its judgments land in.

---

## 1. Ground-truth verification — `benchmark/<city>/verdicts.json`

**Tool:** `python scripts/gt_gallery.py benchmark/<city>` → open `index.html` → Export.
**Scored by:** `scripts/score_validation.py`, and `rampnet/detection_eval.build_ground_truth`.

The reviewer does two things per panorama: judge **every model detection**, and **scan the whole
panorama** for ramps the model missed.

### Per-detection verdicts (`dets`)

| verdict | meaning | effect on ground truth |
| :--- | :--- | :--- |
| `true` | a real curb ramp | becomes a **GT point** |
| `false` | not a curb ramp | contributes to neither set (counts as an FP) |
| `"unsure"` | cannot tell from this imagery | becomes an **ignore point** — no model is rewarded or penalised there |
| `"duplicate"` | a second detection of a ramp already counted | neither; a redundant hit is charged as an FP by the matcher |

### Missed-ramp marks (`missed`)

Points the reviewer adds where the model detected nothing. A mark with `unsure: true` becomes an
**ignore point** rather than a GT point.

### The complete-scan attestation (`no_missed`)

Set when the reviewer has scanned the whole panorama and is confident nothing was missed. **This
gates recall**: a panorama is only counted in recall when its missed-ramp check is confirmed —
either `no_missed` is set, or at least one missed mark exists. Without that gate, unscanned panos
would deflate recall and over-weight the ones where a miss happened to be found.

### ⚠️ Resolution fairness (issue #26)

`gt_gallery.py` renders crops **and** the full-panorama view at the **model's input resolution
(4096×2048), never the native image**. Mapillary panos are commonly 11000×5500 and GSV up to
16384×8192; showing a reviewer more than the model saw would bias recall. The full-pano view has
pan/zoom so a reviewer scanning for misses sees exactly the model's pixels.

### Reviewer notes

`review_notes` (split-level: what fought the rubric, how confident the reviewer is) and per-pano
`note` both round-trip through the tool, so re-reviewing a city revises its caveats instead of
silently deleting them. `score_validation.py` prints `review_notes` above the numbers.

### Detections-only variant (#278)

`gt_gallery.py --detections-only` builds a page for a review that reads **precision only**, first
used for the Lyon top-up (`benchmark/lyon_topup278/`). The verdict meanings above are unchanged and
every detection is judged the same way. There is **no missed-ramp pass**: the page hides the
missed-ramp bar, the `m` key and pano clicks mark nothing, a pano counts as done once its detections
are judged, and the export writes `missed: []` and `no_missed: false` for every pano. By the gate
above, no pano of such a review enters recall, so **recall is never read from it**.

### Class rulings

| question | rule | stated |
| :--- | :--- | :--- |
| Does a curb cut for a bike lane count? | **No.** A cut that serves a bike lane, not a pedestrian crossing, is not a pedestrian curb ramp. | Jon Froehlich, 2026-10-04. It arose from a pano note in the Bayonne review (#159) and was stated after that review, so earlier splits were not re-checked against it. |
| Does a diagonal corner ramp get one label or two? | **It depends on size and orientation.** A diagonal ramp large enough to cleanly serve crossings in both orthogonal directions takes **two** labels, one per direction. A small diagonal ramp that points into the intersection takes **one**. | Jon Froehlich, 2026-10-19. It arose from a pano note in the Juneau review (#254) and was stated after that review, so Juneau's verdicts and earlier splits were not re-checked against it. Budapest's review had already marked broad diagonal aprons as two (its `review_notes`). |
| Is a rolled (mountable) curb a curb ramp? | **No.** A rolled curb (a low, curved curb face that cars drive over; Sacramento County's "Type 1A") is not a curb ramp, even where it is the only transition at a corner: it doesn't meet a curb ramp's slopes (about 36% against 1:12), and the standards that define rolled curbs treat them as driveway details. A corner with only a rolled curb has **no curb ramp**: a detection there is **false**, and the reviewer does not mark it as a missed ramp. Where the corner has been rebuilt with a ramp, a section lowered further to the street than the rolled curb (in Rio Linda these carry grooves or a yellow tactile warning surface), that ramp **is** a curb ramp. The lowered section is what counts; grooves or tactile paint on an unlowered rolled curb would not make it one. | Jon Froehlich, 2026-12-07. It arose from the Rio Linda review (#309), where rolled curbs are the residential standard; the ruling came after that review, whose rolled corners were marked `unsure` and only partly marked as missed. It was then applied to Rio Linda's verdicts without re-rating, from Jon's per-pano reasons: 20 `unsure` detections on rolled or sloped curbs became `false`; `true` verdicts were not re-examined (`docs/rio_linda_split_309.md` §6). Earlier splits were not re-checked against it. |

---

## 2. Incremental-FP A/B spot-check — `benchmark/<city>/incremental_fp_tags.json`

**Tool:** `python scripts/analysis/operating_point_curve.py gallery --city <city>
--op-threshold 0.25 --upper 0.55 --panos benchmark/<city>/panos --out <dir>`
**Scored by:** `scripts/analysis/low_floor_sweep.py corrected`.
**Issue:** #55, riding on #54.

**The problem it solves.** The benchmark's GT was assembled during a review of RampNet's detections
at a 0.55 floor. So an unmatched prediction *below* 0.55 may be a real ramp the GT never had a
chance to record — the left half of the PR curve understates precision by construction. This pass
converts that bound into a number.

**The population:** unmatched predictions scoring in `[0.25, 0.55)` — the "incremental" FPs.

| tag | key | meaning | effect |
| :--- | :--- | :--- | :--- |
| **A** | `a` | **a real ramp the GT missed** | re-counted as a **true positive** |
| **B** | `b` | **a genuine false positive** | stays an FP |
| **U** | `u` | unsure | excluded, and widens the **error band** |

The gallery pre-flags **likely duplicates** — a prediction within `2R` of an already-detected ramp
is a double-count of one ramp rather than a find, which is precisely the distinction the A/B
question turns on. Between `2R` and `3R` is ambiguous territory where genuine corner pairs live.

**Tag ids are `{pano}_{x:.5f}_{y:.5f}`** — coordinates are part of the identity, so a re-extraction
that moves a peak orphans the tag. `low_floor_sweep.py tagcheck` exists to catch that, and should
be run after any re-extraction. *(Checked 2026-07-31: 8/8 cities, 100% of tags still resolve.)*

---

## 3. Miss taxonomy — `benchmark/miss_taxonomy_46/silent__<rater>.json`

**Tool:** `python scripts/analysis/make_tagger.py benchmark/miss_taxonomy_46/silent_gallery`
**Scored by:** `scripts/analysis/tag_results.py`.
**Issue:** #46.

**This rubric travels inside each verdict file** (`scheme` field), which is the pattern the two
passes above should adopt — the file is self-describing, so it can never be compared against a
different rubric by accident. The gallery is committed, so this pass is repeatable today.

The question for each crop: **are the ramp's own pixels present, in the model-resolution panel, and
carrying its appearance?**

| verdict | meaning | programme |
| :--- | :--- | :--- |
| `visible` | the ramp itself is resolvable | **vocabulary — the sourcing target** |
| `context-only` | ramp not resolvable; crosswalk / apron / curb-cut cues imply one | learnable, from scene layout |
| `occluded` | something is physically in the way (**even if still identifiable**) | capture |
| `lighting` | exposure **destroyed** it — clipped white or crushed black | capture |
| `surface` | debris, snow, leaves, construction covering it | environment |
| `not-a-ramp` | nothing ramp-like here | GT error |
| `definition` | imagery clear; whether this **class** counts is the question (e.g. at-grade median cut-through) | rubric question |
| `unclear` | cannot tell even with context | excluded from every rate |

Full guidance, including worked cases, is rendered into the tagging page itself by
`make_tagger.py`.


---

## 4. Curb-ramp labelling — `manual_labels/*.txt` (the 1,000-pano `manual_gold` pass)

**Stated by:** Jon Froehlich, 2026-08-18.
**Issues:** #130, #132.

**This rubric is retroactive, and that is worth saying plainly.** The original 1,000-pano pass
(3,919 ramps, 207 negative panos) ran without a written rubric — `benchmark/manual_gold/gt_source.json`
records the *format* and the independence of the pass, but never what counts as a ramp. Sections 1–3
above cover the verdict GT, the FP spot-check and the miss taxonomy; the labelling pass that produced
the largest ground-truth set in this benchmark was not among them.

The gap has a measured consequence: #130 found **11 ramps double-marked across the 360° seam**, a
systematic error the rule below would have prevented, and one that survived because the labelling
viewer clamped its crop window instead of wrapping it — so a reviewer never saw the two halves as one
object.

Written down now so that a second pass measures **labelling disagreement** rather than
labelling disagreement *plus* undocumented rubric drift. Anyone comparing two passes must check
they were made under the same version.

| question | rule |
| :--- | :--- |
| Does a driveway count? | **No.** Driveway aprons are not curb ramps, however ramp-like they look. |
| Where does the point go? | On the **centre of the ramp, or just below the TSI** (the truncated-dome panel). |
| How far out do you mark? | **Every ramp you can see.** No distance cutoff. |
| May you mark a ramp you infer? | **No.** Only ramps you can actually see. A crossing implying a ramp is not a ramp. |
| Partial occlusion? | **Mark it**, if enough of the ramp is showing that you can confidently call it a ramp. |
| A ramp split by the panorama edge? | **One ramp.** We are marking *physical* ramps; the seam is an artifact of the projection. |
| Unsure? | **Yes** — mark the ramp and flag the point `unsure`. A coerced verdict is noise; an abstention is data. |
| A pano with no ramps? | The labeller must **explicitly attest** that this pano contains none. Silence is not a negative. |
| Resolution? | Label at **full stored resolution** — give the human every pixel. See the note below. |

### Tooling this rubric requires

- **A seam check.** The viewer must be able to shift the seam (90° / 180°) with the labels attached,
  so a labeller can confirm a judgment is not an artifact of where the edge happens to fall.
  `scripts/analysis/seam_review.py` implements this as its A/B views.
- **A wrapping crop window.** Not a clamping one. `rampnet/geometry.py::crop_left` is the shared
  definition; `scripts/gt_gallery.py` clamped, which is the direct cause of the #130 defect.

### The resolution question, and why it does not conflict with #26

#26 requires model-resolution review for **verdict GT**, so that recall is not inflated by ramps the
model's downsampled input never contained. That is right *for scoring*.

It is not right for labelling. Ground truth about **what ramps physically exist** must not depend on
our model's input size, or the truth changes whenever the model does. So: label at full resolution,
and **record each mark's apparent size** so a scorer can filter to "what the model could have seen"
afterwards. One pass then serves both purposes and survives a change of input resolution.
`scripts/analysis/miss_gallery.py` already computes that parity metric.

For `manual_gold` specifically the question is moot: all 1,000 panoramas are stored at 4096×2048,
which is exactly the model's input size, so reviewer pixels and model pixels are the same thing.
It binds for splits stored larger — richmond at 12288 and bend at 16384.

### Known open question

Whether two marks close together are one ramp or two is **not** settled by this rubric, and cannot be
settled by a rule. `manual_gold` holds 234 within-radius pairs away from the seam, 87 of them at
near-identical elevation on the horizon, and those are overwhelmingly genuine adjacent far-field
ramps. Adjudication is per-pair and human: `scripts/analysis/seam_review.py` for the seam cases,
nothing yet for the rest.

---

## 5. Curb-ramp tag review — `benchmark/tag_review/<rater>.json` (working draft)

**Rubric:** [`docs/tag_rubric_draft.md`](../docs/tag_rubric_draft.md), the block between its
`rubric:begin` / `rubric:end` markers. **Status: a working draft, changed as we learn from using it.**
**Protocol:** [`docs/tag_review_protocol.md`](../docs/tag_review_protocol.md).
**List:** `benchmark/tag_review/review_list.csv` (500 items; built by
`scripts/analysis/tag_review_list.py`).
**Scored by:** `scripts/analysis/tag_review_agreement.py`.
**Issue:** #86 (RampNet 2.0 plan item 3).

Like §3, the rubric travels inside every rater file: its version, its sha256 and its full text,
and the agreement script refuses two files rated under different text. No rater file exists yet.

---

## 6. Corner-level cluster review — `benchmark/<city>/cluster_review/assignments.json`

**Rubric version:** `1` (`rubric_version` in every file; files made under different versions must
not be compared or pooled — `rampnet.cluster_review.agreement` refuses them).
**Tool:** `python scripts/cluster_review_gallery.py benchmark/<city>/cluster_review` → open
`gallery/index.html` → Export.
**Loader / validation / agreement:** `rampnet/cluster_review.py`, `scripts/cluster_review_agreement.py`.
**Scored by:** the auto-labeler's `scripts/cluster_review_score.py` (reads the file as data).
**Protocol (pre-registered sampling, schemas, metrics, decision rule):**
[`docs/cluster_review_protocol.md`](../docs/cluster_review_protocol.md). **Issue:** #224.

**The question.** For one review unit — an intersection window (all its corners, 30 m radius) or a
30 m mid-block window — *which of these labels are the same physical curb ramp?* Every label in the
window is shown as a pano crop and as a dot on an aerial image; it opens grouped the way one
clustering arm (the **seed**) grouped it, and the reviewer corrects the grouping. The output is a
label → ramp assignment on a frozen label snapshot, so every clustering rule can be scored against
the same answer without placing anything.

### What is one ramp

| question | rule |
| :--- | :--- |
| A dual-direction corner apron (one wide apron serving two crossings)? | **Two ramps**, one per direction of travel — the same rule as the #116 box rubric (§ box rule line 4). |
| Two ramps at one corner a few metres apart? | **Two ramps.** Nearness is not identity; that is the error this pass exists to see. |
| A driveway apron? | **Not a ramp** (§4's rule). Its labels are `not_ramp`. |
| A median cut-through / refuge-island ramp? | **A ramp**, one per curb face the path crosses. |
| The same ramp seen from several panos? | **One ramp.** Put every label of it in one group, whatever the seed did. |
| A ramp that no label covers (visible on the aerial or in a crop)? | One **`uncovered`** point, clicked *at the ramp* on the aerial. Only ramps inside the window. |
| A label on something that is not a curb ramp (fire hydrant, crosswalk paint, driveway, car)? | `not_ramp`. |
| Cannot tell which ramp a label is on, or whether it is one? | `unsure` — it **abstains**: excluded from every metric, never coerced. |
| Cannot judge the unit at all (trees or shadow hide the corner on the aerial, construction, imagery missing or unusable for the window)? | Mark the unit **can't judge** and write why (`cant_judge_reason`, required). It counts in no metric and is listed with its reason. **Not** for a unit that is merely hard — many labels or confusing geometry is what this review is for. Windows over bridges, covered ways or streets below grade are already excluded from the sample (protocol rule 6b). |

### Label classes and group keys

Each label of a complete unit gets exactly one of: a ramp key (`r1`, `r2`, … — the group it is in),
`not_ramp`, or `unsure`. Ramp keys are local to the unit and carry a position (`ramps[r].lat/lng`):
the mean of the group's labels' server positions unless the reviewer placed the ramp point by hand.
Positions are used only for the inventory calibration, never for split/merge.

### The complete attestation

A unit counts only when marked **`complete`**: the reviewer asserts every label in it is assigned
and every ramp in the window that no label covers has an `uncovered` point. Like `no_missed` in §1,
silence is not a negative; an incomplete unit contributes nothing. Export refuses a complete unit
with an unassigned label.

### Resolution

Crops are cut at **45° field of view and saved at 512 px**, i.e. sampled at the model's
4096×2048-equivalent resolution (a native-resolution crop resampled to that scale), so crops are
comparable across the 16384 / 13312 / 3328-wide rigs. The question is identity, not detection, so
the #26 fairness rule binds less here; the scale is fixed so a rig's resolution cannot change the
answer. The aerial is a north-up ±35 m mosaic whose source and attribution are recorded per bundle
(`snapshot.json`) and per unit.

### The seed biases toward itself

A reviewer shown the deployed grouping is more likely to accept it than a reviewer shown another
arm's. So the second-rater subset is re-seeded: half of the double-rated units open with the
**fusion** grouping instead (`rater_b_seed` on the unit), and inter-rater agreement is reported
split by whether the two raters saw the same seed. A seed effect is a finding, not noise.
With one rater (protocol, Amendment 2), the double-rated units are the same rater's re-review,
≥ 7 days later. That agreement is intra-rater, and the seed split measures anchoring within one
person.

### City inventories are hidden until complete

Where a city publishes a curb-ramp inventory, its points appear on the aerial **only after** the
unit is marked complete, so the reviewer's ramp count is independent of it (the calibration in the
protocol depends on that). The first reveal sets a sticky `inventory_seen`; reopening or editing the
unit afterwards sets `edited_after_inventory`, and such units are dropped from the inventory
calibration. Correct a unit after the reveal only if you are sure the correction does not come from
the inventory, and say so in the unit's note.
Since protocol Amendment 5 (2026-11-03) the inventory is never shown in a retest build, and in the
first pass it is withheld on double-rated units until their retest is exported, so the reveal
cannot teach the retest where the ramps are.
In practice (added 2026-11-03, protocol Amendment 5a): every pilot unit is double-rated, so the
pilot gives no inventory feedback at all. A unit's inventory appears only after its retest is
exported, the file is saved into the bundle as `assignments__<rater>-retest.json`, and the
role-a gallery is rebuilt; the retest build itself never shows it.

### What is scored

Human labels in a window are reviewed like any other, but they are **excluded from scoring** in
every arm, and a label an arm does not hold counts as that arm's singleton cluster, so every arm is
scored on the same labels (protocol, "Metrics"). An uncovered point within 1 m of a ramp point is
refused by the tool: it is that ramp.

### Notes

A per-unit `note` and a file-level `review_notes` block (reviewer, date, confidence, summary,
caveats) round-trip through the tool as in §1. Nothing scores them.

### Timing

The tool records `elapsed_s` per unit: seconds the unit was on screen with the tab visible and
with keyboard or mouse input in the last 60 s (1 s ticks, each capped at 2 s; after 60 s without
input the clock pauses). The
issue's "about a minute a unit" is a **guess**; the pilot measures it.
