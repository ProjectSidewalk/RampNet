# Rio Linda (#309): a new rig, and rolled curbs

**Status (2026-12-07): reviewed, rolled-curb ruling applied (§6), not in `BENCHMARK_SPLITS`.** `benchmark/rio_linda/` holds 125 panoramas,
their detections and Jon's `verdicts.json` (single rater). The review found a class the rubric
didn't cover, **rolled curbs**. Jon ruled after the review that they are **not curb ramps**
(`benchmark/RUBRICS.md` §1, Class rulings). The ruling was applied to the verdicts from Jon's own
per-pano reasons (§6): unbiased precision is **0.739** and recall **0.667**.

**Registration, precisely.** Rio Linda is not in `BENCHMARK_SPLITS` (`scripts/export_benchmark.py`),
`low_floor_sweep.ALL_SPLITS` or `rampnet.eval`'s `PINNED_SPLITS` / `POOLED_SPLITS`, so analyses
that name their splits don't include it. But
`rampnet.bundles.scored_splits()` treats any bundle with a `verdicts.json` as scored, so its
consumers already count it: `cascade_cost_35.py --summary` lists it as a gap (no op_cache), with
the committed `analysis_out/cascade_cost_35/summary.json` regenerated to match, and
`benchmark_power_135.py` discovers it. The seam audit in
`analysis_out/seam_nms_default_248/bounds.json` reads every `benchmark/*/records.jsonl` and now
lists it too (0 seam peaks). Whether `scored_splits()` should count it before registration is
open (below). The bundle is in PR [#309](https://github.com/ProjectSidewalk/RampNet/pull/309).
The labeler run is in [sidewalk-auto-labeler PR 204](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/pull/204).

## 1. What the split is for

- **Deployment target.** Rio Linda, CA, is a Project Sidewalk city (`rio-linda-ca`, crowd labelling since
  2026-12-02) whose imagery is Mapillary. The split measures the detector on that imagery before
  any AI labels are sent.
- **A new rig.** Every pano in the run is a Labpano Pilot One at 7680x3840, from one contributor
  (`marker_geo1`, CC BY-SA 4.0), captured 2026-01/02. No other split uses this camera, so no
  other city's precision and recall carry over.
- **A new streetscape.** Unincorporated Sacramento County builds rolled curbs as the residential
  standard (§4). No earlier split had them at this density.

## 2. The bundle

| | |
|---|---|
| source run | labeler `runs/rio_linda/results.jsonl` (sha256 `bfb226f2…`): 20,251 Mapillary 360 panos, 16,462 after 5 m thinning; main `406a2c9`; model `606a1195`; klone job 43901827 |
| sample | 5 top / 95 random / 25 empty, seed 0, min confidence 0.55, 30 m spacing (`sample.json`) |
| imagery | 125 native panos pinned in `imagery_manifest.json` (digest `b1aaa9c488521a84`); `panos/` git-ignored |
| archive | `makelab2:/projects/makeabilitylab/sidewalk-auto-labeler/runs/rio_linda/`, including `benchmark_bundle_309/panos/` (verified with `rio_linda_stage_2026-12-06.SHA256SUMS`) |
| overlay | an opaque logo patch over the nadir on every pano, measured by `scripts/analysis/nadir_band_match.py` into `nadir_band.json`: y 0.756–0.779 on the pickup mount (123 panos), 0.729 on a flat-rack mount (2). The labeler's rig mask starts at y 0.772 (49° dip), so on 120 of 125 panos (the 2 flat-rack ones included) a strip of the patch's top edge is unmasked: up to 0.016 high on the pickup mount, within the stated ±0.01 on 50 panos, and 0.044 on the flat rack. No scoring effect: the lowest detection in the bundle is at y 0.680 |

## 3. The review as made (2026-12-06/07, before the ruling)

`python scripts/score_validation.py benchmark/rio_linda`, duplicates scored as false positives:

| subset | precision (95% CI) | recall (95% CI) |
|---|---|---|
| unbiased (random + empty, 120 panos) | **0.863** (0.783–0.916), 88 / 102 | **0.667** (0.583–0.741) |
| all 125 | 0.886 | 0.677 |

25 detections and 60 missed-ramp marks were `unsure`, plus 1 duplicate. Juneau, for comparison,
scored 0.978 / 0.664 unbiased.

**The unsure missed marks are partial.** Jon marked rolled-curb corners mainly in panos where
RampNet had already called one corner a ramp. Many rolled corners elsewhere carry no mark, so
the marks can't be used to count rolled corners or to score recall either way.

## 4. Rolled curbs: what they are

A rolled curb is a low, curved curb face that a car can drive over, so a driveway can go
anywhere along the frontage without cutting the curb. Where the sidewalk is attached, a rolled
curb at a corner gives a sloped transition to the street that looks like a curb ramp but isn't
built as one.

- **The governing standard.** Sacramento County Improvement Standards, Section 4, §4-19: "Type
  1A Curb and Gutter has a curb that has a rolled shape so as to allow vehicle access across the
  curbing, as with a driveway, at any location. Type 1A Curb and Gutter shall be standard on
  Minor Residential and Primary Residential streets with attached (monolithic) sidewalk."
  Standard Drawing 4-30 (03/2018) draws Type 1A rising about 3⅝ in over 10 in, roughly 36%.
- **The County's ramps are built in vertical curb.** Drawing 4-56 builds corner ramps (8.3%
  maximum, with a detectable warning surface) in "Type 2 Reinforced Curb", and §4-19 requires
  Type 2 Reinforced at curb extensions on residential streets whichever curb the street uses.
  Drawing 4-16 allows Type 1A on the outside of an elbow but notes "only one sidewalk ramp on
  outside of curve required". The rolled curb alone doesn't count as the ramp.
- **City of Sacramento** Standard Drawing T-11 (April 2020) shows its rolled "Type 1" beside
  the vertical "Type 2". T-221 (speed humps) adds bollards "on sidewalks with rolled curbs" and
  none "where Type 2 curb & gutter is present", because drivers can go around the hump over a
  rolled curb. Rio Linda is unincorporated, so the County standard, not the City's, applies.
- **FHWA**, *Designing Sidewalks and Trails for Access, Part II* (2001), §5.6: "design a rolled
  curb and eliminate the driveway ramp. Drivers are able to travel over the curb, so the
  sidewalk corridor can remain level. Rolled curbs are most common in residential
  neighborhoods." Figure 5-9 calls it an "ACCEPTABLE DESIGN" for driveways. The guide's
  curb-ramp chapter doesn't offer it as a ramp.
- **Highway terms.** FHWA's *Flexibility in Highway Design*: "There are two types of curbs:
  barrier and mountable." The AASHTO Green Book's terms are vertical and sloping (quoted
  secondhand in a National Academies report; the Green Book itself is paywalled and not read).
- **Accessibility standards.** A curb ramp's running slope is 1:12 maximum and its cross slope
  1:48 (2010 ADA Standards §406.1; PROWAG R304.2). A rolled curb is about four times steeper.
- **The one user study found.** City of Toronto, *Accessibility-Focused Site Visits* (Aug 2023),
  p. 8: wheelchair users said a 33% rolled curb between a multi-use trail and a sidewalk "felt
  safer than a barrier curb", and its design "allows for cane detection". That curb was 2 in high
  at a trail edge, not at a street crossing. Some users can cross a gentle rolled curb; that
  doesn't make it a ramp.

Sources:

- [Sacramento County Improvement Standards](https://development.saccounty.gov/us/en/county-engineering/improvement-standards.html)
  (Section 4 PDF: §4-19 on p. 31, Drawing 4-30 on p. 68, 4-56 on p. 90)
- [City of Sacramento transportation standard drawings](https://www.cityofsacramento.gov/content/dam/portal/dou/Specs-Drawings/Transportation.pdf)
  (T-11 on p. 1, T-221 on p. 40)
- [FHWA sidewalk guide, Part II, ch. 5](https://www.fhwa.dot.gov/environment/bicycle_pedestrian/publications/sidewalk2/sidewalks205.cfm)
- [FHWA curbs](https://www.fhwa.dot.gov/planning/css/resources/csecurbs)
- [Green Book curb types, via NAP](https://nap.nationalacademies.org/read/13849/chapter/2)
- [Access Board ADA guide, ch. 4](https://www.access-board.gov/ada/guides/chapter-4-ramps-and-curb-ramps/)
- [PROWAG technical requirements](https://www.access-board.gov/prowag/technical.html)
- [Toronto site visits](https://www.toronto.ca/wp-content/uploads/2024/08/9776-Accessibility-Focused-Site-Visits-Aug-11-Final-AODA.pdf)
- [City of Vancouver, WA, T01-01B](https://www.cityofvancouver.us/wp-content/uploads/2024/03/T01-01B.pdf)
  (note 10: thickened sidewalk behind rolled curb and gutter)

Not established: when Rio Linda's existing rolled curbs were built. The County's 1973 standards
on the same page are a scan with no text, and weren't searched.

## 5. What the unsure points were

Jon's notes are per pano, so `benchmark/rio_linda/rolled_curb_causes.json` records Claude's read
of each unsure point. Each read comes from a native-resolution crop centred on the point, and
each entry is keyed by pano and its index in `dets` or `missed`. These are **not verdicts**.

| cause | unsure detections | unsure missed marks |
|---|---|---|
| rolled curb at a corner, no separate ramp | 18 | 15 |
| rolled curb at a driveway apron | 0 | 4 |
| other (flush commercial corner, island, gravel shoulder, …) | 5 | 4 |
| too far or small to call from a crop | 2 | 37 |

Four detections that Jon marked **correct** are, by his notes, real ramps on a rolled-curb
street: 1408697707119700 dets[0] and dets[2] (yellow tactile warnings), 1869081520638531
dets[0] (grooves "put into that design") and 1664036831670865 dets[0] ("a grooved curb ramp in
front of a driveway"). At these spots the section was lowered further to the street than the
rolled curb. The ruling keeps these as curb ramps because of the lowered section, not the
surface treatment. (That the section was lowered is Jon's read of the imagery, 2026-12-07.) In
all, 10 `true` detections sit on the 9 panos whose notes mention rolled or sloped curbs (the
first three above among them); §6 covers the rest.

## 6. The ruling applied (2026-12-07)

Jon then added a per-pano reason for every unsure point (verdicts revision 2, commit
`0dae05e2`). That revision also set one top-stratum unsure detection to false (a concrete
patch around a light post), and added two unsure missed marks. With those reasons, the ruling
was applied **without re-rating**. Claude, at Jon's direction, set to false the **20 unsure
detections on the 17 panos whose notes give a rolled or sloped curb as the reason**. They are
listed in `verdicts.json` `review_notes`. Where Jon's notes and Claude's crop reads
(`rolled_curb_causes.json`) differed, the notes decided.

**`true` verdicts were not re-examined.** The ruling was applied only to `unsure` detections. The
10 `true` detections on the 9 panos whose notes mention rolled or sloped curbs keep the verdicts Jon
gave before the ruling. Review 1 of #309 looked at some of them in native-resolution crops:
2437175733372908 dets[0] (`true`, confidence 0.61) shows a rolled corner with no tactile surface
or grooves the reviewer could see; 1670916487228193 dets[0] (`true`) is similarly hard to call;
2143733846456038 dets[0] is clearly a grooved ramp. It also noted that 1408697707119700 dets[3],
now `false` under the ruling, sits on the corner apex next to a grooved panel on the same
corner. A `true` → `false` flip on a random-stratum pano moves unbiased precision by about 0.008
(87 / 119 = 0.731). Whether these get a second look is Jon's call (below).

`python scripts/score_validation.py benchmark/rio_linda`:

| subset | precision (95% CI) | recall (95% CI) |
|---|---|---|
| **unbiased (120 panos)** | **0.739** (0.654–0.810) | **0.667** (0.583–0.741) |
| all 125 | 0.757 (0.681–0.820) | 0.677 (0.601–0.744) |

Reviewer-rated confidence: **medium**, because this was Jon's first time judging rolled curbs.
Four detections still abstain:

- **1328536452364197**: a rolled curb too far away to tell whether the section was lowered;
  Jon kept it unsure.
- **1444864300380976**: the sidewalk dips on both sides of a driveway to meet it. FHWA calls
  this a *parallel ramped driveway crossing* (§5.5, Fig. 5-8: "very similar to a parallel curb
  ramp"). Whether a detection on one counts as a curb ramp is **not yet ruled**.
- 1274902528031265 (too far, bad angle) and 1499128751614442 (a concrete patch around a light
  post).

Unsure missed marks on rolled corners were left in place: they abstain either way, and the
rolled corners were only partly marked.

**What's open.**

1. Registration in `BENCHMARK_SPLITS` is Jon's call. Rio Linda will read lower than other US
   cities for a reason one view doesn't fix: a rolled corner and a ramp look alike from the
   street.
2. A ruling on parallel ramped driveway crossings.
3. Whether `rampnet.bundles.scored_splits()` consumers should count Rio Linda before it is
   registered (today they do, because `verdicts.json` exists; see the status note above).
4. Whether the `true` verdicts on rolled-curb panos get a second look under the ruling
   (2437175733372908 and 1670916487228193 first; 1408697707119700 dets[3] with them).

**Downstream.** In Rio Linda, a RampNet CurbRamp label on a rolled corner is a false label,
and the crowd would label that corner NoCurbRamp. Submission to `rio-linda-ca` is on hold, now
with a precision of 0.739 at 0.55 to decide on. Whether rolled curbs become hard negatives in
training is open.
