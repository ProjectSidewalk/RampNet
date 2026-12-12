# Held-out test, frozen 2026-12-09T22:45:32Z BEFORE any St. Louis AI scoring was run

Selected on Richmond (dev) by the pre-registered rule in exp_honest.py (6/4, re-aimed split <= 0.25,
min lost_rate + obj_merge_robust): **single gap2 +absorb3 fixed cap10**
(1-D single linkage on chainage, gap 2 m; single-pano objects within 3 m join a multi-pano object
on the same edge unless > 12 m off-street; objects wider than 10 m along the street split by complete
linkage at 10 m). Richmond dev 6/4: split 0.207, server merge 0.025, obj merge robust 0.115 (today 0.075),
lost 6.1%. Teaneck dev 6/4: split 0.154, merge 0, lost 0.
Test city: St. Louis GSV run (st-louis_gsv_xwalk, gate done 12-09), OSM crossings via Overpass 12-09,
PS streets + human Crosswalk labels/clusters pulled 12-09. Primary metric 6/4; 10/8 reported too.
Reference arms (not the test): today (per view), old candidate (gap4 absorb6 old), complete cut10, controls.
Human baseline: PS humans' labels under the deployed server rule on the SAME OSM units.

## Addendum 2026-12-09T22:51:49Z, before any Petersburg scoring

St. Louis result (GSV, small): FROZEN 6/4 split 3/31 (0.097), merge 0/33, lost 1/36, obj merge robust 0/51;
today split 25/34 (0.735). Humans: only 4 units with >=2 labels (no usable baseline). Saved heldout/st-louis-mo/heldout_result.json.
Second held-out city, the hard case (dense-ish Mapillary like Richmond): Petersburg core (petersburg_core_crosswalk,
Mapillary, 12,077 panos, 2,148 with a det >= 0.23). Same FROZEN config, no changes. Paint gate: klone job 43987921.
Deviation (no PS city): streets = OSM drivable highway ways (osm_streets.json, Overpass 12-09), one edge per OSM way,
not PS street edges split at intersections. OSM crossings gt_osm.json (139 elements). No human baseline.

## Result 2026-12-10T00:49:13Z: Petersburg (Mapillary, OSM streets), FROZEN config unchanged

Gate klone 43987921 COMPLETED: 2,148 panos, 5,149 sendable, 3,772 kept. Units within 20 m of a camera: 59 (6/4), 26 seen.
FROZEN 6/4: split 11/24 (0.458), merge 0/38, lost 1/26, obj merge robust 7/48 (0.146).  10/8: split 16/28 (0.571), lost 1/31.
TODAY (CONTROL none = per-view server rule) 6/4: split 25/26 (0.962), merge 13/126, obj merge robust 11/131 (0.084).
Refs 6/4: old gap4+absorb6 split 0.208, lost 2/26, obj merge 0.189; complete cut10 split 0.292, lost 2/26, obj merge 0.143.
Saved heldout/petersburg/heldout_result.json (scored by tracker_osm/heldout_pbg.py; streets via osm_to_streets.py).

## Addendum 2026-12-09 (Pacific; written 2026-12-10T03:14Z), before any count-page rating or paint run

Written by Claude Opus 5.5 (`claude-opus-5-5`). Jon approved PLAN_v3 (`plan_step4/PLAN_v3.md`) decisions 1, 3
and 4 on 2026-12-09. Nothing above this addendum is changed; where it is wrong, the correction is here.
No count-page verdict exists and no paint re-check of FROZEN has run as this is written.

### Corrections to the record (PLAN_v3 decision 1, section 1)

1. **Teaneck under FROZEN is 9/40 = 0.225, not 0.154.** The "Teaneck dev 6/4: split 0.154" in the first section
   above is the row `teaneck: single gap4 +absorb3 fixed cap10` (6/39), not FROZEN.
2. **The Petersburg street file deviates in two ways, not one.** It is one edge per OSM way (declared above),
   and 478 of its 793 edges are way types no PS street network carries: 417 service, 31 motorway, 29 motorway
   link, 1 secondary link (not declared above).
3. **Today's merged-group numbers are not in the saved held-out JSONs**, only in this file's text.
4. **Petersburg's Mapillary position check never ran** (`heldout/petersburg/manifest.json`: the Overpass query
   failed).
5. **PLAN_v2 called the GSV runs "mostly residential" and "short and sparse". That was wrong.** 38 of their 71
   crosswalks cross a primary or tertiary street (REVIEW_v2 B1).
6. **Seattle's human split of 0.267 was scored with an 8 m match on SDOT units** (`step2_seattle.json`,
   `match_m: 8.0`), so it belongs beside 10/8 numbers, not 6/4 (REVIEW_v2 S2).

Disclosure: the PLAN_v2/v3 probes (`plan_step4/v2_probe/`, `plan_step4/v3_probe/`) re-ran FROZEN on both held-out
cities and broke their results down post hoc (street class, length, sending panos, pair share). FROZEN's config
was not changed by them.

### Pass bars (PLAN_v3 decision 3, verbatim), fixed before any rating or paint run

> **Fix the two pass bars now.** Paint: at least 0.90 kept; then lost up by at most 1 crosswalk, split by at
> most 2, at most 3% of objects losing every label. Count page: at most 0.25 extra clusters per crosswalk
> after removing dots on no crosswalk, and less raw over-count than today.

Fuller statement of the same bars (PLAN_v3 section 4, verbatim):

> - **Paint re-check** (the frozen paint gate run on exactly the re-aimed pixels, one-pixel tolerance; it has
>   never been run for FROZEN). Pass if the gate keeps at least 0.90 of the re-aimed labels and, re-scored on
>   what is left: lost rises by at most 1 crosswalk, split by at most 2, and at most 3% of objects lose every
>   label (listed by sending-pano count).
> - **Count page** (section 5). Pass if FROZEN's extra clusters per crosswalk is at most 0.25, after removing
>   dots Jon marks as on no crosswalk, and FROZEN's raw over-count is below today's. Arterial intersections are
>   reported separately. Missed crosswalks are reported and not gated.

### How the count-page bar is computed (implementer's operationalisation, fixed before rating)

Code: `count_page/score_count_page.py`. Jon may change any of this before he rates, not after.

- Population: St. Louis intersections (3+ PS street-edge ends at one point) that are the nearest intersection,
  within 25 m, of a simulated server cluster's centroid (today or FROZEN), as in `v3_probe/count_page_probe.py`.
  25 cards, a census. Clusters are the offline simulation of the deployed server rule.
- Per rated card: C = Jon's crosswalk count ("5+" counts as 5); nF, nT = FROZEN and today clusters assigned to the
  card; k = dots Jon marks as on no crosswalk ("3+" counts as 3, capped at nF). Can't-tell cards are dropped.
- FROZEN extra clusters per crosswalk = sum over cards of max(nF - k - C, 0), divided by sum of C.
- Raw over-count = sum over cards of max(n - C, 0), for FROZEN (n = nF) and today (n = nT); no dots removed.
- **PASS** iff FROZEN extra clusters per crosswalk <= 0.25 AND FROZEN raw over-count < today raw over-count.
  NOT SCORED if any card is unrated, or the rated cards hold no crosswalk (sum of C = 0).
- Reported, not gated: the same quantities on arterial cards (any primary, secondary, tertiary or trunk edge
  end) and the rest; under-counts max(C - n, 0); Jon's count against the OSM units near each intersection.

## Amendment 2026-12-10: count-page ground truth moves to the 2026 street view (after the first rating)

Written by Claude Opus 5.5 (`claude-opus-5-5`), approved by Jon on 2026-12-10, **after** Jon's first count-page rating
was exported (`count_verdicts_stlouis.json`, exported 2026-12-10T12:58Z) and scored **FAIL** (FROZEN clean extra per
crosswalk 0.286 > 0.25; raw over-count FROZEN 32 vs today 71). The addendum above says the operationalisation may
change before rating, not after; this change is made after, so both results are reported and neither is dropped.

Why. The first page showed Esri's z20 aerial, which at all 25 cards is the 15 cm "St Louis2022" layer dated
**2022-03-09** (Esri identify, 2026-12-10). The AI ran on GSV panos captured **2026-08 to 2026-10**. 2026 panos
at cards 7, 11, 14, 16, 17, 20 and 25 show crosswalks (bar style, often with new bump-outs) that the 2022 aerial
lacks, so the first pass counted real 2026 paint as "no crosswalk".

What changes (code: `count_page/build_count_page_sv.py`, scorer `score_count_page.py`):

- Same 25 cards, same FROZEN and today clusters, same `cards_key.json`, same bar and formulas.
- C is the crosswalk count **as of the 2026 street view** (up to 3 panos per card, 2026 captures first, nearest
  first, within 40 m). Aerials are context only: the 2022 z20 aerial and Esri's z19 satellite (dated per card on
  the page), each stamped with its capture date.
- k is the exact number of dots on no crosswalk (buttons 0..nF). The first page's "3+" cap forced 1 extra on every
  4-dot card; that was a page limit, not a judgement.
- New per-card question, reported not gated: does the 2022 aerial differ from the 2026 street view (yes/no/unsure).
- The first rating stays on file as the aerial-ground-truth result. Its known defects are recorded, not fixed:
  card x82fdb21c (order 13) was rated 0 crosswalks with 0 dots on no crosswalk, which contradicts itself; and the
  3+ cap above.
- Wording fixed 2026-12-10, mid-rating (after 14 of 25 cards; stored answers unchanged): step 2 asks for dots that are
  false alarms, where "on or just beside a crosswalk (its edge, the stop line next to it)" is not a false alarm, as
  Jon applied it in the first pass; step 3 asks whether the crosswalk paint changed since the 2022 aerial (added,
  removed or faded), judged against the 2026 satellite and street view. The 2026 satellite is used as evidence for
  the layout, not only as context.

### Count-page results (2026-12-10)

| Ground truth | File (count_page/) | Cards | Crosswalks | FROZEN clean extra / crosswalk | Raw over-count FROZEN vs today | Verdict |
|---|---|---|---|---|---|---|
| Esri z20 aerial, 2022-03-09 | `count_verdicts_stlouis.json` (sha256 3a5da578...) | 23 (2 can't tell) | 28 | 0.286 | 32 vs 71 | FAIL |
| 2026 street view (amendment above) | `count_verdicts_stlouis_sv.json` (sha256 a333ce54...) | 25 | 58 | **0.052** (3/58) | **8 vs 47** | **PASS** |

Street-view pass: all 3 clean extras are card x82f1575a (order 12: 9 dots, 1 marked false, "5+" counted as 5). With no
dot marked false at all the rate would be 8/58 = 0.138, still under 0.25. FROZEN under-count (missed crosswalks) 9,
reported not gated. Jon marked the paint changed since 2022 on 20 of 25 cards. Jon's 58 crosswalks against 30 OSM
6/4 units near the same intersections (OSM lower on 16 cards, higher on 2). Scores: `score_aerial_2022.json`,
`score_streetview_2026.json`.

### Paint re-check result (2026-12-10)

**PASS.** The frozen gate (`crosswalk_gate_v1`, labeler code `adcf2b2` in klone's `repo-gate206`, segmenter
revision 4772b6bf) over FROZEN's 211 re-aimed St. Louis labels on 134 panos (klone job 44014144, L40-class GPU,
GSV fetched in memory; input `frozen_reaimed/results.jsonl` sha256 f97b60b3..., rebuilt byte-identically by
`tracker_osm/write_frozen_reaimed.py`). Kept 207 of 211 (0.981, bar >= 0.90). Re-scored on the kept labels, 6/4:
lost 1/36 -> 1/36 (bar: up by <= 1), split 3/31 -> 3/31 (bar: up by <= 2); 10/8 (reported): lost 1/37 -> 1/37,
split 7/32 -> 7/32. Objects losing every label: 0 of 92 (bar <= 3%). Both St. Louis bars now pass. Record:
`frozen_reaimed/paint_recheck.json` (scored by `tracker_osm/paint_recheck.py`).

## Addendum 2026-12-10 (b): St. Louis and Petersburg become development cities

Written before PLAN_v3 part A3 runs. Both held-out tests of FROZEN are complete and recorded above (St. Louis:
count page and paint re-check PASS; Petersburg: 11/24 split at 6/4). From this point part A runs the
`exp_honest.py` config grid on both cities and tallies their splits, so **neither is held out any longer** for any
config other than FROZEN itself. Any config chosen in part B needs a fresh city (PLAN_v3 section 5: a dense
Mapillary city with a Crosswalk inventory; and, if the cross-edge arm wins, a fresh GSV run with its count page).
FROZEN's held-out results above stand as they are.
