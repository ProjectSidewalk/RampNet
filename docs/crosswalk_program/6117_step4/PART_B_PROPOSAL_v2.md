# Part B proposal v2 (2026-12-10), after review by Fable 5.2 and Gemini 4 Carbon

Replaces the "Part B proposal" section of `PART_A_RESULTS_and_B_PROPOSAL.md`; that file is kept unchanged as
the record of what was reviewed. Reviews:

- Fable 5.2 (`claude-fable-5-2`): `plan_step4/partB_review/fable/REVIEW_partB_fable.md`
  with probes `probe1`-`probe7` beside it. Verdict: do not approve as written; approve after three changes.
- Gemini 4 Carbon (`gemini-4-carbon-high`, via agy, material on stdin, nothing uploaded from disk):
  `plan_step4/partB_review/carbon_structured.json` (raw stream `raw.ndjson`, runner `build_run.py`). 5 blocking, 6 should-fix, 1 minor.

Both reviews were copied from the session scratchpad into `plan_step4/partB_review/`.

**Caveat both reviewers' probes create.** Fable ran the proposed arms on the four development cities to test the
design, so their development outcomes are now known before the cost is fixed. The rules below are therefore
fixed on outside grounds (units, the Richmond cards, a pre-set margin), not by which arm they favour, and every
probe number quoted here is labelled as a probe.

## 1. What the reviews found, and my verdict on each (I checked each claim against the files)

| # | Finding | Who | Verdict |
|---|---|---|---|
| 1 | The cost is not a formula: pair share is higher-is-better beside counts, "lost + no clean group" double-counts the 10 Richmond crosswalks that are both, "pooled" lets Richmond (657 of 683 crosswalks) decide. Its unstated choices pick the winner: as written B3 wins (*probe*), with lost only B2 wins | both | **Confirmed.** My wording, not just an oversight of units |
| 2 | "No clean group" falls when detections are dropped, whatever the grouping does (FROZEN's own objects, detections dropped at random to B3's count: 68 → 43, *probe*) | Fable | **Confirmed.** Hiding must be counted on full-density detections |
| 3 | B1 at 4 m reaches 0 of the 13 across-edge splits in Petersburg, Teaneck and St. Louis (gaps 5.0-23.3 m); Richmond 6/27. So the GSV trigger cannot fire | both | **Confirmed** from `partA_splits.csv` (gap = centroid distance of the two clusters, a close stand-in for object medians) |
| 4 | The GSV trigger "beats FROZEN by more than 2 crosswalks" is unreachable in St. Louis (3 splits, 1 lost) | Carbon | **Confirmed** |
| 5 | The fresh-city bars pass FROZEN on Richmond today (0.901, 6.1%), omit no clean group, have no FROZEN comparison, and "dense" is undefined | both | **Confirmed** |
| 6 | Rio Linda is not ready and may not qualify: CurbRamp-only run, one rig (Labpano Pilot One, the RampNet#309 FP rig), density like Richmond not Petersburg (share of 20 m cells with >= 4 panos 0.49 vs 0.43 / 0.67) | Fable | **Confirmed** (manifest `label_types: ["CurbRamp"]`) |
| 7 | B2's 16 m is circular (read off Petersburg's 11 splits), the cap acts on along-edge extent not crosswalk length, and in Petersburg cap 16 = uncapped. Cap 12/14 skipped | both | **Confirmed** |
| 8 | "Split crosswalks are long (median 12 m Richmond)": every Richmond unit is a synthetic 12.0 m bar | both | **Confirmed** (std 0). Withdrawn |
| 9 | Near/far arm dropped on pooled evidence. On same-edge splits alone: Richmond 22/35 differ by range >= 1.5x or side >= 0.5, Petersburg 1/1. Far detections sit 2.4-2.9 m short at 16-20 m in three cities (*probe*), more than FROZEN's 2 m gap | both | **Confirmed.** The drop is withdrawn |
| 10 | B3 is under-specified (are thinned-out detections dropped or attached?), 15 of its 33 newly lost Richmond crosswalks have no surviving detection (recall given up, not grouping) | both | **Confirmed.** B3 dropped (below) |
| 11 | No arm is separable from FROZEN in either city (paired bootstrap, *probe*); no margin or tie rule | Fable | **Confirmed** as a design gap; the bootstrap treats crosswalks as independent, so true intervals are wider still |
| 12 | The Richmond cards have no decision attached to their outcome | both | **Confirmed** |
| 13 | The GSV guard has no unit for pair share; +2 lost allows 3/36 = 8.3% in St. Louis | both | **Confirmed** |
| 14 | Petersburg's position check (PLAN_v3 part A item 4) was not run | both | **Confirmed.** A part A gap |
| 15 | Part B on Petersburg should use the PS-like network: E1 tested form only under FROZEN; with a raised cap, an unsplit OSM way lets an object run straight through an intersection, which a PS network cannot | Carbon | **Partly valid.** E1 settles FROZEN, not B2. Score Petersburg on both networks, gate on the PS-like one |
| 16 | `thin()` thins over every pano, including ones with no detection, so detecting panos lose to newer empty ones | Carbon | **Rejected as a defect.** That is what production does: `thin_panos` runs before detection. Tie-break by dict order is a real (minor) nondeterminism |
| 17 | A2 arm 2 matched city-wide pano counts, not local ones; at matched local medians arm 1 leads by +0.038 / +0.037, not +0.067 | both | **Confirmed**; the A2 reading (spacing beyond count not supported) stands |
| 18 | A3 omits Petersburg no clean group 3 → 7 uncapped, and St. Louis object merges 0 → 2 at gap 3/4 | both | **Confirmed** |
| 19 | A4's "no split is one object" checks only the two largest clusters (14 units have >= 3 pieces) | Carbon | **Confirmed**; re-check over all clusters |
| 20 | A combination B1+B2 targets two orthogonal causes and is missing | Carbon | **Partly valid.** Allowed only as a pre-named arm (below), not assembled after seeing results (Fable S1) |

Where they disagree: Carbon would widen B1 to 7-8 m with a geometry guard; Fable would drop B1 or re-specify it at 6 m
after the Richmond cards. Fable's probe shows why distance alone is risky: in Richmond, cross-edge object pairs at
4-6 m are 29 same-crosswalk / 44 different, but in the three cities with real crossing geometry no pair within 6 m
belongs to two crosswalks, and Richmond's "different" rests on synthetic bars of inferred orientation. So the safe
distance depends on the Richmond cards, and I take Fable's version with Carbon's guard added.

## 2. The revised design

### 2.1 Order

1. Finish part A: Petersburg position check from the OSM file on disk; A4 one-object check over all clusters;
   corrections to the part A text (findings 8, 17, 18).
2. **Jon rates the 20 Richmond cards** (street-view count page, `build_count_page_sv.py`, exact dot counts from
   the start). 10 seeded from crosswalks that are lost or have no clean group, 10 from the rest. The rules
   in 2.3 that turn the rating into numbers are fixed now, before the rating.
3. Run the arms on the development cities, apply 2.4.
4. Fresh-city test (2.6) with FROZEN beside the chosen config.

### 2.2 The cost, per city, at 6/4

```
N      = crosswalks today's full-density detections match (fixed per city, same for every arm)
frag   = (1/N) * sum over found crosswalks of (1 - pair_share_u)   ; a crosswalk with 1 matched label adds 0
hide   = (1/N) * ( |lost| + v * |no clean group and not lost| )
cost   = frag + hide
```

- "No clean group" is evaluated against the full-density detections for every arm, so an arm cannot lower it
  by dropping detections. Crosswalks left with no group of two detections are reported as their own class.
- `v` is the weight of a crosswalk that is still labelled within 4 m but has no clean group, relative to a lost
  one. It is the value judgment that decides FROZEN against a raised cap (*probe*: cap 16 beats FROZEN only for
  v below about 0.7-0.8). It is set by the cards (2.3), default 1.
- Both terms are in crosswalk-equivalents per seen crosswalk, so w = 1 is Decision 8 of PLAN_v3 ("one duplicated
  crosswalk = one missing crosswalk").
- Reported per city as k/n for every term beside the cost; never pooled across cities.

### 2.3 Rules the Richmond cards set (written before rating)

- **v:** on the 10 seeded cards, if FROZEN's dots cover at least as many real crosswalks as today's clusters on
  6 or more cards, v = 0.5; otherwise v = 1.
- **B1 distance:** among the seeded cards' cross-edge object pairs 4-6 m apart that Richmond's yardstick calls
  "different crosswalks", if Jon sees one real crosswalk in most of them, B1 runs at 6 m; otherwise at 4 m.
- **Yardstick:** if more than half of the 10 seeded units are not real crosswalks at all (bar artefacts),
  Richmond's result is reported but Petersburg alone selects (Richmond only as a no-regression guard, 2.4).

### 2.4 Selection

- An arm replaces FROZEN only if its cost is lower than FROZEN's in **both** Mapillary cities and lower by at
  least **0.02 in one** of them. Otherwise FROZEN stays. Ties stay FROZEN.
- Petersburg is scored on its PS-like network (`pslike_petersburg()`) and gates on it; its own OSM network is
  reported beside.
- At most one arm wins. The single pre-named combination, B1 + B2-winner, is run only if B1 and a B2 cap both
  pass this rule on their own; it then must pass the same rule against the better of the two.
- GSV guard, per city (Teaneck, St. Louis), in counts against FROZEN: split up by at most 2, lost up by at most
  1, no clean group up by at most 1.
- **GSV trigger (reachable):** if the winner lowers split by 2 or more summed over Teaneck and St. Louis with no
  rise in lost or no clean group, GSV sends wait for a fresh GSV city's count page and paint re-check under the
  winner. Otherwise FROZEN goes forward on GSV (St. Louis), with its arterial across-edge splits recorded as open.

### 2.5 Arms, one change each from FROZEN

1. **B1 cross-edge join, re-specified.** After FROZEN's objects form: medians in the PS frame (the points
   `send_anchored` re-aims at); multi-pano objects only; one-to-one joins (mutual nearest neighbour on different
   street edges, ties broken by object id), no chains; join only if the two objects' detections come within
   3 m of each other (Carbon's guard); the joined object re-aims with `send_anchored` over the pooled
   detections and is not re-capped. Distance 4 or 6 m, set by 2.3 before running.
2. **B2 cap re-pick.** The extent cap from the set {12, 14, 16, none}, the best under 2.2; the 16 m crosswalk-
   length rationale is withdrawn. (*Probe*, written cost: FROZEN's cap 10 is already at or near the minimum,
   so B2 may well leave FROZEN in place.)
3. **B4 near views first** (reinstated, replaces B3). Form objects from detections whose camera is within 12 m of
   the detection; then attach each farther detection to the object whose median is within 3 m along its
   line of sight, else drop it from sending. Values fixed here, before any run on this spec. (*Probe* on one
   reading: Richmond 107/582, lost 34, lost or no clean group 98, the only reading that improved split and lost
   there without raising hiding; mixed elsewhere: Petersburg no clean group 3 → 6.)

**Dropped: B3 thin first.** Its gains come from sending half the labels, and 15 of its 33 newly lost Richmond
crosswalks have no detection left: that is recall traded away, which the cost cannot price fairly.

### 2.6 Fresh-city test

- **Qualify before scoring, on things no config changes:** a Crosswalk detection run and gate exist; share of
  20 m cells with 4 or more panos at least 0.6 (Petersburg 0.67, Richmond 0.43); at least 80 OSM crossing units
  matched by 2 or more raw gated detections from 2 or more panos; OSM crossings counted before paying for the
  GPU run. **Rio Linda fails the density rule (0.49) and has no Crosswalk run**, so it is not the default; picking
  the city is Jon's call (2.7).
- Run FROZEN and the chosen config. Score after the paint re-check (keep rate >= 0.90, <= 3% of objects losing
  every label). 6/4 gates; 10/8 reported.
- Pass = the chosen config meets pair share >= 0.85, lost <= 0.08, lost or no clean group <= 0.15, **and** its
  cost is not above FROZEN's there. If the chosen config is FROZEN, the absolute bars alone apply.
- A 25-intersection count page (<= 0.25 clean extra clusters per crosswalk) before any Mapillary prod send.
- A city that fails becomes a development city; no Mapillary send follows without another fresh city.
- With about 60-80 crosswalks the bars are coarse (lost 4/60 has a Wilson interval of 2.6-15.9%); that is stated
  in the result, not used to soften the bars.

### 2.7 Decisions for Jon

1. Approve 2.2-2.6 as the rules, or amend them, before the cards are rated.
2. The v rule and the B1 distance rule in 2.3 (both are value judgments; the defaults above are mine).
3. Which fresh Mapillary city, given Rio Linda does not qualify. Juneau was PLAN_v3's recommendation; I have not
   checked its density or crossing count.

Written by Claude Opus 5.5 (claude-opus-5-5), from reviews by Fable 5.2 (claude-fable-5-2) and Gemini 4 Carbon
(gemini-4-carbon-high).

## 3. Follow-ups run 2026-12-10 (after v2 was written)

- **Petersburg position check (part A gap, finding 14): passes.** Offline, from `heldout/petersburg/osm_streets.json`
  filtered to `position_check.STREET_HIGHWAY_RE` (793 → 376 ways; provenance in the filtered file's `_query`), on
  a copy of the run in `tracker_osm/partA_poscheck/petersburg/`. 0 of 284 sequences flagged, 1 off in both fields
  (reported, not gated), 171 undecidable; submitted-field cross-track median 1.62 m (p95 4.72 m) over 12,003
  scored panos. So position drift does not explain Petersburg's splits.
- **A4 one-object check over all clusters (finding 19): holds.** `tracker_osm/partA_splits_allclu.py` →
  `partA_splits_allclu.json`: no FROZEN object sends labels to two or more server clusters anywhere, in any
  of the four cities (Richmond 0 of 2,297 objects, Teaneck 0/340, St. Louis 0/92, Petersburg 0/372).
- **Juneau as the fresh city (2.6 qualification), `juneau_qualify/`:**
  - Density: share of 20 m cells with >= 4 panos **0.55** on the Crosswalk run's own records
    (`juneau-archive-2026-11-07/runs/juneau/results.check.jsonl`, sha256 f5d29cc5…, the file the store run was
    built from); **0.50** with the 334-pano expansion. A fresh Mapillary scan today gives the same 4,999 panos
    after thinning and 0.548. Between Richmond (0.43) and Petersburg (0.67); **below the 0.6 bar proposed in 2.6.**
  - Rigs: Trimble MX7 4,845, GoPro Max 488, 41 sequences, captured 2024-2025.
  - A Crosswalk run exists (store-built, 4,999 + 334 panos); its records are on klone (master closed today), and
    its labels went to **juneau-test** on 2026-11-17 (3,525 labels at 0.23), not prod. No `crosswalk_gate.json`
    exists for it yet.
  - OSM crossings (overpass-api.de, 2026-12-10, after earlier 502s and a misleading "banned" reply to curl's default User-Agent):
    156 `footway=crossing` ways and 230 `highway=crossing` nodes in the area bbox; `juneau_qualify/gt_osm.json`.
    The qualification count (OSM units matched by >=2 raw gated detections from >=2 panos, bar 80) still needs
    Juneau's Crosswalk `results.jsonl` from klone.
