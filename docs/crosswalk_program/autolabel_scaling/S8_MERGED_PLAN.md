# crosswalk_s8, merged with the scaling-proposal lessons, with the least rating by Jon (draft 2, 2026-12-11)

Written by Claude Opus 5.5 (claude-opus-5-5) for Jon Froehlich. Builds on the s8 DRAFT pre-registration
(RampNet branch `crosswalk-s8`, `docs/crosswalk_s8.md`, 2026-11-17, not approved) and on
`autolabel_scaling/PROPOSAL.md` drafts 1-3 (Carbon and Neon reviews). This is a plan of changes to that
pre-registration; once Jon approves, they go into `docs/crosswalk_s8.md` before approval of that text.

Jon, 2026-12-11: "I just struggle to find time to do GT rating but happy to do it of course, if absolutely
necessary." So the design target is: **rating only where nothing automatic can stand in, and each minute of it
buys the decision.**

## 1. What s8 already gets right (keep)

- `sparse` supervision; background taught only at points a person verified. s6 (auto positives raise false
  alarms; at matched false alarms s6 finds 18-36 fewer Juneau marks than s4, PROPOSAL section 8) and s7 (whole-frame
  background leaked 12.4% of Jon's missed crosswalks) both say this.
- Juneau positives never outnumber Juneau negatives (s5: positives buy recall, not precision).
- Validator only mines, never labels (it rejects Juneau's red decorative crossings).
- Held-out slice with 60 m buffer, three seeds, recall-matched thresholds, a step control, automatic guards first
  and rating only if they hold.

## 2. Changes

### 2.1 Cut rating before training from 17-29 min to about 0-3 min

- **Drop the 125-card mined-negative page.** Train on Jon's 148 existing Juneau negatives plus automatic rig
  negatives (2.2). The positives <= negatives rule then holds at 148 each (s8's own "0 cards" branch, already
  planned). Cost: up to 125 negatives fewer. The page can be added later if s8 is "promising, not established".
- **Skip the brick page** unless the free mining finds many brick-sidewalk candidates (s8 already allows this);
  35 of Jon's 148 negatives are already brick.
- Claude's drop-only disc review stays; Jon sees only drops (about 10-20 cards, about 2 min, optional: without his
  look, a dropped point simply does not train).

### 2.2 Automatic rig negatives from sequence physics (no rating)

A detection that stays at the same image position (within 0.01 in x and y) on >= 3 panos of one capture sequence
spaced >= 5 m apart is on the capture vehicle or the stitch, not in the world (a real crosswalk moves in the image
as the camera moves). Mine these from s4 seed-1 detections on **Juneau training-area panos and on non-evaluation
Mapillary runs** (candidates: Rio Linda, Evansdale, Vancouver WA where Mapillary; never Laurens, Teaneck, Des Moines
or a count-page city), train them as `negative_points`, capped per sequence (s8's 30) and with the GoPro balance.
Check first, before any training: Claude renders 50 seeded mined points as a contact sheet (no rating by Jon);
if more than 2 sit on a real crosswalk, the rule is tightened (more panos, larger spacing) and re-checked.
This targets the class Laurens/GoPro false alarms and Juneau rear-seam look-alikes come from, without leaking
across the slice (the roof travels with the camera, which s8's roof-free primary part already handles).

### 2.3 Augmentation (no rating)

Random yaw shift of the equirect (circular roll; the 360-degree symmetry RampNet's flip-only training never used),
applied to every training pano. One flag in the trainer; the step control gets it too, so the comparison stays
recipe-for-recipe. If the trainer change is not small, this becomes a separate later arm, not part of s8.

### 2.4 Evaluation on cities nothing trained on, from ratings Jon already made (no new rating)

The count pages hold Jon's crosswalk lines for St. Louis (Mapillary), Richmond and Petersburg (2026-12-11), drawn
from aerial imagery, independent of any model. They score any new model automatically:
- **coverage:** Jon's crosswalks with a sendable gated detection (or FROZEN cluster) within 4 m;
- **false dots:** sendable gated detections > 10 m from every line on a card (Jon counted every crosswalk at each
  card's intersection, so within the card window a detection far from all lines is a false alarm).
Both run s4 vs s8 three-seed means. They are new **guards** (no worse than s4 by more than the s4 seed spread),
not the primary: three cities, several Mapillary rigs, none in training. Des Moines (qualified 2026-12-11: 121 OSM
units with >= 2 gated detections from >= 2 panos) adds an automatic OSM-unit recall check, reported only. This
answers both reviews' "vault needs more cities and rigs" without a new page. Juneau's slice stays the primary.

### 2.5 Cut the primary page from about 300 cards to about 80-120 (12-15 min)

Claude pre-rates every card blind. Measured on earlier pages: Claude's "crosswalk" calls missed 0 of 50, while its
"not a crosswalk" calls were right only 23% of the time. So Jon rates **only the cards Claude does not call
"crosswalk"** (the look-alike candidates, which is what the primary counts), plus a seeded 10% audit of Claude's
"crosswalk" calls (about 20 cards, confirm-only). If the audit finds any look-alike among Claude's "crosswalk"
calls, Jon rates the rest of them too (fallback = s8's original page). Expected: about 80-120 cards, 12-15 min.
**Pre-registered now, before any card exists:** the audit size, its seed, and the fallback rule.

### 2.6 Leakage fixes from the reviews

- Rig/uploader split is impossible inside Juneau (22 of 41 sequences cross the slice, s8 1); s8's roof-free part
  is the answer there. The count-page cities (2.4) are the rig-disjoint check.
- s4 already trains on 96 Laurens negative panos, so guard 5 (Laurens car-top) is partly in-sample, for s4 and s8
  alike. Kept as a guard, labelled in-sample; 2.4 is the out-of-sample one.

### 2.7 Storage risk (do first, no rating)

s8 section 8 dated the 21-day purge of the Juneau natives (13 GB, `juneau_store_xwalk`) to about 2026-12-07 and of
the validator crops to about 2026-12-08. On 2026-12-11 both are still on klone scrubbed. Tar both to
`/gscratch/makelab` today (checking its headroom first) so s8 does not need a Duo re-copy.

## 3. Jon's rating, before and after

| | s8 as drafted | merged |
|---|---|---|
| Before training | 17-29 min (mined page 15, drops 2, brick 0-12) | 0-2 min (drops only, optional) |
| After training, only if every automatic guard holds | 28-33 min (about 300 cards) | about 12-15 min (about 80-120 cards) |
| Seattle look-alike page, only on trigger | 6-10 min | 6-10 min |
| **Total** | **45-62 min (+6-10)** | **about 12-17 min (+6-10)** |

Plus the one confirmation s8 still needs: that vote account `29vs30oz1c7daxjc` is Jon (one yes/no).

## 4. Order

1. Tar the Juneau natives and validator crops (2.7).
2. Calibration (s8 5, unchanged) + s4 three seeds on the count-page cities (2.4).
3. Mine sequence-physics rig negatives; Claude's 50-point check (2.2).
4. Build `root_v8` (Jon's 148 negatives + rig negatives + positives capped at negatives); smoke; three seeds + step
   control on klone `ckpt-all` (about 30 GPU-hours, free).
5. Automatic guards (s8 1-5, S, and 2.4). Any failure: s4 stays, nothing is rated.
6. Primary page (2.5), only if 5 passes.

## 5. Decisions for Jon

1. Is `29vs30oz1c7daxjc` you?
2. Approve dropping the mined-negative page (2.1) in favour of automatic rig negatives (2.2)?
3. Approve the reduced primary page with the audit and fallback rule (2.5)?
4. Include yaw-shift augmentation in s8 (2.3), or keep s8 to data changes only and test it separately?

## 6. Draft 2, after Neon's review (neon_s8/TRIAGE.md; all 6 findings accepted). Overrides sections 2-5.

**Withdrawn:** 2.5's AI-filtered primary page (it would hide s8's look-alikes that Claude calls "crosswalk" and
bias the result toward s8); 2.1's trade of the mined page for rig negatives (121 of its 125 cards are street
look-alikes, not rig); 2.2 and 2.3 inside s8 (they become separate arms); 2.4 as guards.

**s8 itself stays as pre-registered, with these time savings that involve no AI judgment:**
1. **Mined-negative page, fast format:** a contact grid of 12-16 crops with the disc drawn, each defaulting to
   "no crosswalk in the disc"; Jon clicks only the exceptions (crosswalk under the cross / in the disc / unsure);
   10-15 seeded known crosswalks mixed in as catch trials (if he misses more than one, the page is redone in the
   one-card format). No class tags. Estimate 4-6 min instead of 15 (untimed).
2. **Primary page:** equal-count cards are dropped up front (they change neither the primary nor guard 6; s8 6
   already lets them be skipped). The remaining cards are rated in **two pre-registered stages**: stage 1 = the cards
   on a seeded half of the 200 panos; stop for success if the stage-1 interval's upper end is below 0 at a stricter
   level (99%) and parts 2-3 hold, stop for futility if the stage-1 point estimate is >= 0; otherwise rate stage 2
   and decide on all 200 at 95% as drafted. Estimate 12-15 min if stage 1 settles it, 25-30 min if not.
3. Brick page as drafted (mine first; skipped if under about 30 candidates); 0-12 min. Claude's drop-only disc
   review as drafted; Jon's look at drops is optional.
4. Correction: 35 of Jon's **106** planned negatives (not 148) mention brick; the other 42 of the 148 are root_v5's.

**Jon's time for s8:** before training 4-6 min (+0-12 brick); after, only if all automatic guards hold, 12-30 min;
+6-10 if the Seattle trigger fires. **Total about 16-36 min** (was 45-62).

**Separate arms, no rating at all, to run on klone while s8 waits for Jon:**
- **A. root_v4 + yaw shift** (one trainer flag; circular wrap of heatmaps, ignore points and negative discs across
  x = 0/1, pinned by a unit test first). Three seeds + the existing s4 seeds as control. root_v4 never saw Juneau,
  so every Juneau check (110 marks, 27 empty panos, confirmation and fresh-eval draws), Seattle, Columbia, Laurens
  and the count-page cities score it automatically.
- **B. Sequence-physics rig negatives, tightened:** fixed image position (0.005) on >= 8 panos spanning >= 100 m and
  >= 30 degrees of heading change, inside the send-time vertical band, no Vistas crosswalk paint in the disc; only
  non-evaluation, non-Juneau-slice sequences (no Vancouver, Laurens, Teaneck, Des Moines, count-page cities). Jon
  checks unique (sequence, x, y) templates on one sheet, about 1 min. Then an arm root_v4 + these negatives.
- Count-page cities as **report-only diagnostics** for every arm: one frozen unit (sendable detections, scored both
  ungated and paint-gated), coverage within 4 m and excess detections per card by distance band, an inner margin
  away from card edges. First audit root_v4 for any pano from St. Louis, Richmond, Petersburg or Des Moines.
  Des Moines' qualification is an s4-retention check, reported as such.

**Storage (2.7) corrected:** verify file counts (5,333 Juneau natives? 3,579 validator crops) and hashes before
tarring; validator crops first (0.2 GB); check /gscratch/makelab headroom, and tar only the panos s8 needs if full.

**Decisions for Jon:** (1) is `29vs30oz1c7daxjc` you; (2) the fast grid for the mined page; (3) the two-stage
primary; (4) run arms A and B now (no rating except B's one-minute sheet); (5) tar the Juneau data now.

**2026-12-11, Jon:** vote account `29vs30oz1c7daxjc` (`4ff63c52-88d6-40bb-ad08-ceff4e14f8bc`) is Jon validating on
juneau-test while logged out. s8 decision 1 is settled: both accounts count as Jon's votes, as s8_prep already assumes.
Jon also agreed to every other item of draft 2 (fast grid, two-stage primary, arms A and B, storage).
