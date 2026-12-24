# FROZEN PLAN: does the CurbRamp validator separate Rio Linda's rolled-curb false positives? (#258)

Frozen 2026-12-13 by claude-fable-5-2 after adversarial reviews by claude-opus-5-5 and gemini-4-neon-xhigh. It
replaces PLAN.md. Dropped from that plan: E1 (the fused rule against RampNet@0.30), the 0.05 re-extraction, the
op_cache, parity, arm C. **No validator or fused score had been computed on this split when this was frozen.**
RampNet-only facts below (scores, positions, verdicts) were known. Issue: https://github.com/ProjectSidewalk/RampNet/issues/258.

## 1. Question, and what is already expected
Among the 148 reviewed RampNet detections (all >= 0.55) of the Rio Linda bundle, does the production CurbRamp
validator tell the rolled-corner false positives from the true ramps **beyond what RampNet's own score already does**,
and does its shipped cut beat simply raising RampNet's threshold?
- RampNet's own score already separates them: AUC 0.767, TRUE vs ROLLED. So a raw validator AUC proves nothing.
- The frozen #258 fusion (weights -0.0309 / 1.1829 / 0.2004, cut 0.27) is **not** a fix for this city's hold. At
  RampNet >= 0.55 it dropped 8 of 147 FPs and 4 of 2,340 TPs on the 13 committed verdict splits, so about 1 of the 20
  rolled FPs is expected to go. An expectation, not a certainty. Its effect on the 148 is printed as one descriptive line.

## 2. Inputs (git blobs, not a working tree)
Read with `git show 4faa1065268c9981c260993dcc4cf47072ec78e1:benchmark/rio_linda/<file>` (RampNet PR 309 head), sha256 of blob bytes:
- `verdicts.json` `5ceb1b009654bee0bfa2fde3857f502d1eb8ccc557cf89d39ccc6b83364fdd75`
- `records.jsonl` `02b51dfbe304ad6bb542dd29f7408ea33b81c4260172d72effff48d68114797f`
- `imagery_manifest.json` `03bf7a53c77b4c30110fed7d3683b94afc43ca93b63858184c8bdb92a448f002` (digest `b1aaa9c488521a84`; the 100
  panos that carry detections are verified against it before scoring).
From these, one committed table, `analysis_out/verifier_258_rio_linda/detections.json` (148 rows, candidate-file
layout: pano, index, x, y, score, verdict, class, group, flags, plus the commit and three hashes). Every read, test and
`--check` uses only this table, so a clean clone and CI need neither the bundle nor PR 309. `--verify-source` re-reads
the blobs and compares; it skips with a message when the commit is absent. `.gitattributes`: `analysis_out/verifier_258_rio_linda/** text eol=lf`.

## 3. Classes (fixed; 109 + 20 + 15 + 4 = 148)
- **ROLLED (20):** detections >= 0.55 that the reviewer first marked unsure and that were then set false under the
  rolled-curb ruling, as listed in `verdicts.json` `review_notes`: 1190433036505365[0], 1267826795267022[0],
  1408697707119700[1], [3], [4], 1415823772753965[0], 1564215844816362[0], 1638061204212604[0], 1642861157068441[0], [1],
  1836839383637782[0], 1958637982203885[0], 2143733846456038[1], 2323458221484641[0], 2666951553680335[0],
  2793813900952922[0], 3384112168407664[0], 715517981498684[0], 740930258875176[0], 923686263500023[0].
  It means "rolled corners that RampNet called at >= 0.55 and that puzzled the rater", one rater, medium confidence.
  It does not mean rolled curbs in general. Results apply to this set only.
- **TRUE (109):** verdict true. **OTHER_FALSE (15):** 14 false not in ROLLED, 1 duplicate. **UNSURE (4):** in no class.

## 4. Endpoint and reads
Bootstrap for every interval: panos resampled within review `group`, B = 2000, seed 258, 95% percentile. No Wilson intervals.

**Primary, S: RampNet-score-stratified AUC of the validator's P(correct), TRUE vs ROLLED.** Strata fixed now:
[0.55, 0.65), [0.65, 0.80), [0.80, 1] (TRUE 24 / 29 / 56, ROLLED 11 / 7 / 2). Within-stratum AUCs (ties 0.5) are
averaged with weights = that stratum's ROLLED count in the draw; a stratum with no TRUE or no ROLLED in a draw is
dropped from that draw. Reason for this endpoint: RampNet's score is the confounder (0.767), and stratifying on it is
the cheapest control at n = 20; range and image height do not separate the classes, so matching on them would spend n.

**Operating read, D (the decision number).** Apply the shipped cut (keep iff `pred == "correct"`) to the 148. Find the
RampNet-only threshold that keeps the nearest number of TRUE (ties to the higher threshold; re-picked in every draw).
D = ROLLED removed by the shipped cut minus ROLLED removed by that threshold. **Bar, provisional: D >= 5 with its CI
lower bound > 0.** The maintainer may change the bar, but only before the Rio Linda scores exist.

**Sensitivities, both fixed now.** (i) Drop the 10 TRUE detections on the 9 panos whose note matches `rolled|sloped`.
(ii) Relabel to ROLLED: 777997988695119[0], 925237646713156[0], 932094389159976[0], 1670916487228193[0],
2437175733372908[0] (TRUE) and 1548859339525753[0] (false, note "Rolled curbs here"): 104 TRUE vs 26 ROLLED.

**Descriptive only, no rule reads them:** raw validator AUC, RampNet's raw AUC and the paired difference; TRUE vs all
35 false; `group != "top"`; leaving out pano 1408697707119700; TRUE, ROLLED and other false kept, precision and recall
for the shipped cut and the matched threshold; ROLLED rejected at 5% and 10% TRUE loss (in-sample); the within-pano
contrast on the 9 rolled-note panos; `depth_m` and `crop_half` medians per class; the fused rule's drops per class.

## 5. Outcome sentences (fixed now; exactly one is reported)
| condition | sentence |
|---|---|
| S CI lower > 0.50 and S CI upper >= 0.70 and the D bar is met | "On this split the validator carries information about these rolled-corner false positives beyond RampNet's score, and its shipped cut beats raising the threshold. A validator gate for rolled-curb cities is worth designing, and needs its own test on other data." |
| S CI lower > 0.50 and S CI upper >= 0.70, D bar not met | "The validator carries added information here, but its shipped cut does no better than a higher RampNet threshold. No gate follows from this." |
| S CI upper < 0.70 | "No useful added separation. Drop the validator as a fix for this city's hold; the options are a higher threshold or rolled curbs as hard negatives in training." |
| anything else | "Inconclusive at n = 20." |
| the row changes under sensitivity (i) or (ii) | "Inconclusive: the result depends on how doubtful verdicts are labelled." |
The first row never says "the validator sees rolled curbs": it may be reading tactile panels, streetscape or crop scale.

## 6. Reproduction gate (first GPU action, before any new code is written; failure stops the run)
Local stack (RTX 3070 8 GB, torch 2.6.0, transformers 5.14.1) differs from the one behind the committed scores.
1. Memory first: note free GPU memory; download only `config.json`, `preprocessor_config.json` and `model.safetensors`
   (1.22 GB) at validator revision `969ad5a3…`, never `optimizer.pt` (2.4 GB). Run the **unmodified**
   `validator_score_258.py --splits laurens_mapillary` into a scratch directory and record peak GPU memory. Out of
   memory: stop and report. Do not stop other processes, do not edit the scorer to fit.
2. Compare with the committed laurens_mapillary scores (374 rows, 111 at RampNet >= 0.55): `pred` identical on >= 99%
   of all rows and on >= 110 of the 111; on those 111, median |delta logit(v)| <= 0.05 and 99th percentile <= 0.5 (v
   clipped to [1e-4, 1 - 1e-4]); their TP-vs-FP AUC within 0.01 of the committed 0.815; `crop_half` within 2% on >= 99%
   of rows. Report every maximum. A failure is reported as the result; no looser tolerance, no cluster run tonight.
Unchanged and asserted by the scorer: validator revision, Depth-Anything-V2 repo `a561b849…` and checkpoint sha256 `4dad67a7…`, crop path `745e0c5`.

## 7. Work, in order
1. Gate (§6). 2. Commit `detections.json`, `scripts/analysis/rolled_curb_validator_258.py` (`build`, `read`,
`--check`, `--verify-source`), `--cand-dir` on the scorer (defaults unchanged), and `tests/test_rolled_curb_validator_258.py`:
class counts and the 20 ROLLED ids from the table; stratified AUC on a toy case with a dropped stratum; the matched
threshold's tie rule; byte-exact `--check`. The commit hash goes into the output. 3. Only then score the 148 (100
panos). 4. `read` writes `rolled_curb.json`. 5. One section in `docs/verifier_258.md`: numbers, where each lives, replication.
Branch from main, not stacked on PR 309, no bundle file copied.

## 8. What no outcome may be used for
A new cut, new weights or a gate shipped from this split; lifting or keeping the hold by itself; any claim about
rolled curbs in other cities or about the validator "seeing" curb geometry; the open #258 fusion decision; changing
verdicts or the split's registration; the in-sample tail numbers as operating points. No label sends.
