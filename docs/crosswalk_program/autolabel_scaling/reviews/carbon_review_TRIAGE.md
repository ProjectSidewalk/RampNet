# Triage of Carbon's review of PROPOSAL.md (2026-12-11)

Findings by **Gemini 4 Carbon** (`gemini-4-carbon-high`) via Google Antigravity CLI (marker verified, 9 findings).
Triage and verdicts by **Opus 5.5** (`claude-opus-5-5`). Raw: carbon_review.json.

| # | Sev | Finding | Verdict | Reason |
|---|---|---|---|---|
| 1 | blocking | Eval-set leakage: Seattle default pilot vs Seattle test split; Richmond used to pick OSM; St. Louis inside the 93 ratings used to trust the paint check | **Confirmed** | All three quotes are in the draft. Ban every eval city (boundary + buffer) from training and cleaner calibration; pilot city must be a non-eval city. |
| 2 | blocking | Cleaning circular (gate's segmenter + incumbent detector clean the training data); recency OR-clause is dead; "no FPs in 93" was for gated detections, not raw segmenter hits | **Confirmed** | Check 3 as written reduces to 1 AND 2. Use install date where present; drop the detector from multi-view checks; prefer an independent teacher. |
| 3 | blocking | s6 fix can backfire: full-pano loss turns every filtered-out real crosswalk into a false negative; "no segmenter paint" negatives never include painted confusers or steep-dip rig/seam areas; "or is excluded" games the guard | **Confirmed** (diagnosis part is partly valid) | Ignore masks around rejected candidates and >35 m, full background loss only in verified-complete inventories; sample painted non-crosswalk markings and rig areas; remove "or excluded". Its alternative s6 diagnosis (dip<=40 / >100 px blobs diluting hard negatives) is also a hypothesis, not shown. |
| 4 | blocking | "No human drawing anything" is wrong (RampNet's crop model used 20,698 PS panos + 312 hand-labelled); localiser vs snap contradiction; "mostly placement" over-reads the dots; aerial scope beyond what Jon approved | **Confirmed** (projection/rig sub-point partly) | Paper section 3.2 confirms the hand labels. Richmond: 71-57=14 uncovered, so at least 29 of the 43 4-10 m dots are duplicates/split clusters/adjacent-leg FPs, not displaced detections of missed crosswalks. Aerial: Jon approved only the post-waterfall placement test. |
| 5 | blocking | Unattended loop: no dev/vault split, per-change metric choice, no intersection-level FP guard, compute | **Confirmed** | Adopt dev scoreboard + blind vault, one fixed accept rule written by Jon, intersection false-cluster guard on dev count pages, cheap screening runs before full seeds. |
| 6 | blocking | NoSidewalk pilot has no held-out GT, no label geometry, GIS omission != absence | **Confirmed** | NoSidewalk stays a later item gated on its own GT. |
| 7 | should-fix | Order bypasses the approved waterfall gate; skip-free s6b ablation on existing data; verify pano discovery for dated matching | **Confirmed** | s6b (same 1,705 auto panos, change only the loss/negatives/ignore recipe) is the cheapest test of the hypothesis and needs no new labels. |
| 8 | should-fix | Missing: PS validations of AI labels as negatives/positives; GSV->Mapillary transfer incl. the paint gate; noisy-pretrain -> clean fine-tune; open-vocab grounding teacher; confident-learning audit | **Partly valid** | First three are already in PROPOSAL_v2 (synthetic_sim) step 3 and belong here; grounding teacher is a reasonable candidate for the independent localiser; confidence levels are Carbon's, unmeasured. |
| 9 | minor | 50x divides by s4's 4,300 panos, not s6's 1,705 auto panos; 4.96/pano excludes null panos | **Confirmed** | 150,063 / 1,705 = 88x in train panos; 3.96 labels/pano over all panos. |

Nothing rejected.
