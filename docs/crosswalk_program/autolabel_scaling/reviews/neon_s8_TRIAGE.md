# Triage of Neon's review of S8_MERGED_PLAN.md draft 1 (2026-12-11)

Findings by **Gemini 4 Neon** (`gemini-4-neon-xhigh`) via Google Antigravity CLI (marker verified, 6 findings).
Triage by **Opus 5.5** (`claude-opus-5-5`). Raw: carbon_review.json.

| # | Finding | Verdict | Reason |
|---|---|---|---|
| 1 | AI-filtered primary page biases the primary and guard 6 in s8's favour (every look-alike Claude calls "crosswalk" is invisible); 20-card audit misses hidden look-alikes often; "0 of 50"/"23%" not in the files | **Confirmed** | The two numbers come from the 2026-11-06 hard-negative confirm page (session memory), a different population (s1 detections on train panos), so they don't transfer. Replace with AI-free savings: skip equal-count cards, two-stage sequential rating with pre-registered stop rules. |
| 2 | Sequence-physics rule too loose (0.01 = 3.6 deg yaw / 1.8 deg pitch; a far straight-ahead crosswalk moves < 0.01 over 10 m); stopped car, GPS jitter; Vancouver banned; slice sequences; Claude's check unreliable | **Confirmed** | Move it out of s8 into its own later arm with a tightened rule and Jon's 1-minute template check. |
| 3 | Mined page is 121 of 125 non-rig street look-alikes; rig negatives can't replace them; 2.1 vs section 4 contradiction; adaptive peeking if added later | **Confirmed** | Keep the page; make it fast (contact grid, disc drawn, default "no crosswalk", click exceptions, seeded catch trials). |
| 4 | Count-page guards: paint gate hides regressions; unit undefined; > 10 m misses most bad dots; edges; dev not vault | **Confirmed** | Demote to report-only diagnostics scored on one frozen unit, ungated and gated; audit root_v4 for those cities. |
| 5 | Yaw shift confounds s8 | **Confirmed** | Run root_v4 + yaw shift as its own arm first: no rating needed, every Juneau check is clean for it. |
| 6 | 35 of 106 not 148; brick page budget; Des Moines is an s4-retention check; verify file counts before tarring | **Confirmed** | All four. |

Nothing rejected.
