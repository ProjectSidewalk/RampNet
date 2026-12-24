# Seed 1 DINOv3 against the released RampNet on Rio Linda: result (2026-12-24)

Written by Claude Opus 5.6 (claude-opus-5-6). Plan: `PLAN.md`, frozen at commit `5fe51809` before scoring. Numbers: `result.json`.

**Outcome under the frozen rule: UNDECIDED, both points above 0.** It is the same in all 33 ways of settling the open
verdicts. By the plan, the adoption advice does not change and the three-town test still decides.

Primary set: 120 panoramas. Intervals are 95%, 10,000 resamples of panoramas.

| seed 1 minus released | driveway crossing counts (134 ramps) | does not count (132 ramps) |
|---|---|---|
| F1 at 0.30 (released .678 / .676) | +.042 [-.003, +.086] | +.043 [-.003, +.087] |
| Recall at equal precision (.731 / .735) | +.127 [+.042, +.180] | +.129 [+.043, +.182] |
| Precision at 0.30 (.632 / .626) | -.015 [-.070, +.040] | -.014 [-.068, +.041] |
| Recall at 0.30 | +.134 [+.085, +.184] | +.136 [+.087, +.187] |
| Average precision | +.004 [-.041, +.051] | +.004 [-.042, +.051] |

Secondary, crossing does not count: seed 2 F1 +.065 [+.021, +.109], seed 42 +.011 [-.031, +.050], three-seed mean +.040
[+.001, +.077]. All 125 panoramas as committed (161 ramps): seed 1 F1 +.022 [-.021, +.066].
Descriptive pool of nine open towns, seed 1: F1 +.021 [+.009, +.034], recall at equal precision +.040 [+.014, +.059].

**Not in the plan's reading, but it matters.** The three retrained V2 models, run as the rolled-curb control, gain as much F1
here as DINOv3 (+.047, +.040, +.058). Post hoc (`posthoc.txt`), seed 1 minus their mean is F1 -.005 [-.048, +.038] and recall at
equal precision +.056 [-.025, +.106]. So Rio Linda does not show that the F1 gain comes from DINOv3. On the eight earlier open
towns V2 retrains did not gain.

**Rolled curbs: no resolved difference** (frozen rule). Points fired on at 0.30:

| | released | seed 1 | seed 2 | seed 42 | V2 retrains |
|---|---|---|---|---|---|
| released model's 20 rolled false detections | 20 | 20 | 17 | 20 | 19, 19, 15 |
| 15 rolled corners it had not flagged at 0.55 | 7 | 9 | 8 | 12 | 8, 7, 5 |
| all 35 | 27 | 29 | 25 | 32 | 27, 26, 20 |

Seed 1 minus released +2 [-2, +6]; minus the V2 mean +4.7 [0.0, +9.7]. Seed 1 repeats 20 of 20 rolled false detections, against 63 of
103 ordinary false ones in other towns (+.39 [+.29, +.49]): it does not see through rolled curbs. Secondary: at a threshold (0.61)
where it finds only as many ramps as the released model, it fires on 9 fewer of the 35 [-16, -3].

**Gates passed:** 148 of 148 reviewed detections came back, none extra; `laurens_mapillary` F1 matched the stored value to five
decimals for both models. klone job 44632092, three GPUs, at most 12 minutes each.

**Lyon was not scored.** Jon reviewed all 200 panoramas, but `docs/lyon_review_159.md` says it is not an evaluation split
and holds it for a later in-city read.

Rerun: `python scripts/analysis/dinov3_rio_linda.py --caches <dir> --stored <dir>`; the scores are in `caches/`.
