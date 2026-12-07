# #276 on Gemini 4 Neon: does the r1 rewrite carry over?

Issue: [#276](https://github.com/ProjectSidewalk/RampNet/issues/276). Follows #288 (merged),
which found Argon's whole-prompt rewrite `r1` ahead of the as-run prompt on the open pool in
all three runs (+0.046, +0.017, +0.019 macro F1), but by no more than re-running the same
prompt moves the score (floor 0.028). This study asks the same question of `gemini-4-neon`.
The plan, its review and what the review changed are in the issue comment of 2026-12-06.

Status: **pre-registered; no scored call yet.** Results are added below the
pre-registration, which is not edited after the first scored call.

## Pre-registration (committed and pushed before the first scored call)

### Arms

Both arms send #288's prompts to Neon unchanged, with `--gemini-confidence`, temperature 0.0
and the six-view tiling:

| Arm | Prompt | Signature sha256 (`tests/test_neon_276.py`) |
|---|---|---|
| `zs` | the as-run prompt | `a52d51eb57c995648de4688989241356037d78a5e3a5ba13dc9492e26b83f2b1` |
| `r1` | `benchmark/prompt_opt_276/prompts/prompt276-argon-r1.txt` (sha256 `14ce446b…085ec9`) | `20b8a3dd6406902b97b3aa4fb559cb3279dfd87a990ecd8dad94f13cefda657b` |

`r1` was written from Argon's errors, so on Neon it is a transfer test. No Argon call is
made: Argon's numbers come from #288's three runs.

### Pano sets and order

`benchmark/prompt_opt_276/neon_sets.json` (`scripts/analysis/prompt_opt_276_splits.py
--check`): the pilot is the first 10 panos of sao_paulo `dev_select`; laurens_mapillary (94)
and bayonne (125) are each shuffled with seed 276 and cut into 20-pano chunks. The two arms
run each chunk at the same time (`scripts/model_comparison/run_neon_276.py`), so a cut
leaves paired panos. Each run uses its own cache directory.

Order: pilot, then L1, L2 (laurens_mapillary runs 1 and 2), B1, B2 (bayonne), L3, B3.

### Guards

- **Pilot gate.** No malformed or unparsed answers, no failed panos, at most 1% of calls
  MAX_TOKENS, at most 1% of calls answered 429, no 403, and at most $0.15 an arm-pano. At
  $0.10 or less the whole order runs; from $0.10 to $0.15, laurens_mapillary only (L1, L2,
  L3); otherwise stop.
- **Cost.** A chunk pair starts only if this study's logged spend (ledger rows labelled
  `experiment=prompt276-neon`) plus 2 arms x 20 panos x the measured cost an arm-pano x
  1.25 stays at or under $95.
- **Quota.** #308's crosswalk leg N1 has priority. While its runner is alive, each arm runs
  3 views in flight; once it has exited, 6. If our last chunk pair, or an N1 chunk that
  started after our pilot, saw more than 2% 429s, the run sleeps 20 minutes; a third sleep
  in a row stops it.
- **Clock.** No chunk pair starts after 03:00 PST on 2026-12-07; each process gets
  `--stop-at 03:30` and is killed at 04:00.

### Reading

- **Primary:** the open pool, raw output (every detection, no threshold), macro F1 over
  the splits with at least two complete paired runs. Raw, because there is no Neon
  dev_select run to choose a threshold from, and because Argon's raw and thresholded
  differences differ by about 0.01, the size at issue.
- Per run, the difference r1 minus zs, with a paired pano bootstrap (2,000 draws, seed
  276). The floor is the larger same-arm range of macro F1 across those runs.
- **r1 helps Neon** only if the difference is above 0 in every run, every 95% interval
  excludes 0, and the smallest difference exceeds the floor. The mirror for harm.
  Otherwise "not confirmed", with the range and the floor. With fewer than two complete
  runs: no claim.
- A run cut by the clock or the cost cap is reported on its paired panos, descriptively,
  and never enters the primary.
- Descriptive only: Neon against Argon on the same panos, raw, Argon from #288's three runs.

`read_runs` in `scripts/analysis/prompt_276_neon.py` is this rule; its tests read #288's
three Argon runs as "not confirmed".

### Out of scope

The para3, expert, alt and exemplar arms; thinking levels; threshold selection; a Neon
rewrite loop; the reference pool; other splits and manual_gold; roster or scoreboard
registration; new Argon, Flash or Qwen calls.
