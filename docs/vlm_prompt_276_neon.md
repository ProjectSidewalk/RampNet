# #276 on Gemini 4 Neon: does the r1 rewrite carry over?

Issue: [#276](https://github.com/ProjectSidewalk/RampNet/issues/276). Follows #288 (merged),
which found Argon's whole-prompt rewrite `r1` ahead of the as-run prompt on the open pool in
all three runs (+0.046, +0.017, +0.019 macro F1), but by no more than re-running the same
prompt moves the score (floor 0.028). This study asks the same question of `gemini-4-neon`.
The plan, its review and what the review changed are in the issue comment of 2026-12-06.

Status: **done, 2026-12-07.** Pre-registered at b439225f before the first scored call; the
pre-registration below is unchanged. Results follow it.

**Answer.** Neon's as-run prompt is well ahead of Argon's on the same 94 laurens_mapillary
panos (raw F1 0.830 to 0.837 against 0.714 to 0.786). The r1 rewrite was ahead on Neon in all
three runs (+0.015, +0.012, +0.006), but no 95% interval excludes 0 and the smallest
difference is below the floor of 0.009, so the pre-registered reading is **not confirmed**,
the same reading #288 gave for Argon. Only laurens_mapillary was run (the pilot cost put the
study in the laurens-only band), so this says nothing about bayonne.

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

## Results

### What ran

| Unit | Panos an arm | Cost (both arms) | Wall clock (PST) | 429s / calls |
|---|---|---|---|---|
| Pilot (sao_paulo dev_select, first 10) | 10 | $2.87 | 21:28 to 21:38 | 0 / 120 |
| L1 (laurens_mapillary, run 1) | 94 | $29.79 | 21:38 to 23:19 | 3 / 1,128 |
| L2 (run 2) | 94 | $30.37 | 23:19 to 00:42 | 0 / 1,128 |
| L3 (run 3) | 94 | $31.31 | 00:42 to 02:15 | 0 / 1,128 |
| **Total** | | **$94.34** | | **3 / 3,504** |

- **Pilot gate:** $0.1436 an arm-pano, every call STOP, no MAX_TOKENS, no malformed or
  unparsed answers, no failed panos, no 429. That is the $0.10 to $0.15 band, so the order
  was L1, L2, L3 and bayonne was not run (`neon_runs/pilot_gate.json`).
- Over the three runs Neon cost $0.155 to $0.176 an arm-pano and took 32 to 89 s a pano at
  3 views in flight. Every chunk ran at 3 views in flight per arm; no 429 sleep was triggered,
  and no chunk needed a second attempt.
- Every arm-pano of all three runs completed; no run was cut by the clock or the cost guard.
  The logged total ($94.34) is under the $95 guard. Before the last chunk pair the guard
  projected $88.03 + 2 x 14 x $0.158 x 1.25 = $93.57; the pair cost $6.31, $0.77 more than
  projected, because r1 spent $0.26 an arm-pano on it.

### Deviations from the pre-registration

Found after the run, in review. None changes the reading.

- **The cost guard projected the chunk's actual size, not 20 panos.** The Guards text above
  says "2 arms x 20 panos"; the launcher committed at b439225f passes the chunk's own length,
  which is 14 for the last chunk of each laurens run (94 = 4 x 20 + 14). Replaying
  `neon_runs/runs.jsonl`, this mattered once: before the last L3 pair, spent $88.0336 at
  $0.1583 an arm-pano, so the projection was $93.575 with 14 panos (the pair started) and
  $95.95 with 20 (over $95: the pair would not have started, and L3 would have stopped at 80
  panos). Earlier 14-pano chunks were well under the cap either way. With L3 cut, the primary
  would have had runs 1 and 2 only (+0.015 and +0.012, both intervals including 0), still
  **not confirmed**.
- **The N1 liveness check was wrong, on the conservative side.** `n1_alive()` searches
  process command lines for `run_crosswalk_gemini_legs.py`, and the PowerShell command doing
  the search contains that string, so it always found itself and reported N1 alive. #308's
  N1 runner stopped at 23:22 PST (its last record in #308's `N1.jsonl`). From then on this
  study could have run 6 views in flight per arm and ran 3. Concurrency is not in the
  signature, so the detections are unaffected; only the wall clock was longer. The search now
  excludes its own process, and on Linux or macOS a missing or failing `pgrep` also reads as
  alive (both fixed after the run, with tests); the run used the b439225f version.
- **The N1 429 rule counted from the launcher's start, not from the end of our pilot.** The
  only N1 chunk after that start had 1 of 300 calls answered 429, under the 2% trigger, so no
  sleep would have differed.

### Primary (pre-registered)

laurens_mapillary is the only split with two or more complete runs, so the primary is its F1.

| Run | zs F1 | r1 F1 | r1 minus zs | 95% interval | p |
|---|---|---|---|---|---|
| 1 | 0.830 | 0.845 | +0.015 | -0.007 to +0.041 | 0.18 |
| 2 | 0.837 | 0.848 | +0.012 | -0.011 to +0.035 | 0.28 |
| 3 | 0.833 | 0.839 | +0.006 | -0.014 to +0.031 | 0.60 |

Floor (the larger same-arm range across the three runs): 0.009. r1 is ahead in every run,
but no interval excludes 0 and +0.006 is below the floor: **not confirmed**.

Precision and recall, raw output:

| Run | zs precision | zs recall | r1 precision | r1 recall |
|---|---|---|---|---|
| 1 | 0.922 | 0.755 | 0.924 | 0.779 |
| 2 | 0.914 | 0.771 | 0.937 | 0.775 |
| 3 | 0.922 | 0.759 | 0.915 | 0.775 |

r1's recall is higher in every run (+0.024, +0.004, +0.016); its precision is mixed (+0.002,
+0.023, -0.007). Run 2's gain is mostly precision (5 fewer false positives); runs 1 and 3 gain
on recall.

### Neon against Argon on the same panos (descriptive)

| Model | zs F1, raw (three runs) | r1 F1, raw (three runs) |
|---|---|---|
| Gemini 4 Argon (#288) | 0.714, 0.745, 0.786 | 0.774, 0.767, 0.775 |
| Gemini 4 Neon (this study) | 0.830, 0.837, 0.833 | 0.845, 0.848, 0.839 |

Neon's runs also vary much less than Argon's zs runs did (a 0.007 range against 0.072).
These Neon numbers are raw output; #288's committed tables are at dev_select thresholds, so
compare these rows with each other and not with those tables.

![Neon F1 by arm and run, and the r1 minus zs difference per run](figures/prompt_276/neon_runs.png)

## Replication

From a clean clone, with no cloud access:

```bash
python scripts/analysis/prompt_opt_276_splits.py --check      # the pano sets
python scripts/analysis/prompt_276_neon.py --check            # every Neon number, both files
python scripts/analysis/prompt_276_neon_figures.py            # the figure
python scripts/analysis/prompt_276_neon.py --spend            # this study's ledger rows
```

Without #288's caches, `--check` takes the committed Argon rows as given and byte-compares
everything else in `neon_results.json` and `neon_results.md`. Re-scoring the Argon rows needs
those caches:
`python scripts/analysis/prompt_276_neon.py --check --argon-cache-dir <.model_cache>
--argon-cache-dir <.model_cache_argon_rep1> --argon-cache-dir <.model_cache_argon_rep2>`.
`scripts/check_all.py` runs all three checks (`prompt_276_neon_argon` with
`--allow local-cache`).

To re-run the calls (Vertex credentials and the open-pool panos needed), the launcher as
committed needs four things, or it starts no call:

- **A separate clone.** The output directory is a constant (`OUT`, which is
  `benchmark/prompt_opt_276/neon_runs/`) and there is no flag for it. In this checkout the
  committed raw output makes every pano read as done, so the launcher prints "complete" for
  L1 to L3 and calls nothing, and the committed `pilot_gate.json` makes it skip the pilot. In
  a throwaway clone, move that clone's `neon_runs/` aside (for example to
  `neon_runs.committed/`) before running, and never commit from it. Never delete or rewrite
  `pilot_gate.json` in a checkout you commit from: a launcher that stops before the pilot
  finishes writes a new gate with `"decision": "stop"` over the committed record.
- **Clock flags moved forward.** `--stop-new-after`, `--stop-at` and `--kill-at` default to
  03:00, 03:30 and 04:00 PST on 2026-12-07, the night of the run. Left as they are, the
  launcher stops before the first pair.
- **Its own ledger.** The cost guard counts every ledger row labelled
  `experiment=prompt276-neon`, and the committed ledger already holds $94.34 of them, so the
  first pair is refused under the $95 cap. Pass `--usage-log <new file>`.
- The bundle root: `--bundle-root <dir with <split>/panos>`.

```bash
python scripts/model_comparison/run_neon_276.py --bundle-root <dir with <split>/panos> \
    --usage-log <new ledger file> --stop-new-after <ISO time> --stop-at <ISO time> \
    --kill-at <ISO time>
```

Follow-up, not done here: an output-directory flag would remove the need for a separate clone.

## Where each number lives

| Number | File |
|---|---|
| Per-run F1, precision, recall, differences, intervals, floor, reading | `analysis_out/prompt_opt_276/neon_results.json` (and `.md`) |
| Argon rows on the same panos | the same JSON, `argon_same_panos` |
| Pilot gate measurements and decision | `benchmark/prompt_opt_276/neon_runs/pilot_gate.json` |
| Per-chunk cost, time, calls, HTTP statuses | `benchmark/prompt_opt_276/neon_runs/runs.jsonl` |
| Tokens and cost per leg | `analysis_out/usage_log.jsonl`, rows labelled `experiment=prompt276-neon` (32 rows) |
| Detections | `benchmark/prompt_opt_276/neon_runs/cache/<run>/` |
| Every call's answer text, finish reason and tokens | `benchmark/prompt_opt_276/neon_runs/raw/<run>/<arm>/<split>.jsonl` |
| Pano sets and chunk order | `benchmark/prompt_opt_276/neon_sets.json`, `neon_runs/chunks/` |

The committed records are kept exactly as the run wrote them. The ledger rows' `raw_out` and
the logs carry absolute paths from the machine that ran them, and the logs mix that
console's code page with UTF-8; neither is read by any check.
