# Gemini crosswalk legs on Juneau and Bend (#274), cached for later scoring

Part of #274. The plan is the comment on #274 of 2026-12-06 (7460616723). This run asked
Gemini for marked crosswalks on the Juneau panos already on local disk (725) and on the 110
Bend benchmark panos, and keeps everything it answered. The Flash legs covered all 835; the
Neon legs stopped early (650 and 202 Juneau panos, no Bend; Run record). The detections are
kept so they can be scored once crosswalk ground truth exists. **Nothing is scored here.**
The crosswalk benchmark plan
(branch `docs/crosswalk-benchmark-plan`) is context only; nothing here depends on its open
decisions.

Status: **run finished 2026-12-06 23:22 PST; not scored.** Both Flash legs covered all
835 panos. N2 stopped at its 202-pano cap (the panos that carry or will carry ground truth).
N1 covered 650 of the 725 Juneau panos before the cost guard stopped it; neither Neon leg
reached Bend. Every attempted pano has exactly one complete attempt
(`crosswalk_gemini_legs_check.py --check`).

## What ran

Rig unchanged from the curb-ramp legs: 6 yaws, 90° FOV, pitch −30°, 1024 px views,
temperature 0.0, panos downscaled to 4096 px wide before reprojection. Every leg ran
`--unreviewed --gemini-confidence --gemini-concurrency 6 --gemini-target-noun "marked crosswalk"`,
with the SDK retry budget raised to 10 attempts and a 120 s cap per backoff
(`--gemini-retry-attempts 10 --gemini-retry-max-delay 120`), Vertex request labels
`experiment=xwalk-274,leg=<leg>`, and a dedicated cache dir, `.model_cache_xwalk274`.

| Leg | Model | Prompt body |
|---|---|---|
| N1 | `gemini-4-neon` | `crosswalk-v1` |
| F1 | `gemini-3.8-flash` | `crosswalk-v1` |
| N2 | `gemini-4-neon` | `crosswalk-expert` |
| F2 | `gemini-3.8-flash` | `crosswalk-expert` |

The prompt bodies are `benchmark/prompt_opt_276/prompts/crosswalk-v1.txt` and
`crosswalk-expert.txt`:

- `crosswalk-v1` is the seed detection frame with a one-sentence definition of a marked
  crosswalk. The seed's "do not box driveways, stairs, or crosswalk paint" sentence is
  curb-ramp specific and was dropped rather than rewritten, so v1 names no exclusions.
- `crosswalk-expert` asks for one box per marked crossing of one carriageway, lists the
  styles that count (ladder, two-line, solid, decorative, brick or pavers) and the
  markings that do not (stop bars, bike crossings, unmarked crossings, parking stripes,
  turn arrows and other lane markings).

Both texts, and the four leg signatures they produce, were committed before the first
call (`tests/test_crosswalk_gemini_legs_274.py::FROZEN_SIGNATURES`). **I did not review
either prompt before the run.** The confidence sentence names the target through
`--gemini-target-noun`; with the flag unset it is the curb-ramp sentence byte for byte, so
no earlier cache key moved.

## The pano sets (seed 274)

| Bundle | Source | Panos | Strata (a pano can carry more than one) |
|---|---|--:|---|
| `benchmark/crosswalk_juneau_274/` | Mapillary, 8000×4000 (656), 5760×2880 (44), 4096×2048 (25) | 725 | `recall285` 80, `benchmark` 125, `confirm` 120, `s5mine` 300, `s5eval` 120; 20 overlaps |
| `benchmark/crosswalk_bend_274/` | GSV, 16384×8192 (101), 13312×6656 (9) | 110 | `benchmark` 110 |

- Only `recall285` was drawn near crossings (Jon's crosswalk marks from #285). The mined
  strata (`confirm`, `s5mine`, `s5eval`) were selected with the crosswalk_s4 detector, and
  the benchmark splits were sampled around curb-ramp detections, so Bend is mostly a
  negatives and GSV-rig set.
- 102 of the 300 `s5mine` panos are in crosswalk_s5's training data (4 of them among the
  first 202 below); no Juneau pano is in s4's. `pano_set.json` records this per pano
  (`in_crosswalk_model_data`).
- Order in every leg: the 80 `recall285` panos, then the benchmark split, then a seeded
  shuffle of the rest of Juneau, then a seeded shuffle of Bend. The first **202** Juneau
  panos are the ground-truth-bearing ones (80 + 125, with 3 panos in both; the plan said
  205). Only the 80 `recall285` panos carry crosswalk marks today; the 125 `benchmark` ones
  carry curb-ramp verdicts and are the ones a crosswalk benchmark would label next.
- Where the files come from: the `benchmark` panos are the RampNet benchmark panos (on the
  Hub). The `recall285`, `confirm`, `s5mine` and `s5eval` files are in Jon's local crosswalk
  working store, which has no public copy; the sha256 pins say exactly which bytes ran.
- Each pano was copied into `panos/` (git-ignored, never linked) and is pinned by sha256 in
  `pano_set.json`. `records.jsonl` holds only the id, width, height and a provenance
  pointer.

## How it ran

`scripts/model_comparison/run_crosswalk_gemini_legs.py` walks the committed 50-pano chunks
(`analysis_out/crosswalk_gemini_legs_274/chunks/`), one `compare.py` run per chunk. Three
processes: N1, N2 (same chunk order, so a cut leaves paired coverage) and one Flash chain
alternating F1 and F2 chunks. Before every chunk it stops on any of:

- the time: no new chunk starts at or after 04:00 PST on 2026-12-07. A chunk already
  running at 04:00 may keep starting panos until 05:15 (`compare.py --stop-at`), and a
  05:30 timeout on the child is only a backstop. In the event neither time mattered: the
  last chunk started at 22:25 on 2026-12-06 and the run ended at 23:22;
- the money: the summed estimated cost of every ledger row for the two bundles, plus a
  reserve for chunks still running (`--reserve-usd`, 25 in this run; Amendments),
  reaching $225;
- a permission error (403), which stops the chain for a credential check.

A chunk that exits 3 (ten consecutive failures: an outage or a quota) is resumed after 10,
20, then every 40 minutes until the cutoff; a chunk with isolated failures is re-run at once,
up to twice, then once more in a final sweep. Cached panos are never paid twice.

## Run record

Times are PST, 2026-12-06. Wall time is the sum of the chunk runs; the four legs ran side by
side, from 08:35 to 23:22.

| Leg | Juneau done / attempted | Bend done / attempted | Chunk runs | Wall time | s/pano | 429s | Stopped by |
|---|--:|--:|--:|--:|--:|--:|---|
| N1 | 650 / 650 | 0 / 0 | 13 | 14.8 h | 82 | 59 | cost guard, 23:22 ($201.58 + the $25 reserve) |
| N2 | 202 / 202 | 0 / 0 | 5 | 7.0 h | 126 | 2 | its 202-pano cap, 15:38 |
| F1 | 725 / 725 | 110 / 110 | 18 | 2.2 h | 9.6 | 0 | done, 13:49 |
| F2 | 725 / 725 | 110 / 110 | 19 | 3.1 h | 13.2 | 0 | done, 13:53 |

- All 202 ground-truth-bearing Juneau panos are covered by all four legs, so the two prompt
  bodies can be compared on Neon and on Flash over the same panos. N1 also covers 448 of
  the other 523 Juneau panos; the last 75 (chunks 13 and 14) and all of Bend were not run
  on Neon.
- 429s: 54 of N1's 59 came in one chunk (chunk 09, from 18:11); the SDK's retries absorbed
  every one, and no chunk exited 3. There were also six 504s across the Neon legs, retried
  the same way.
- One F2 pano failed once on a local socket error (`WinError 10038`); the launcher re-ran
  the chunk at once and the pano completed. Its failed attempt stays in the raw output,
  marked `pano_ok: false`.
- **One N2 view was cut off.** Pano `484455263940078`, view 5 (yaw 300°), spent the full
  65,536 thinking tokens in 569 s and returned no text (`MAX_TOKENS`). The pano counts as
  done, but that view's empty answer is a truncation, not "no crosswalks". Every other call
  in every leg ended `STOP`.
- Neon N1 averaged 82 s and $0.18 a pano; N2 126 s and $0.30. The `recall285` panos at the
  head of the order were the slowest and most expensive (N1's first chunk: 94 s and $0.29 a
  pano).

## Cost

| Leg | Juneau | Bend | Total |
|---|--:|--:|--:|
| N1 | $117.53 | — | $117.53 |
| N2 | $59.74 | — | $59.74 |
| F1 | $9.15 | $1.45 | $10.60 |
| F2 | $12.04 | $1.68 | $13.72 |
| **All** | | | **$201.58** |

Estimated from the ledger's token counts at the prices in `pricing.py` (Neon $3/$15 per
million input/output tokens, 3.8 Flash as listed there), 57 ledger rows, under the $250 cap
and the $225 guard. Thinking tokens bill as output and dominate the Neon legs: N1 used 6.56
million thinking tokens against 5.80 million input tokens, N2 3.54 million against 1.98
million. The smoke's two ledger rows ($0.45 Neon, $0.03 Flash) are included in N1 and F1:
its two panos are the first two of chunk 00, so they were not paid twice. Not yet
reconciled against the Vertex billing export (see Caveats).

## Smoke (2026-12-06 08:32 PST, 2 panos per model)

Both models answered every call with `STOP`, valid scored-box JSON, and no MAX_TOKENS. The
boxes landed on the crosswalk paint in a contact sheet of the first pano's six views.

| | Neon | 3.8 Flash |
|---|--:|--:|
| calls | 12 | 12 |
| input tokens | 17,832 | 16,236 |
| output tokens (thinking) | 26,223 (25,632) | 4,055 (3,737) |
| largest thinking on one call | 10,198 | 826 |
| s/pano at concurrency 6 | 55.3 | 9.4 |
| est. cost | $0.45 | $0.03 |

Neon thinks far more than the plan assumed: the plan scaled Neon from Argon's measured
tokens and projected about $0.03 a pano, and the smoke billed $0.22. Most of it came from
the crosswalk-rich first pano (24,282 thinking tokens over six views); the empty second pano
used 1,350. No smoke call came near an output ceiling; one later N2 call hit it (Run
record).

## Amendments (dated)

- **2026-12-06, before launch: the cost guard reserves the chunks in flight.** The smoke put
  Neon at about $0.22 a pano, so two Neon legs over all 835 panos project to about $376,
  well past the $225 guard. The plan's guard reads only finished chunks from the ledger, so
  with three chains running it could overshoot by the chunks still in flight (up to about
  $23). The launcher got `--reserve-usd`: stop when ledger cost plus the reserve reaches
  $225. Its default was 0 at the time, and each of the three chains was launched with
  `--reserve-usd 25` (the command lines are from the session's shell history; the launcher
  did not record its own arguments then). What the committed files show: N1's chain output
  (`chains/chain_N1.log`, the launcher's stdout, line endings normalised to LF) ends with
  `[N1] stop: experiment estimated cost $201.58 + reserve $25.00 >= cap $225.00`; and the
  ledger alone bounds the reserve N1 ran under to between $23.42 and $30.88 (chunk 12
  started at a ledger of $194.12, and the guard stopped N1 after it at $201.58). The N2 and
  Flash chains never reached the cost guard, so nothing records their reserve. Since
  2026-12-07 the default is 25 and every run record carries the guard's settings
  (`guard`), but the 2026-12-06 records predate that. Nothing
  else changed: the legs run as declared, in the declared order, and the guard decides
  where the Neon legs stop. Because Bend comes last, the Neon legs may not reach Bend.
  Outcome: by the time N1 stopped (23:22) it was the only chain left, so the reserve held
  back one or two chunks that would have fit: the experiment ended at $201.58, about $23
  under the guard and $48 under the cap. N1's last 75 Juneau panos and Bend for both Neon
  legs are left for Jon to decide on.
- **2026-12-06 08:55 PST: the plan's N2 rule applied.** Neon took 3 to 8 minutes a pano on
  the crosswalk-rich `recall285` panos (by 08:55 single calls had taken up to 494 s, and
  one had used 31,432 thinking tokens in 340 s; the first call over 600 s finished at
  08:58: 651 s, with only 1,361 thinking tokens, so possibly retry time, not verified), so
  both Neon legs could not finish by 04:00. Over the whole run 8 Neon calls took more than
  600 s; the longest took 1,119 s (N1, 50,102 thinking tokens). The plan ties this rule to a
  re-time after the first Juneau chunk; it was applied about 55 minutes before that, on 7
  N1 and 3 N2 finished panos, and the re-time below confirmed it. `control.json` caps N2 at the
  first 202 panos (the ground-truth-bearing ones); N1 runs on. Re-timed after N1's first
  chunk (09:50): 48 panos in 75 minutes, 94 s and $0.29 a pano, no 429s; N2 about 3
  minutes and $0.49 a pano; the Flash legs 9 to 20 s and $0.013 to $0.024 a pano.
- **2026-12-06: the ground-truth-bearing count is 202, not 205.** Three `recall285` panos
  are also in the curb-ramp benchmark split.

## Caveats

- **The cached centre points are not usable for crosswalks.** The detection cache stores
  box centres deduplicated across views at the curb-ramp match radius, which merges or
  splits crosswalks arbitrarily. Score from the raw output, which keeps every box of every
  view with its score.
- The confidence scores are self-reported, not calibrated.
- Prices were read on 2026-12-06 from the Gemini Developer API page (Standard tab); the
  Vertex pricing page did not render a table that day, so the Vertex rate for Neon is
  unverified. Token counts are the durable measurement; dollars are estimates.
- Two other Gemini experiments used the same cloud project the same day, so 429s here are
  shared-quota effects, and `vertex_usage.py --reconcile` residuals have to be attributed
  across three ledgers (this repo's, the validator mirror's and the NoSidewalk one).

## Where each number lives

| Number | File | Made by |
|---|---|---|
| pano sets, strata, training membership, sha256 | `benchmark/crosswalk_{juneau,bend}_274/pano_set.json` | `scripts/analysis/crosswalk_gemini_pano_set.py` |
| leg order, chunks | `analysis_out/crosswalk_gemini_legs_274/pano_order.json`, `chunks/` | same |
| every call (raw text, boxes, tokens, finish reason, pano_ok) | `analysis_out/crosswalk_gemini_legs_274/raw/<leg>/<bundle>.jsonl` | `compare.py --gemini-raw-out` |
| each chunk attempt (exit, wall time, 429s, cost) | `analysis_out/crosswalk_gemini_legs_274/runs/<leg>.jsonl`, `logs/` | `run_crosswalk_gemini_legs.py` |
| each chain's stdout (start banner, stop line) | `analysis_out/crosswalk_gemini_legs_274/chains/` | same |
| run-record figures (wall time, s/pano, stop times) | `runs/<leg>.jsonl`, summed by hand | not regenerated |
| per-leg totals in this doc | `analysis_out/crosswalk_gemini_legs_274/summary.json` | `scripts/analysis/crosswalk_gemini_legs_check.py` |
| cost per run | `analysis_out/usage_log.jsonl` (rows with bundle `crosswalk_*_274`) | `compare.py` |
| prices | `scripts/model_comparison/pricing.py` | read 2026-12-06 |

## Replication

From a clean clone. Steps 0 and 2 need only the committed files. Steps 1 and 3 need the
source panos: the benchmark panos from the Hub and the crosswalk working store, which has
no public copy (the pano sets pin each file by sha256).

```bash
# 0. without the panos: the committed pano sets, records, order and chunks agree
python scripts/analysis/crosswalk_gemini_pano_set.py --check-committed
# 1. rebuild the pano sets from the sources and check them against the committed files
python scripts/analysis/crosswalk_gemini_pano_set.py --check \
    --scratch <crosswalk store> --panos-root <dir holding juneau/panos and bend/panos>
# 2. re-derive the summary and the completeness check from the committed raw output
python scripts/analysis/crosswalk_gemini_legs_check.py --check
# 3. resume the unfinished Neon panos (paid; Vertex credentials in .env). First the write
#    mode of the pano-set script copies the panos into benchmark/crosswalk_*_274/panos/,
#    which compare.py reads; it also rewrites the committed pano sets, records, order and
#    chunk lists, byte-identical when the sources are the same (step 1 shows that).
python scripts/analysis/crosswalk_gemini_pano_set.py \
    --scratch <crosswalk store> --panos-root <dir holding juneau/panos and bend/panos>
python scripts/model_comparison/run_crosswalk_gemini_legs.py --legs N1 --cap-usd <above 226.58> \
    --stop-new-after <ISO time with offset> --stop-at <...> --kill-at <...>
```

Step 3 is a **resume, not a re-run**. On a clone of this branch:

- The cost guard reads the committed ledger. Its 57 rows already sum to $201.58, and
  $201.58 plus the $25 reserve reaches the default $225 `--cap-usd`, so with the defaults
  the launcher stops before the first chunk. It needs a higher `--cap-usd`.
- The launcher skips every pano that already has a successful attempt in the committed
  `raw/` files. So `--legs N1` starts at chunk 13 and fills only N1's last 75 Juneau panos
  (chunks 13 and 14) and then Bend. `--legs F1,F2` has nothing left to run. `--legs N2` stops at
  once, because the committed `control.json` caps N2 at 202 panos; to extend N2, raise or
  remove that cap. N2 then goes on inside chunk 04, where 2 panos are done: the launcher sends
  only the other panos, so none is billed or recorded twice (fixed 2026-12-24; the run itself
  relied on its local cache for this).
- It appends to the committed `raw/`, `runs/`, `logs/` and ledger
  (`analysis_out/usage_log.jsonl`). After that, step 2 reports `summary.json: DIFFERS` until
  `crosswalk_gemini_legs_check.py` is run without `--check` to regenerate it.

A clean re-run from scratch, to see whether Gemini returns the same boxes, is not possible
with this launcher. It would need its own output, cache and ledger paths; that is a
follow-up. Temperature 0.0 is not guaranteed to repeat (Gemini has answered differently on
re-runs before), which is why the raw output is the record.
