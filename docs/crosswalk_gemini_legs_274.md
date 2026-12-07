# Gemini crosswalk legs on Juneau and Bend (#274), cached for later scoring

Part of #274. The plan is the comment on #274 of 2026-12-06 (7460616723). This run asks
Gemini for marked crosswalks on every Juneau pano already on local disk and on the 110 Bend
benchmark panos, and keeps everything it answered, so the detections can be scored later
once crosswalk ground truth exists. **Nothing is scored here.** The crosswalk benchmark plan
(branch `docs/crosswalk-benchmark-plan`) is context only; nothing here depends on its open
decisions.

Status: **done, 2026-12-06 23:22 PST run end.** Both Flash legs covered all 835 panos. N2 stopped at its 202-pano cap (the ground-truth-bearing panos). N1 covered 650 of the 725 Juneau panos before the cost guard stopped it; neither Neon leg reached Bend. Every attempted pano has one complete attempt (`crosswalk_gemini_legs_check.py --check`).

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
| `benchmark/crosswalk_juneau_274/` | Mapillary, 8000×4000 | 725 | `recall285` 80, `benchmark` 125, `confirm` 120, `s5mine` 300, `s5eval` 120; 20 overlaps |
| `benchmark/crosswalk_bend_274/` | GSV, 16384×8192 | 110 | `benchmark` 110 |

- Only `recall285` was drawn near crossings (Jon's crosswalk marks from #285). The mined
  strata (`confirm`, `s5mine`, `s5eval`) were selected with the crosswalk_s4 detector, and
  the benchmark splits were sampled around curb-ramp detections, so Bend is mostly a
  negatives and GSV-rig set.
- 102 of the 300 `s5mine` panos are in crosswalk_s5's training data; no Juneau pano is in
  s4's. `pano_set.json` records this per pano (`in_crosswalk_model_data`).
- Order in every leg: the 80 `recall285` panos, then the benchmark split, then a seeded
  shuffle of the rest of Juneau, then a seeded shuffle of Bend. The first **202** Juneau
  panos carry ground truth (80 + 125, with 3 panos in both; the plan said 205).
- Each pano was copied into `panos/` (git-ignored, never linked) and is pinned by sha256 in
  `pano_set.json`. `records.jsonl` holds only the id, width, height and a provenance
  pointer.

## How it ran

`scripts/model_comparison/run_crosswalk_gemini_legs.py` walks the committed 50-pano chunks
(`analysis_out/crosswalk_gemini_legs_274/chunks/`), one `compare.py` run per chunk. Three
processes: N1, N2 (same chunk order, so a cut leaves paired coverage) and one Flash chain
alternating F1 and F2 chunks. Before every chunk it stops on any of:

- the time: no new chunk at or after 04:00 PST on 2026-12-07; `compare.py --stop-at
  05:15` starts no pano after that, and a 05:30 timeout on the child is only a backstop;
- the money: the summed estimated cost of every ledger row for the two bundles, plus a
  $25 reserve for chunks still running, reaching $225;
- a permission error (403), which stops the chain for a credential check.

A chunk that exits 3 (ten consecutive failures: an outage or a quota) is resumed after 10,
20, then every 40 minutes until the cutoff; a chunk with isolated failures is re-run at once,
then once more in a final sweep. Cached panos are never paid twice.

## Run record

Times are PST, 2026-12-06. Wall time is the sum of the chunk runs; the four legs ran side by
side, from 08:35 to 23:22.

| Leg | Juneau done / attempted | Bend done / attempted | Chunk runs | Wall time | s/pano | 429s | Stopped by |
|---|--:|--:|--:|--:|--:|--:|---|
| N1 | 650 / 650 | 0 / 0 | 13 | 14.8 h | 82 | 59 | cost guard, 23:22 ($201.58 + $25 reserve) |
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
the crosswalk-rich first pano (24,342 thinking tokens over six views); the empty second pano
used 1,350. No smoke call came near an output ceiling; one later N2 call hit it (Run
record).

## Amendments (dated)

- **2026-12-06, before launch: the cost guard reserves the chunks in flight.** The smoke put
  Neon at about $0.22 a pano, so two Neon legs over all 835 panos project to about $376,
  well past the $225 guard. The plan's guard reads only finished chunks from the ledger, so
  with three chains running it could overshoot by the chunks still in flight (up to about
  $23). The launcher now stops when ledger cost plus a $25 reserve reaches $225. Nothing
  else changed: the legs run as declared, in the declared order, and the guard decides
  where the Neon legs stop. Because Bend comes last, the Neon legs may not reach Bend.
  Outcome: by the time N1 stopped (23:22) it was the only chain left, so the reserve held
  back one or two chunks that would have fit: the experiment ended at $201.58, about $23
  under the guard and $48 under the cap. N1's last 75 Juneau panos and Bend for both Neon
  legs are left for Jon to decide on.
- **2026-12-06 08:55 PST: the plan's N2 rule applied.** Neon took 3 to 8 minutes a pano on
  the crosswalk-rich `recall285` panos (single calls up to 650 s and 31,000 thinking
  tokens), so both Neon legs could not finish by 04:00. `control.json` caps N2 at the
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
| per-leg totals in this doc | `analysis_out/crosswalk_gemini_legs_274/summary.json` | `scripts/analysis/crosswalk_gemini_legs_check.py` |
| cost per run | `analysis_out/usage_log.jsonl` (rows with bundle `crosswalk_*_274`) | `compare.py` |
| prices | `scripts/model_comparison/pricing.py` | read 2026-12-06 |

## Replication

From a clean clone, with the Juneau and Bend panos in place (the pano sets pin each file by
sha256; the sources are the crosswalk working store and the benchmark panos on the Hub):

```bash
# 1. rebuild the pano sets and check them against the committed files
python scripts/analysis/crosswalk_gemini_pano_set.py --check \
    --scratch <crosswalk store> --panos-root <dir holding juneau/panos and bend/panos>
# 2. re-derive the summary and the completeness check from the committed raw output
python scripts/analysis/crosswalk_gemini_legs_check.py --check
# 3. re-run a leg (paid; Vertex credentials in .env)
python scripts/model_comparison/run_crosswalk_gemini_legs.py --legs N1 \
    --stop-new-after <ISO time with offset> --stop-at <...> --kill-at <...>
```

Step 2 needs no cache and no cloud access. Step 3 at temperature 0.0 is not guaranteed to
return the same boxes (Gemini has answered differently on re-runs before), which is why the
raw output is the record.
