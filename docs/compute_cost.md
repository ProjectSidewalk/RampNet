# What our cluster compute has cost

**2,684.4 GPU-hours across 3,990 job allocations on klone since 2026-07-02, at $0.** That is
the compute side of every RampNet experiment run on Jon's klone account, and until now it was
recorded nowhere — the figures in [`tillicum.md`](tillicum.md) and
[`stage2_training_cost.md`](stage2_training_cost.md) were transcribed by hand, per job, when
someone remembered (#143). It is a snapshot as of the 2026-08-19 pull: **158.0 of those
GPU-hours are elapsed-so-far from 3 jobs that were still RUNNING** (`38304087` alone, 157.5 h),
and the next pull will re-record them finished and move the total.

**Plus 674.7 GPU-hours across 38 allocations on Tillicum since 2026-07-30, at $607.24** — the
only billed compute in the project, back-filled 2026-09-21 from a second committed dump
(see [Tillicum](#tillicum-6747-gpu-hours-60724-the-only-billed-compute) below). Of that,
$540.61 is the three Campaign A seed replicates (#51), which the seed-variance doc had
projected at ~$130 each and which cost ~$180 each.

The ledger is `analysis_out/compute_log.jsonl`, one row per job allocation, written by:

```bash
python scripts/analysis/slurm_usage.py --cluster klone --user jfroehli \
    --from-file docs/data/compute/sacct_klone_2026-08-19.txt \
    --by-name
```

The raw `sacct` dump that command parses is committed at
`docs/data/compute/sacct_klone_2026-08-19.txt` (765,754 bytes, sha256
`d6597d97e3ccca4324763195c66f268f6eaf76bc07b4e34d3c565ee4c4e8c69d`), so the numbers below are
re-derivable from a clean clone **with no cluster account** — the same reason `usage_log.jsonl`
is committed while `vertex_usage.py` needs cloud credentials. The ledger itself can never be
byte-identical on regeneration (every row carries a `recorded_at` stamp), but the dump can, and
`--from-file` prints its sha256 so a re-run can be checked against this line rather than
assumed to match; `tests/test_slurm_usage.py` asserts the committed ledger is exactly this
dump's parse. Regenerate the dump with `--print-command`.

## `sacct -D` is worth 4.3x, and it is the whole finding

Slurm reports only the **last incarnation** of a requeued job unless you pass `-D`. Our klone
work lives on the preemptable `ckpt` partition, where **95% of allocations end in `PREEMPTED`**
(3,780 of 3,990; 96% counting the 59 `REQUEUED` incarnations). So the default view does not
undercount slightly — it discards nearly everything:

| the #51 YOLO baseline (`yolo_curb_ramp_train`) | rows | GPU-hours |
| :--- | ---: | ---: |
| `sacct -D` (every incarnation) | 3,857 | **2,046.9** |
| `sacct` without `-D` (last incarnation per job id) | 27 | 470.5 |
| | | **4.35x** |

Any hand tally taken from a default `sacct` is short by this factor, and nothing about the
output says so. It is also why the ledger keys rows on **(cluster, job id, start)** rather than
the job id: 3,857 rows collapse to 27 keys otherwise.

**This validates rather than contradicts the number already in the repo.**
[`tillicum.md`](tillicum.md) records *"496.5 GPU-hours consumed on the baseline since
2026-07-24 (`sacct`, all arms)"*, written 2026-07-30 at 07:07. That figure was a **snapshot**
of a live `sacct -S 2026-07-24` on the baseline's job name: every incarnation alive after
07-24, with a still-running one counting its elapsed so far. Re-read that way from this dump
(`scripts/analysis/gpu_hours_as_of.py`, each incarnation's elapsed truncated at the query
instant):

```bash
python scripts/analysis/gpu_hours_as_of.py \
    --from-file docs/data/compute/sacct_klone_2026-08-19.txt \
    --since 2026-07-24 --at 2026-07-30T07:00 --job-name yolo_curb_ramp_train
# 497.5 GPU-hours as of 2026-07-30T07:00:00: 400 incarnation(s) ...
```

The baseline passes 496.5 at about 06:50 that morning, seventeen minutes before the line was
written (author time 07:07; the commit landed at 08:15, by which point the snapshot reads
503.9). It also confirms the original query was duplicate-inclusive: the same snapshot over
only the last incarnation per job id (what `sacct` shows without `-D`) is 85.8 GPU-hours.
Two things this check is *not*: it is not account-wide — every job name at that instant gives
553.2 — and it is not a running sum over jobs by their end time, which crosses 496.5 only at
2026-07-30T11:03 on the baseline, hours after the line was written, because it waits for each
incarnation to finish before counting any of it. An earlier version of this section used that
by-end sum over every job name and reported a crossing at 2026-07-29T21:17; that number was a
coincidence of two mistakes, not a validation.

## What the 2,684 hours went on

| job name | jobs | GPU-h | what it is |
| :--- | ---: | ---: | :--- |
| `yolo_curb_ramp_train` | 3,857 | 2,046.9 | the supervised YOLO baseline (#51) |
| `rampnet_run_a_84` | 6 | 528.6 | Run A, the epoch curve (#84) |
| `rampnet_cosine_rung_135` | 1 | 25.1 | the 8-epoch cosine rung (#135), one preempted incarnation; still PENDING its requeue at the 2026-08-19 pull, which the ledger does not record as an allocation |
| `qwen_curb_ramp_compare` | 20 | 19.3 | Qwen legs of the model comparison |
| `open_curb_ramp_compare` | 16 | 8.9 | OWLv2 / Grounding DINO legs |
| `eval_run_a_84` | 16 | 3.1 | Run A evaluation |
| everything else (46 names) | 74 | 52.5 | env builds, smoke tests, data prep, eval |

GPUs drawn, by allocation: `l40` 2,194, `l40s` 1,285, `h200` 456 (klone's `ckpt-g2` nodes),
`a40` 23, `p100` 6, `2080ti` 1. Consistent with [#135](https://github.com/ProjectSidewalk/RampNet/issues/135)'s
finding that the scavenger queue hands out whatever is free and the type is not worth waiting
for.

**The ledger records every job on the account, not only RampNet's.** 28 allocations named
`sal-*` / `arch_*` (34.3 GPU-h, **1.3%**) belong to other projects. That is deliberate: the
artifact is a complete measurement and attribution is left to the reader, rather than baking a
filter chosen once into a durable file. Use `--by-name`, and exclude those two prefixes for a
RampNet-only total of **2,650.0 GPU-h**.

## Cost

**$0.** Every one of these hours was on klone, which is free at the point of use (condo model,
and `ckpt` is scavenger). The price is paid in preemption instead: 95% of allocations were
preempted, and `stage2_training_cost.md` measures the resulting overhead at **1.67x** on the
paper's Stage 2 run — 44.7 h of compute stretched over 74.6 h of calendar across 15 restarts.

Rates live in `COMPUTE_PRICING` in `scripts/model_comparison/pricing.py`, verified-only with an
`as_of` date and a source, same discipline as the token table. A cluster with no entry prices
to `None`, not `$0` — "we checked and it is free" and "we have no rate" are different
statements and only one is safe to put in a paper.

## Tillicum: 674.7 GPU-hours, $607.24, the only billed compute

Back-filled 2026-09-21, five weeks after the klone pull, from
`docs/data/compute/sacct_tillicum_2026-09-21.txt` (7,282 bytes, sha256
`420642438d3b36b1bebb0dfd659bde759d5767882a3f22bceb9a847826e022fb`), pulled on Tillicum with
the exact command `--print-command` prints and parsed with:

```bash
python scripts/analysis/slurm_usage.py --cluster tillicum --user jfroehli \
    --from-file docs/data/compute/sacct_tillicum_2026-09-21.txt \
    --by-name
```

On a clean clone the ledger is rebuilt in append order: the klone command above first, then
this one — `tests/test_slurm_usage.py` compares the ledger to the two dumps' parses in that
order. Run against the committed ledger, either command appends nothing, because every row is
already there.

Every training allocation is named `yolo_curb_ramp_train`, so `--by-name` cannot separate the
runs. The attribution below comes from the `out:` line the launcher echoes at the top of each
job's log (`logs/yolo_train_till_<jobid>.out` on Tillicum), read 2026-09-21; it is not
derivable from the dump alone.

| run | jobs | GPU-h | $ | what it is |
| :--- | ---: | ---: | ---: | :--- |
| `y11x_tiles_s1` | 10 | 225.18 | 202.66 | Campaign A seed 1 (#51), 2026-09-03 → 09-14, ran all 60 epochs |
| `y11x_tiles_s2` | 10 | 195.45 | 175.91 | seed 2, 2026-09-03 → 09-13, 60 epochs |
| `y11x_tiles_s3` | 10 | 180.05 | 162.05 | seed 3, 2026-09-03 → 09-12, 60 epochs |
| `y11x_pano_h200` | 4 | 62.36 | 56.12 | the pano arm resumed from its klone checkpoint and run to epoch 60, 2026-08-04 → 08-06; it is a published arm in `model_comparison.md`, but its compute was recorded nowhere until now |
| `y11x_tiles_h200_probe` | 1 | 7.01 | 6.30 | measurement 3 in [`tillicum.md`](tillicum.md), bounded at 7 h and hit the wall |
| `yolo_data_prep` | 1 | 4.67 | 4.20 | the tiles dataset regeneration; 16,794 s = 4.665 GPU-h, $4.1985, i.e. the hand-transcribed $4.20 at cent precision |
| `tillicum_smoke`, `chain_env_probe` | 2 | 0.03 | 0.00 | `debug` QoS, UsageFactor 0 in Slurm |
| **total** | **38** | **674.74** | **607.24** | totals are from unrounded values; the rows above are rounded individually and do not sum to them exactly (the three replicate dollar rows add to $540.62 against a true $540.61) |

**Reconciled to the bill, to the cent.** `hyakusage` on 2026-09-21, saved as
`docs/data/compute/hyakusage_tillicum_2026-09-21.txt` (2,528 bytes, sha256
`3205d2dd8c4d0e4b6ea39ed323d86d1d8be5f7b23c308e215d5817977977d60f`), reports the current
billing cycle, 2026-08-26 to 2026-09-21, at **600.68 GPU hours, $540.61, 30 jobs**. The
ledger's 30 rows that ended in that window sum to 600.68 GPU-h and $540.61;
`tests/test_slurm_usage.py` parses those figures out of the committed `hyakusage` file and
asserts the ledger matches them. The August cycle (the other 8 rows) was drawn against the
100-hour demo credit: `hyakusage` shows **$23.35** of credit remaining, and $90.00 − $23.35 =
$66.65, which is this ledger's $66.62 plus the $0.03 that `hyakusage` charges for the `debug`
smoke job and Slurm's UsageFactor 0 does not (the disagreement documented in
[`tillicum.md`](tillicum.md)). So the ledger's lifetime figure is $607.24 and `hyakusage`'s
equivalent is $607.27; the 3-cent difference is that one job and nothing else. Campaign A was
the first spend against the $1,500/month budget, and it used 36% of one month. `hyakusage`
also states the credit has no expiration, which was unverified in `tillicum.md` until now.

**Three things this corrects.** (1) [`seed_variance_51_135.md`](seed_variance_51_135.md) said
the replicates would stop near epoch 48 because `CHAIN=5` buys six slices; each chain in fact
ran ten slices (24 of the 30 allocations hit the 24 h wall; the last link of each chain was
partial, and three links ran under two minutes and logged no epoch) and all three reached
epoch 60, so the per-replicate cost is 180 to 225 GPU-h and $162 to $203, not 144 GPU-h and
~$130. **The spread between replicates is mostly not restart overhead.** From the committed
`docs/data/seed_variance_51_135/y11x_tiles_s{1,2,3}/results.csv` `time` column, logged
epoch time is 212.5 / 188.0 / 173.5 h against 225.2 / 195.5 / 180.1 h billed, so restarts
account for 12.7 / 7.5 / 6.6 h — 6.1 h of the 45.1 h between s1 and s3. The median epoch is
the same in all three (≈10,400 s, 2.9 h); the rest is contiguous blocks of epochs at about
2.4× that — s1 epochs 1–3 and 44–49 (≈39 h excess), s2 epochs 41–43 (≈14 h), s3 none —
i.e. throughput stalls on the node or the filesystem, cause not established. Same 60
epochs on the same schedule, so the read is unaffected; but a fourth replicate should be
budgeted at the modal ~180 GPU-h / $162 with a stall tail up to ~$203, not at a mean.
(2) The `y11x_pano_h200` arm's 62.4 GPU-h were unrecorded anywhere. (3) The two
hand-transcribed figures in `tillicum.md` ($4.20 prep, $0.03 smoke) are now measured: the
prep job is 4.665 GPU-h at `normal` and prices to $4.20 at cent precision; the smoke job is
0.03 GPU-h at `debug`, which this ledger prices at $0 per Slurm's UsageFactor while
`hyakusage` charges $0.03 — still unresolved and still capped at $0.90 per job.

## klone, 2026-09-24: the #131 Phase 1 replication, pulled by job id

Three jobs, 0.22 GPU-hours, $0, from `docs/data/compute/sacct_klone_2026-09-24_sa131.txt`
(519 bytes, sha256 `5a08c98d9885bb789b6cc7657f1489e490bff11ffdb18ff57401999efe7a6c36`), pulled
on klone with the `--print-command` invocation plus `-j 40546626,40546727,40549843` so it holds
these three allocations and nothing else, and parsed with:

```bash
python scripts/analysis/slurm_usage.py --cluster klone --user jfroehli \
    --from-file docs/data/compute/sacct_klone_2026-09-24_sa131.txt --out analysis_out/compute_log.jsonl
```

| job | what | partition | elapsed | GPU-h |
| :--- | :--- | :--- | ---: | ---: |
| 40546626 `sa131_unpack` | the seven US splits from the Hub onto scratch (CPU) | ckpt-all | 218 s | 0 |
| 40549843 `sa131_phase1` | `silent_activation.py`, ckpt copy | ckpt-all, L40S on g3124 | 527 s | 0.146 |
| 40546727 `sa131_phase1` | `silent_activation.py`, lab allocation | gpu-l40s, L40S on g3104 | 271 s | 0.075 |

The two GPU jobs are the same run twice; both replicas are byte-identical
([`data_scaling_59.md` §0c](data_scaling_59.md), #131). A pull by job id is the
right shape for a small experiment: it adds exactly its own rows, so the ledger stays the sum of
its committed dumps and two experiments pulled the same day cannot re-record each other's jobs.
(A pull by date range would also have re-recorded the plan-item-4 arms running that day, which
#180 records from its own dump.)

## klone, 2026-09-24: the #86 context experiment, 16.5 GPU-hours, $0

Five jobs: the four arms on the lab's `gpu-l40s` allocation (no preemption, so one incarnation
each) and the CPU env build on `ckpt-all`. Pulled by job id on 2026-09-24 into
`docs/data/compute/sacct_klone_2026-09-24.txt` (884 bytes, sha256
`795acb09313778f441b5689c0060f34728c0cd6565637993be11774544b86241`) on a klone login node with
the `--print-command` invocation plus `-j`:

```bash
sacct -X -D -P -n -u jfroehli -S 2026-07-01 \
    --format=JobID,JobName%60,Cluster,Partition,QOS,State,Submit,Start,End,ElapsedRaw,AllocTRES,NNodes,ExitCode \
    -j 40485927,40486691,40486692,40486693,40486694 > sacct_klone_2026-09-24.txt
```

The first two lines are what `slurm_usage.py --cluster klone --user jfroehli --print-command`
prints. Re-running the command on 2026-09-24 reproduced the committed dump's sha256. Parsed with:

```bash
python scripts/analysis/slurm_usage.py --cluster klone --user jfroehli \
    --from-file docs/data/compute/sacct_klone_2026-09-24.txt \
    --by-name
```

The pull is by job id rather than a date window, so that a window would not sweep in other jobs
run on the account the same day (the #131 replication ran on klone that night and records its
own). The ledger is rebuilt in append order: klone 2026-08-19, Tillicum 2026-09-21, the #131
pull `sacct_klone_2026-09-24_sa131.txt` (above), this file, then the 2026-09-26, 2026-09-27 and 2026-10-03 pulls below;
`tests/test_slurm_usage.py` compares all nine. What the five rows are is in
[`context_fov_86.md`](context_fov_86.md) §5.

## klone, 2026-09-26: the context experiment's resolution and seed arms, 13.6 GPU-hours, $0

Five more jobs for the same experiment (PR #187): the CPU downsample on `ckpt-all` and four
L40S jobs on the lab's allocation (the two resolution arms `fov25px57` / `fov25px122` and the
seed-87 runs of fov25 and fov90), one incarnation each, all COMPLETED. Pulled by job id on
2026-09-26 into `docs/data/compute/sacct_klone_2026-09-26.txt` (895 bytes, sha256
`a7b0e91eb2ae29272ef8672a55d3e038147c7788400821565d43e170c07ded16`) on a klone login node:

```bash
sacct -X -D -P -n \
    --format=JobID,JobName%60,Cluster,Partition,QOS,State,Submit,Start,End,ElapsedRaw,AllocTRES,NNodes,ExitCode \
    -j 40599892,40599914,40599915,40599943,40599944 > sacct_klone_2026-09-26.txt
```

Parsed with:

```bash
python scripts/analysis/slurm_usage.py --cluster klone --user jfroehli \
    --from-file docs/data/compute/sacct_klone_2026-09-26.txt \
    --out analysis_out/compute_log.jsonl --by-name
```

`tests/test_slurm_usage.py` pins the five rows' names, GPU counts and 13.61 GPU-hours, by job
id. What each row is, with the per-arm training time, is in
[`context_fov_86.md`](context_fov_86.md) §5.

## klone, 2026-09-27: the #48 pass-2 challenger offload, 9.26 GPU-hours, $0

Ten jobs for #48 (PR #200): a CPU-only env build and model download on `ckpt-all`
(`mv48-setup`), then three arrays on `ckpt-all`. The arrays ran Molmo2-8B in 4 shards,
Qwen3-VL-8B in 3, and OWLv2 + Grounding DINO in 2, over the 1,307 panos the 30 m
widening added to the Richmond neighbourhood bundle. Each shard took one GPU. The arrays
were submitted for L40S and widened to any 40 GB+ GPU while pending, so they ran on 1 L40S,
6 A40 and 2 A100. All incarnations COMPLETED with no requeues, so all are free. The per-leg
wall-clock and s/pano rows are in `analysis_out/usage_log.jsonl`, 11 rows,
one per leg per shard. The scripts and the runbook are in `scripts/analysis/multiview_48_klone/`.
Pulled by job id on 2026-09-27 into `docs/data/compute/sacct_klone_2026-09-27_mv48.txt`
(1,811 bytes, sha256
`3000de53d4c0da2ce64a242a49adcfa9b8e8e9a19899fc2c9e9d77847aaffb76`) on a klone login node:

```bash
sacct -X -D -P -n \
    --format=JobID,JobName%60,Cluster,Partition,QOS,State,Submit,Start,End,ElapsedRaw,AllocTRES,NNodes,ExitCode \
    -j 40770073,40770191,40770192,40770193 > sacct_mv48.txt
```

Parsed with:

```bash
python scripts/analysis/slurm_usage.py --cluster klone --user jfroehli \
    --from-file docs/data/compute/sacct_klone_2026-09-27_mv48.txt \
    --out analysis_out/compute_log.jsonl
```

`tests/test_slurm_usage.py` pins the dump's hash and includes its ten rows in the
ledger-equals-dumps check.

## klone, 2026-09-27: the #35 cascade transfer run, 0.49 GPU-hours, $0

One L40S job on the lab's allocation (`gpu-l40s`, QOS normal, no preemption, one incarnation):
the Vistas parity arm on four splits and RampNet's 1× pass timed on the same GPU. Pulled by job
id on 2026-09-27 into `docs/data/compute/sacct_klone_2026-09-27_cascade35.txt` (189 bytes,
sha256 `b2d52b30f955189e557cefde4209ee3977b0023c79dad5cbceede6e3d41679b8`) on a klone login node
with the `--print-command` invocation plus `-j 40774146`, and parsed with:

```bash
python scripts/analysis/slurm_usage.py --cluster klone --user jfroehli \
    --from-file docs/data/compute/sacct_klone_2026-09-27_cascade35.txt --out analysis_out/compute_log.jsonl
```

| job | what | partition | elapsed | GPU-h |
| :--- | :--- | :--- | ---: | ---: |
| 40774146 `cascade35_transfer` | `scripts/analysis/cascade_transfer_35.slurm` | gpu-l40s, L40S on g3102 | 1,780 s | 0.494 |

The per-leg split of that time (model load, inference, s/pano) is in the job's eight `paid: false`
rows in `analysis_out/usage_log.jsonl` and in [`cascade_cost_35.md` §Transfer](cascade_cost_35.md).
The four RampNet rows (labels `input-res-25:*`, because the job reused the #25 sweep's `extract`)
were written with `"issue": 25`; that field was corrected to 35 by hand after review, and nothing
else in those rows changed. `extract` now takes `--issue`, which the launcher passes.

## klone, 2026-09-27: the DA3 calibration (#101), 1.94 GPU-hours, $0

Three jobs of `scripts/analysis/da3_calibration_101.slurm`, all on `ckpt-all`, one incarnation
each, all COMPLETED (none preempted): the smoke test `40774578` (A40, 159 s), the first full
extraction `40774944` (A40, 2,625 s) and the re-extraction with the lowest-plane ground fit
`40777019` (Quadro RTX 6000, 4,208 s). Pulled by job id on 2026-09-27 into
`docs/data/compute/sacct_klone_2026-09-27_da3_101.txt` (556 bytes, sha256
`245b344601738e7a0ec1954ad64aa13f93dcb2d8df75c750bf3ff6a685773774`) on a klone login node:

```bash
sacct -X -D -P -n -u jfroehli \
    --format=JobID,JobName%60,Cluster,Partition,QOS,State,Submit,Start,End,ElapsedRaw,AllocTRES,NNodes,ExitCode \
    -j 40774578,40774944,40777019 > sacct_klone_2026-09-27_da3_101.txt
```

Parsed with:

```bash
python scripts/analysis/slurm_usage.py --cluster klone --user jfroehli \
    --from-file docs/data/compute/sacct_klone_2026-09-27_da3_101.txt \
    --out analysis_out/compute_log.jsonl --by-name
```

The per-pano timings (the script's own `paid: false` rows in `analysis_out/usage_log.jsonl`) and
what each run produced are in [`da3_calibration_101.md`](da3_calibration_101.md) §9 (the
ground-fit change between the two full runs is §8). Two of the three usage rows were relabelled by
hand when appended; §9 says which.

## klone, 2026-10-03: the augmentation fine-tune screen (#82), 108.66 GPU-hours, $0

Every klone allocation of the #82 screen: the eight 2,000-step fine-tunes (four arms x two
seeds, 4 GPUs each), their requeued, preempted, failed and cancelled incarnations, the CPU job
that packed the conda env into a tarball, and the nine scoring jobs (the released checkpoint and
the eight fine-tunes, one GPU each), all on `ckpt-all`. Pulled by job id on 2026-10-03 into
`docs/data/compute/sacct_klone_2026-10-03_aug82.txt` (7,381 bytes, sha256
`befd499289889b6a71037d3fdea1355a5cb37be956b638d26c9e60bc6df1b4c1`) on a klone login node. The
job ids are every job named `aug82*` on the account since 2026-10-01:

```bash
IDS=$(sacct -X -D -P -n -u jfroehli -S 2026-10-01 --format=JobID,JobName%60 \
      | awk -F'|' '$2 ~ /^aug82/ {print $1}' | sort -u | paste -sd,)
sacct -X -D -P -n -u jfroehli -S 2026-07-01 \
    --format=JobID,JobName%60,Cluster,Partition,QOS,State,Submit,Start,End,ElapsedRaw,AllocTRES,NNodes,ExitCode \
    -j "$IDS" > sacct_klone_2026-10-03_aug82.txt
```

Parsed with:

```bash
python scripts/analysis/slurm_usage.py --cluster klone --user jfroehli \
    --from-file docs/data/compute/sacct_klone_2026-10-03_aug82.txt \
    --out analysis_out/compute_log.jsonl --by-name
```

| what | records | GPU-h |
| :--- | ---: | ---: |
| fine-tunes, the incarnation that finished (8 runs) | 8 | 79.51 |
| fine-tunes, incarnations preempted or requeued before finishing | 7 | 23.13 |
| fine-tunes, failed at start (dangling HF cache link, jobs 41103263-70) | 8 | 0.15 |
| fine-tunes, cancelled before starting | 10 | 0 |
| scoring on all 12 bundles (released + 8 fine-tunes) | 9 | 5.87 |
| env tarball (CPU) | 1 | 0 |
| **total** | **43** | **108.66** |

A preempted incarnation's work is not all lost: training resumes from `latest_checkpoint.pth`,
so part of those 23.13 GPU-hours carried into the finished runs. The frozen probe (Step 1) ran on
makelab2, which has no Slurm; its four `paid: false` rows (`aug-probe-82:*`, 3.97 h of A40 time
for extraction plus a 624 s CPU stats pass) are in `analysis_out/usage_log.jsonl`. What the runs
produced is in [`aug_transfer_82.md`](aug_transfer_82.md).

## klone, 2026-10-19: the Juneau split's GPU run (#254), 2.75 GPU-hours, $0

The RampNet extraction, the replication control and the eight free challenger legs for the
juneau split, after makelab2 wedged on a stuck NFS mount (`docs/juneau_split_254.md` §5). The
first four submissions sat at `AssocGrpCpuLimit` on `gpu-l40s` and were cancelled before
starting, then resubmitted to `ckpt-g2`. Pulled by job id on 2026-10-19 into
`docs/data/compute/sacct_klone_2026-10-19_juneau254.txt` (1,704 bytes, sha256
`93b3355409dd9f072c96f8457ceea789922e84c58b23184143c0200f38623d30`) on a klone login node:

```bash
IDS=42033697,42033698,42033699,42033700,42034543,42034544,42034545,42034546,42034817,42035326,42035327
sacct -X -D -P -n -u jfroehli -S 2026-07-01 \
    --format=JobID,JobName%60,Cluster,Partition,QOS,State,Submit,Start,End,ElapsedRaw,AllocTRES,NNodes,ExitCode \
    -j "$IDS" > sacct_klone_2026-10-19_juneau254.txt
python scripts/analysis/slurm_usage.py --cluster klone --user jfroehli \
    --from-file docs/data/compute/sacct_klone_2026-10-19_juneau254.txt \
    --out analysis_out/compute_log.jsonl --by-name
```

| job | what | GPU | GPU-h |
| :--- | :--- | :--- | ---: |
| 42033697-700 | first submission, cancelled before starting | — | 0 |
| 42034546 | Qwen3-VL-32B on the broken env, cancelled before starting | — | 0 |
| 42034543 | repro, extract, parity, OWLv2 + Grounding DINO (its Qwen3-VL-8B step failed) | 1 H200 | 0.36 |
| 42034544 | the three YOLO pano arms | 1 H200 | 0.07 |
| 42034545 | Molmo2-8B, failed on every pano (no `Python.h`) | 1 H200 | 0.17 |
| 42034817 | Molmo2-8B, re-run | 1 L40 | 0.52 |
| 42035326 | Qwen3-VL-8B, re-run | 1 L40 | 0.28 |
| 42035327 | Qwen3-VL-32B | 2 L40 | 1.35 |
| **total** | **11 records** | | **2.75** |

The failed attempts are counted: the GPU time was spent. The abandoned makelab2 attempt that
preceded this has no Slurm record; its `paid: false` rows (three YOLO legs plus back-filled
repro and extract) are in `analysis_out/usage_log.jsonl`, marked abandoned.

## Gaps, stated

- **Tillicum is a snapshot as of 2026-09-21.** Nothing after that date is in the ledger; the
  next Tillicum campaign needs another pull, with the same command and a new dated dump.
  Nothing was RUNNING at the pull, so no row will be re-recorded.
- **The window starts 2026-07-02.** The klone dump was pulled with `-S 2026-07-01` and its first
  record started 2026-07-02, so nothing here says whether older records exist on the account;
  it is only where this pull begins, not where RampNet's compute begins.
- **The paper's own Stage 1 and Stage 2 runs are not here at all.** They ran on a different
  user's account (see [`stage1_generation_cost.md`](stage1_generation_cost.md)), so they are
  outside this `sacct` query and are not recoverable through it. What survives of them is the
  TensorBoard-derived measurement in [`stage2_training_cost.md`](stage2_training_cost.md):
  ~56 GPU-hours per epoch, ~12 epochs.
- **Retention is finite.** `sacct` keeps job records for a while and then does not. This
  back-fill was possible in August 2026 (klone) and September 2026 (Tillicum); the same
  queries in 2027 will return less.
- **GPU time on a host without Slurm is not in this ledger, by design.** makelab2 (the lab's
  A40) has no `sacct`, and `compute_log.jsonl` is asserted equal to the `sacct` dump's parse, so
  a row for it cannot go here. It goes in `analysis_out/usage_log.jsonl` instead, the same
  append-only ledger the paid API legs use, as a `paid: false` row with the host, GPU and
  `elapsed_s`. The two #163 Vistas re-runs are the example: 237.153 s and 191.318 s on
  makelab2, recorded there and quoted, with the per-stage breakdown, in the cost paragraph of
  [`vistas_transfer_126.md` §Resolution parity](vistas_transfer_126.md). At $0 it changes no total,
  but a reader who starts here should not conclude the time went unrecorded.

## klone, 2026-10-21: re-staging the Stage 2 dataset (#263), 0 GPU-hours, $0

Two CPU-only jobs on the `ckpt` partition that rebuilt the purged scrubbed copy of the Stage 2
dataset (`docs/restage_263.md`). `42083469` ran `download_dataset.py` and died after 2 h 02 m
at the Arrow-conversion step on a disk quota; `42090420` ran `scripts/restage_from_parquet.py`
for 4 h 14 m until the partition preempted it, then 37 m after the requeue. No GPU was
allocated, so the ledger rows carry 0 GPU-hours; the time is recorded because free compute
still costs time. Pulled by job id on 2026-10-21 into
`docs/data/compute/sacct_klone_2026-10-21_restage263.txt` (474 bytes, sha256
`e5d961270dc4d8436f0a73727f5c8bbb288ca357b69d840e2a62e04199f8d9cf`):

```bash
sacct -X -D -P -n -j 42083469,42090420 \
    --format=JobID,JobName%60,Cluster,Partition,QOS,State,Submit,Start,End,ElapsedRaw,AllocTRES,NNodes,ExitCode \
    > sacct_klone_2026-10-21_restage263.txt
python scripts/analysis/slurm_usage.py --cluster klone --user jfroehli \
    --from-file docs/data/compute/sacct_klone_2026-10-21_restage263.txt \
    --out analysis_out/compute_log.jsonl --by-name
```

| job | what | CPUs | wall-clock | GPU-h |
| :--- | :--- | ---: | ---: | ---: |
| 42083469 | `download_dataset.py`, failed at the Arrow step (`Errno 122`) | 16 | 2 h 02 m | 0 |
| 42090420, incarnation 1 | `restage_from_parquet.py`, preempted after writing most of `train/` | 12 | 4 h 14 m | 0 |
| 42090420, incarnation 2 | resume; exit 1 is the count check seeing the nine placeholder rows | 12 | 37 m | 0 |

## klone, 2026-10-22: the #263 control arm, 37.29 GPU-hours, $0

Six training allocations and five scoring jobs, all on `ckpt-all` and free
([`control_arm_263.md`](control_arm_263.md)). None was preempted, so `-D` adds no incarnation
here, but the pull uses it anyway. The first submission (`42104181`-`83`) landed on node `g3110`
and failed at `torch.cuda.set_device` with an uncorrectable ECC error on one GPU. Seed 1 had
first spent 50 min building the env tarball that every later job unpacked, which is why its
failed row is 3,051 s and the other two are 40 s and 43 s. The resubmission excluded `g3110`.
Pulled by job id on 2026-10-22 into `docs/data/compute/sacct_klone_2026-10-22_control263.txt`
(2,067 bytes, sha256 `43350cebb44d436cd9f97a4f92ac7fb38cba83cf50a5603b318bc56c8cfa6acb`):

```bash
sacct -X -D -P -n -j 42104181,42104182,42104183,42108716,42108717,42108718,42152649,42152650,42152651,42152652,42152687 \
    --format=JobID,JobName%60,Cluster,Partition,QOS,State,Submit,Start,End,ElapsedRaw,AllocTRES,NNodes,ExitCode \
    > sacct_klone_2026-10-22_control263.txt
python scripts/analysis/slurm_usage.py --cluster klone --user jfroehli \
    --from-file docs/data/compute/sacct_klone_2026-10-22_control263.txt \
    --out analysis_out/compute_log.jsonl --by-name
```

| job | what | GPUs | wall-clock | GPU-h |
| :--- | :--- | ---: | ---: | ---: |
| 42104181 | seed 1, FAILED on g3110 (ECC) after building the env tarball | 4 L40S | 50 m 51 s | 3.39 |
| 42104182 | seed 2, FAILED on g3110 (ECC) | 4 L40S | 40 s | 0.04 |
| 42104183 | seed 3, FAILED on g3110 (ECC) | 4 L40S | 43 s | 0.05 |
| 42108716 | seed 1, 2,000 steps | 4 L40S | 2 h 20 m 56 s | 9.40 |
| 42108717 | seed 2, 2,000 steps | 4 L40S | 2 h 20 m 38 s | 9.38 |
| 42108718 | seed 3, 2,000 steps | 4 A40 | 2 h 59 m 08 s | 11.94 |
| 42152649 | score released, 14 splits | 1 A40 | 47 m 27 s | 0.79 |
| 42152650 | score control_s1, 14 splits | 1 A40 | 48 m 47 s | 0.81 |
| 42152651 | score control_s2, 14 splits | 1 A40 | 48 m 47 s | 0.81 |
| 42152652 | score control_s3, 14 splits | 1 L40S | 31 m 41 s | 0.53 |
| 42152687 | score the #82 controls on bayonne and juneau | 1 A40 | 9 m 04 s | 0.15 |

Training 34.20 GPU-h, 3.48 of it in the three failed runs; scoring 3.10 GPU-h.

## klone, 2026-11-04 to 2026-11-09: the #274 crosswalk detector, 84.09 GPU-hours, $0

Every klone allocation of the Stage 1 crosswalk detector study
([`stage1_crosswalk_sdot_274.md`](stage1_crosswalk_sdot_274.md)): the training runs of
`crosswalk_s1` to `crosswalk_s5` (three seeds for s1, s3, s4 and s5), their smoke runs, and every
inference job (val/test, (b′), the confirmation cities, the PS-label probe, Columbia, Bayonne,
the Juneau draws and the hard-negative mining). All on `ckpt-all`, so free. This was recorded
late: the runs finished on 2026-11-09 and the pull was made on 2026-11-24, during review of
#300. Pulled on 2026-11-24 (Pacific; the rows' `recorded_at` is 2026-11-25 UTC) into
`docs/data/compute/sacct_klone_2026-11-24_crosswalk274.txt` (11,471 bytes, sha256
`e9a53ad12c724fc54d133d506461a1cb93342aac8f0ea44eb0e8b76939540543`) on a klone login node.
The records are every job named `cw274*` or `crosswalk274*` on the account since 2026-11-01;
every job id the study doc names is among them:

```bash
sacct -X -D -P -n -u jfroehli -S 2026-11-01 \
    --format=JobID,JobName%60,Cluster,Partition,QOS,State,Submit,Start,End,ElapsedRaw,AllocTRES,NNodes,ExitCode \
    | awk -F'|' '$2 ~ /^(cw274|crosswalk274)/' > sacct_klone_2026-11-24_crosswalk274.txt
python scripts/analysis/slurm_usage.py --cluster klone --user jfroehli \
    --from-file docs/data/compute/sacct_klone_2026-11-24_crosswalk274.txt \
    --out analysis_out/compute_log.jsonl --by-name
```

Training, 4 GPUs per job, 1,000 optimizer steps unless a smoke run:

| job | what | state | GPUs | wall-clock | GPU-h |
| :--- | :--- | :--- | :--- | ---: | ---: |
| 42846045 | s1 smoke | COMPLETED | 4 A40 | 2 m 43 s | 0.18 |
| 42847503 | s1, first submission (cause not checked) | FAILED | 4 L40S | 32 s | 0.04 |
| 42850559 | `crosswalk_s1` | COMPLETED | 4 A40 | 1 h 34 m 46 s | 6.32 |
| 42951523 | `crosswalk_s2` | COMPLETED | 4 A40 | 1 h 34 m 40 s | 6.31 |
| 43016471 | s3 smoke | COMPLETED | 4 A40 | 2 m 32 s | 0.17 |
| 43017597 | `crosswalk_s3` | COMPLETED | 4 L40 | 1 h 14 m 04 s | 4.94 |
| 43057106 | `crosswalk_s1_seed2` | COMPLETED | 4 A40 | 1 h 34 m 09 s | 6.28 |
| 43057107 | `crosswalk_s1_seed3` | COMPLETED | 4 L40 | 1 h 14 m 54 s | 4.99 |
| 43057108 | `crosswalk_s3_seed2` | COMPLETED | 4 A40 | 1 h 34 m 59 s | 6.33 |
| 43057109 | `crosswalk_s3_seed3` | COMPLETED | 4 A40 | 1 h 34 m 07 s | 6.27 |
| 43075000 | s4 smoke | COMPLETED | 4 L40 | 2 m 29 s | 0.17 |
| 43075001 | `crosswalk_s4` (seed 1, adopted) | COMPLETED | 4 A40 | 1 h 33 m 28 s | 6.23 |
| 43075002 | `crosswalk_s4_seed2` | COMPLETED | 4 L40 | 1 h 13 m 42 s | 4.91 |
| 43075003 | `crosswalk_s4_seed3` | COMPLETED | 4 L40 | 1 h 13 m 57 s | 4.93 |
| 43086260 | s5 smoke | COMPLETED | 4 L40S | 2 m 24 s | 0.16 |
| 43086644 | `crosswalk_s5` (seed 1), incarnation 1 | PREEMPTED | 4 A40 | 50 m 17 s | 3.35 |
| 43086644 | the same, incarnation 2 | PREEMPTED | 4 A40 | 27 s | 0.03 |
| 43086644 | the same, incarnation 3 (resumed) | COMPLETED | 4 A40 | 47 m 55 s | 3.19 |
| 43086645 | `crosswalk_s5_seed2` | COMPLETED | 4 A40 | 1 h 33 m 22 s | 6.22 |
| 43086646 | `crosswalk_s5_seed3` | COMPLETED | 4 A40 | 1 h 32 m 50 s | 6.19 |

Inference, 1 GPU per job:

| jobs | what | records | GPU-h |
| :--- | :--- | ---: | ---: |
| 42861556-43063884 | s1 to s3: val/test, (b′), mining, cities, PS labels, the seed replicates | 20 | 4.45 |
| 43076556-43076588 | s4: three seeds on val/test, (b′), cities, PS labels, Columbia, Bayonne | 12 | 1.44 |
| 43093845-43093854 | s5: the same, plus the fresh Juneau eval draw for s4 and s5 | 10 | 0.99 |

Training 77.22 GPU-h over 20 records (one of them the 32 s failure, four of them smoke runs);
inference 6.87 GPU-h over 42 jobs. A training run takes about 6.3 GPU-hours on A40s and 4.9 on
L40s. s5 seed 1 was preempted at 50 min and resumed from its checkpoint, so part of incarnation
1's 3.35 GPU-hours carried into the finished run. The #274 work that ran on the local RTX 3070
(the Vistas placement passes, `bprime-prep`, the klone-vs-local inference check) has no Slurm
record and no `usage_log.jsonl` row; the study doc says so beside those steps.

## klone, 2026-11-13: the #285 `crosswalk_s6` study, 65.39 GPU-hours, $0

Every klone allocation of the `crosswalk_s6` pre-registered test
([`crosswalk_followups_285.md`](crosswalk_followups_285.md), section A4): the ten calibration
inference jobs for `crosswalk_s4` seeds 1 to 3, the smoke run, the seven training runs (full and
half dose, three seeds each, and the step control) with the six that failed on the scrubbed quota
error and their reruns, and every inference job of the seven trained models. All on `ckpt-all`, so
free. This was recorded late: the jobs ran on 2026-11-13, and the pull was made on 2026-11-25
during review of #301. Pulled on a klone login node on 2026-11-25 into
`docs/data/compute/sacct_klone_2026-11-25_cw285.txt` (13,920 bytes, sha256
`e3ecc2060d284f5f4997c679d2a8fc15fd4ae2219c7fac2db857476fb6e8adc1`). The records are every job
named `cw285*` on the account since 2026-11-01 (the scripts under
`scripts/analysis/stage1_crosswalk_sdot_274/` name every #285 job `cw285_*`); every job id the
study doc names is among them:

```bash
sacct -X -D -P -n -u jfroehli -S 2026-11-01 \
    --format=JobID,JobName%60,Cluster,Partition,QOS,State,Submit,Start,End,ElapsedRaw,AllocTRES,NNodes,ExitCode \
    | awk -F'|' '$2 ~ /^cw285/' > sacct_klone_2026-11-25_cw285.txt
python scripts/analysis/slurm_usage.py --cluster klone --user jfroehli \
    --from-file docs/data/compute/sacct_klone_2026-11-25_cw285.txt \
    --out analysis_out/compute_log.jsonl --by-name
```

Training, 4 GPUs per job; full dose and the step control 1,397 steps, half dose 1,198:

| job | what | state | GPUs | wall-clock | GPU-h |
| :--- | :--- | :--- | :--- | ---: | ---: |
| 43218825 | smoke, 20 steps on `root_v6_full` | COMPLETED | 4 A40 | 2 m 27 s | 0.16 |
| 43218827 | `v6full_s1`, first run (scrubbed quota error) | FAILED | 4 A40 | 1 h 40 m 07 s | 6.67 |
| 43218828 | `v6full_s2` | COMPLETED | 4 A100 | 1 h 04 m 07 s | 4.27 |
| 43218829 | `v6full_s3`, first run (scrubbed quota error) | FAILED | 4 A40 | 1 h 09 m 40 s | 4.64 |
| 43218830 | `v6half_s1`, first run (scrubbed quota error) | FAILED | 4 A40 | 1 h 13 m 50 s | 4.92 |
| 43218831 | `v6half_s2`, first run (scrubbed quota error) | FAILED | 4 A100 | 30 m 16 s | 2.02 |
| 43218832 | `v6half_s3`, first run (scrubbed quota error) | FAILED | 4 A40 | 17 s | 0.02 |
| 43218833 | `v4steps1397_s1`, first run (scrubbed quota error) | FAILED | 4 A40 | 17 s | 0.02 |
| 43224827 | `v6full_s1` (rerun) | COMPLETED | 4 A100 | 1 h 03 m 31 s | 4.23 |
| 43224828 | `v6full_s3` (rerun) | COMPLETED | 4 A40 | 2 h 07 m 54 s | 8.53 |
| 43224829 | `v6half_s1` (rerun) | COMPLETED | 4 A100 | 54 m 51 s | 3.66 |
| 43224830 | `v6half_s2` (rerun) | COMPLETED | 4 A40 | 1 h 50 m 40 s | 7.38 |
| 43224831 | `v6half_s3` (rerun) | COMPLETED | 4 A40 | 1 h 50 m 36 s | 7.37 |
| 43224832 | `v4steps1397_s1` (rerun) | COMPLETED | 4 L40S | 1 h 39 m 43 s | 6.65 |

Inference, 1 GPU per job:

| jobs | what | records | GPU-h |
| :--- | :--- | ---: | ---: |
| 43218286-43218295 | calibration: `crosswalk_s4` seeds 1 to 3 on Laurens and Juneau, seeds 2 and 3 on (b′) and the fresh Juneau draw | 10 | 0.48 |
| 43224951-43235624 | the seven s6 models: val/test, (b′), Juneau, Laurens and the fresh Juneau draw; seed 1 of each arm also on the confirmation cities, the PS labels, Columbia and Bayonne | 47 | 4.36 |

Training 60.55 GPU-h over 14 records, 18.30 of it in the six runs that failed on the storage error
and were started again from step 0; the seven finished runs and the smoke run are 42.25. Inference
4.83 GPU-h over 57 jobs. The tables sum the ledger's per-row GPU-hours, which are rounded to four places,
as every section here does: the s6 range's rows sum to 4.355, shown as 4.36, while from the dump's elapsed
seconds it is 4.3547, which would round to 4.35 (and 0.48 + 4.35 = 4.83). Unlike #274, none was preempted, so `-D` adds no incarnation here. The
#285 work that ran locally, on the CPU or the RTX 3070 (the car-top rule, the missed-crosswalk
page and s4's committed Juneau and Laurens predictions, the OSM placement passes, the A4 build, and
the A4 follow-up sheets), has no Slurm record and no `usage_log.jsonl` row; the study doc says so
in its compute section.
## klone, 2026-11-19 to 2026-12-09: the #107 DINOv3 backbone arm, 210.82 GPU-hours, $0

Every klone allocation of the backbone comparison
([`dinov3_backbone_107.md`](dinov3_backbone_107.md)): the download and re-stage of the dataset,
the smoke test, one five-epoch training run, two one-epoch seed replicates, and the scoring of
every checkpoint. All on `ckpt` or `ckpt-all`, so free. Pulled on 2026-12-13 (Pacific; the rows'
`recorded_at` is 2026-12-14 UTC). That pull used another column list, without `Cluster` and
`QOS`, so `docs/data/compute/sacct_klone_2026-12-13_dinov3_107.txt` (8,459 bytes, sha256
`55a25d9884165171ffaf42d0a5265eb1f7f581b4f90b27bc8d3f4f364d7b9962`) is the pull with its columns
put in the parser's order, `klone` filled in, and the QOS left blank. To pull it again directly:

```bash
sacct -X -D -P -n -j 43407600,43407601,43407602,43407603,43502701-43502713,43502864-43502875,\
43509720,43509721,43517395-43517403,43527574,43527575,43527583-43527586,43998859,43998860 \
    --format=JobID,JobName%60,Cluster,Partition,QOS,State,Submit,Start,End,ElapsedRaw,AllocTRES,NNodes,ExitCode
python scripts/analysis/slurm_usage.py --cluster klone --user jfroehli \
    --from-file docs/data/compute/sacct_klone_2026-12-13_dinov3_107.txt \
    --out analysis_out/compute_log.jsonl --by-name
```

| jobs | what | records | GPUs | wall-clock | GPU-h |
| :--- | :--- | ---: | :--- | ---: | ---: |
| 43407603, incarnation 1 | seed 42, epochs 1 to 4 and part of 5; requeued | 1 | 16 A40 | 8 h 07 m 31 s | 130.00 |
| 43407603, incarnation 2 | seed 42, the rest of epoch 5 | 1 | 16 A40 | 1 h 34 m 47 s | 25.28 |
| 43527574 | seed 1, one epoch | 1 | 4 A100 | 3 h 39 m 12 s | 14.61 |
| 43527575 | seed 2, one epoch | 1 | 4 A40 | 6 h 04 m 45 s | 24.32 |
| 43407602 | smoke test | 1 | 1 A40 | 15 m 28 s | 0.26 |
| 43502702-43502713 | first scoring submission: one split scored, then stopped by a list bug | 12 | 1 each | | 0.62 |
| 43502864-43502875, 43509721, 43527584, 43527586 | score 15 checkpoints on 14 splits | 15 | 1 each | | 10.79 |
| 43517395-43517403 | score the nine ConvNeXt V2 seeds on five splits | 9 | 1 each | | 1.74 |
| 43998859, 43998860 | re-score two of those seeds on the other nine splits (host check) | 2 | 1 each | | 3.19 |
| 43407600, 43407601, and four hash jobs | dataset download and re-stage; checkpoint hashes | 6 | none | | 0 |

Training is 194.21 GPU-h; scoring is 16.35 GPU-h and the smoke test 0.26.
