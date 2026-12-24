"""The compute half of what an experiment cost (#143).

The fixtures below are shaped like the two Tillicum jobs whose cost is already
written down in docs/tillicum.md, so the parser is checked against numbers that
were arrived at independently of it rather than against itself.
"""
import json
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts", "analysis"))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts", "model_comparison"))

import slurm_usage  # noqa: E402
from slurm_usage import (  # noqa: E402
    gpu_hours_as_of, gpus_from_tres, is_terminal, latest_rows, new_rows, parse_sacct,
    print_by_name, row_key, sacct_command, summarize, SACCT_FIELDS, COLUMNS,
)
import gpu_hours_as_of as as_of_script  # noqa: E402
from rampnet import ledger  # noqa: E402

KLONE_DUMP = os.path.join(REPO_ROOT, "docs", "data", "compute", "sacct_klone_2026-08-19.txt")
TILLICUM_DUMP = os.path.join(REPO_ROOT, "docs", "data", "compute",
                             "sacct_tillicum_2026-09-21.txt")
KLONE_DUMP_SA131 = os.path.join(REPO_ROOT, "docs", "data", "compute",
                                "sacct_klone_2026-09-24_sa131.txt")
KLONE_DUMP_CTX = os.path.join(REPO_ROOT, "docs", "data", "compute", "sacct_klone_2026-09-24.txt")
KLONE_DUMP_CTX2 = os.path.join(REPO_ROOT, "docs", "data", "compute", "sacct_klone_2026-09-26.txt")
KLONE_DUMP_MV48 = os.path.join(REPO_ROOT, "docs", "data", "compute",
                               "sacct_klone_2026-09-27_mv48.txt")
KLONE_DUMP_C35 = os.path.join(REPO_ROOT, "docs", "data", "compute",
                              "sacct_klone_2026-09-27_cascade35.txt")
KLONE_DUMP_DA3 = os.path.join(REPO_ROOT, "docs", "data", "compute",
                              "sacct_klone_2026-09-27_da3_101.txt")
KLONE_DUMP_AUG82 = os.path.join(REPO_ROOT, "docs", "data", "compute",
                                "sacct_klone_2026-10-03_aug82.txt")
KLONE_DUMP_JUNEAU = os.path.join(REPO_ROOT, "docs", "data", "compute",
                                 "sacct_klone_2026-10-19_juneau254.txt")
KLONE_DUMP_V258 = os.path.join(REPO_ROOT, "docs", "data", "compute",
                               "sacct_klone_2026-10-22_validator258.txt")
KLONE_DUMP_V258_4096 = os.path.join(REPO_ROOT, "docs", "data", "compute",
                                    "sacct_klone_2026-10-22_validator258_4096.txt")
KLONE_DUMP_RESTAGE = os.path.join(REPO_ROOT, "docs", "data", "compute",
                                  "sacct_klone_2026-10-21_restage263.txt")
KLONE_DUMP_CONTROL = os.path.join(REPO_ROOT, "docs", "data", "compute",
                                  "sacct_klone_2026-10-22_control263.txt")
KLONE_DUMP_CW274 = os.path.join(REPO_ROOT, "docs", "data", "compute",
                                "sacct_klone_2026-11-24_crosswalk274.txt")
KLONE_DUMP_CW285 = os.path.join(REPO_ROOT, "docs", "data", "compute",
                                "sacct_klone_2026-11-25_cw285.txt")
KLONE_DUMP_D107 = os.path.join(REPO_ROOT, "docs", "data", "compute",
                               "sacct_klone_2026-12-13_dinov3_107.txt")
HYAKUSAGE_REPORT = os.path.join(REPO_ROOT, "docs", "data", "compute",
                                "hyakusage_tillicum_2026-09-21.txt")


def _hyakusage_figures():
    """The billing figures as `hyakusage` printed them, parsed from the committed report
    (which carries ANSI colour escapes and box-drawing characters; only these lines matter):

        Current Billing Cycle TOTAL Usage: 600.68 GPU hours, $540.61
        TOTAL Active Credits: $23.35
        | Usage User Breakdown (2026-08-26 to 2026-09-21) |
        | jfroehli | 30 | $540.61 |
    """
    import re
    with open(HYAKUSAGE_REPORT, encoding="utf-8") as fh:
        text = re.sub(r"\x1b\[[0-9;]*m", "", fh.read())
    usage = re.search(r"TOTAL Usage: ([\d.]+) GPU hours, \$([\d.]+)", text)
    credit = re.search(r"TOTAL Active Credits: \$([\d.]+)", text)
    window = re.search(r"Usage User Breakdown \((\d{4}-\d{2}-\d{2}) to (\d{4}-\d{2}-\d{2})\)", text)
    user = re.search(r"jfroehli\s*\S\s*(\d+)\s*\S\s*\$([\d.]+)", text)
    return {"gpu_hours": float(usage.group(1)), "usd": float(usage.group(2)),
            "credit": float(credit.group(1)), "cycle_start": window.group(1),
            "cycle_end": window.group(2), "jobs": int(user.group(1)),
            "user_usd": float(user.group(2))}


def _line(job_id, name, cluster, part, qos, state, start, end, elapsed, tres,
          nodes=1, exit_code="0:0", submit="2026-07-31T00:00:00"):
    return "|".join([job_id, name, cluster, part, qos, state, submit, start, end,
                     str(elapsed), tres, str(nodes), exit_code])


# 4.67 GPU-hours on one H200 at `normal` = the $4.20 data-prep job in docs/tillicum.md.
PREP = _line("198910", "yolo_data_prep", "tillicum", "", "normal", "COMPLETED",
             "2026-07-31T01:00:00", "2026-07-31T05:40:12", 16812,
             "billing=8,cpu=8,gres/gpu=1,mem=200G,node=1")
# The 2-minute smoke job on `debug`, which Slurm bills at UsageFactor 0.
SMOKE = _line("198638", "tillicum_smoke", "tillicum", "", "debug", "COMPLETED",
              "2026-07-31T00:10:00", "2026-07-31T00:12:00", 120,
              "billing=8,cpu=8,gres/gpu=1,mem=100G,node=1")


def test_gpu_hours_and_dollars_match_the_documented_tillicum_job():
    """docs/tillicum.md: 'It cost $4.20 — 4.67 GPU-hours at normal QoS.'"""
    rec, = parse_sacct(PREP)
    assert rec["gpus"] == 1
    assert rec["gpu_hours"] == pytest.approx(4.67, abs=0.005)
    assert rec["est_cost_usd"] == pytest.approx(4.20, abs=0.005)
    assert rec["cluster"] == "tillicum" and rec["qos"] == "normal"


def test_the_debug_qos_is_priced_at_slurms_usage_factor_not_wall_clock():
    """`debug` is UsageFactor 0.0 in `sacctmgr show qos`. hyakusage disagrees and
    charged this job $0.03; that conflict is unresolved and recorded in
    pricing.py's note, so a reader is never handed a bare 'free' with no source."""
    rec, = parse_sacct(SMOKE)
    assert rec["est_cost_usd"] == 0.0
    # The row carries the rate it was priced at and when that was checked; the
    # caveat itself lives in the versioned table, not repeated in every row.
    assert rec["rate_usd_per_gpu_hour"] == 0.90 and rec["rate_as_of"] == "2026-07-30"
    from pricing import compute_price_for
    assert "hyakusage" in compute_price_for("tillicum")["note"]


def test_gpu_hours_multiply_by_gpu_count():
    """Tillicum's unit is elapsed x N GPUs — an idle GPU in a 2-GPU job bills
    exactly like a busy one, which is the whole 2-GPU trap in docs/tillicum.md."""
    two = _line("1", "two_gpu", "tillicum", "", "normal", "COMPLETED",
                "2026-08-01T00:00:00", "2026-08-01T01:00:00", 3600,
                "billing=16,cpu=16,gres/gpu=2,mem=400G,node=1")
    rec, = parse_sacct(two)
    assert rec["gpu_hours"] == 2.0 and rec["est_cost_usd"] == pytest.approx(1.80)


def test_typed_and_generic_gpu_tres_are_not_double_counted():
    """Slurm reports the same GPUs twice, generically and by type. Summing both
    would double every GPU-hour in the ledger."""
    assert gpus_from_tres("cpu=8,gres/gpu=2,gres/gpu:a40=2,mem=200G") == (2, "a40")
    assert gpus_from_tres("cpu=8,gres/gpu:l40s=4,mem=200G") == (4, "l40s")
    assert gpus_from_tres("cpu=8,mem=200G") == (0, None)
    assert gpus_from_tres(None) == (0, None)
    assert gpus_from_tres("cpu=8,gres/gpu:a40=1,gres/gpu:l40s=1") == (2, "a40,l40s")


def test_a_cpu_only_klone_job_is_free_but_still_recorded():
    """klone is free at the point of use; the GPU-hours are still a real cost of
    the science and the #51 baseline's 496.5 of them belong in the paper."""
    rec, = parse_sacct(_line("42", "prep", "klone", "ckpt-all", "ckpt", "COMPLETED",
                             "2026-07-24T00:00:00", "2026-07-24T02:00:00", 7200,
                             "cpu=12,mem=100G,node=1"))
    assert rec["gpus"] == 0 and rec["gpu_hours"] == 0.0
    assert rec["est_cost_usd"] == 0.0  # priced at zero, not unpriced


def test_an_unpriced_cluster_is_visibly_unpriced_not_silently_free():
    rec, = parse_sacct(_line("7", "j", "somewhere_else", "gpu", "normal", "COMPLETED",
                             "2026-08-01T00:00:00", "2026-08-01T01:00:00", 3600,
                             "gres/gpu=1"))
    assert rec["est_cost_usd"] is None and rec["rate_usd_per_gpu_hour"] is None
    assert summarize([rec])["somewhere_else"]["unpriced"] == 1


def test_overriding_the_cluster_name_says_so(capsys):
    """A dump can legitimately span clusters, and restamping one silently would
    price its jobs at the wrong rate and attribute its GPU-hours to the wrong
    machine. Nothing downstream can detect that, so it has to be loud here."""
    rows = parse_sacct(PREP, cluster="klone")
    assert rows[0]["cluster"] == "klone" and rows[0]["rate_usd_per_gpu_hour"] == 0.0
    out = capsys.readouterr().out
    assert "WARNING" in out and "tillicum" in out
    # ...and no warning when the override agrees with sacct.
    parse_sacct(PREP, cluster="tillicum")
    assert "WARNING" not in capsys.readouterr().out


def test_lines_that_are_not_job_records_are_skipped_but_counted(capsys):
    """A dropped line used to leave no trace. A job name with the delimiter in it
    is a whole record gone from every total, so the parser says how many it
    dropped and shows the first."""
    text = "\n".join(["", "sacct: warning: something", "a|b|c", PREP])
    assert len(parse_sacct(text)) == 1
    out = capsys.readouterr().out
    assert "WARNING: 2 non-blank line(s)" in out and "sacct: warning: something" in out
    piped = _line("9", "yolo|baseline", "klone", "ckpt-all", "ckpt", "COMPLETED",
                  "2026-08-01T00:00:00", "2026-08-01T01:00:00", 3600, "gres/gpu=1")
    assert parse_sacct(piped) == []
    assert "1 non-blank line(s)" in capsys.readouterr().out
    parse_sacct(PREP)
    assert "WARNING" not in capsys.readouterr().out


def test_requeued_incarnations_are_separate_rows_not_one():
    """klone's ckpt partition preempts and requeues: the paper's Stage 2 run was 15
    preemptions. sacct -D reports each incarnation under the SAME job id, so keying
    on the id alone would throw away all but the last one's compute."""
    a = _line("999", "train", "klone", "ckpt-all", "ckpt", "PREEMPTED",
              "2026-08-01T00:00:00", "2026-08-01T03:00:00", 10800, "gres/gpu=4")
    b = _line("999", "train", "klone", "ckpt-all", "ckpt", "COMPLETED",
              "2026-08-01T04:00:00", "2026-08-01T09:00:00", 18000, "gres/gpu=4")
    rows = parse_sacct(a + "\n" + b)
    assert len({row_key(r) for r in rows}) == 2
    assert summarize(rows)["klone"]["gpu_hours"] == pytest.approx(32.0)


def test_appending_twice_does_not_double_count():
    """Someone will run this again next week. It has to add what is new and
    nothing else, or the ledger inflates every time anyone checks it."""
    rows = parse_sacct(PREP + "\n" + SMOKE)
    assert len(new_rows(rows, [])) == 2
    assert new_rows(rows, rows) == []


def test_a_job_recorded_while_running_is_re_recorded_once_it_finishes():
    """Its elapsed time was still growing when we first saw it, so the first row
    understates the cost. Readers take the last row per key."""
    running = parse_sacct(_line("500", "train", "tillicum", "", "normal", "RUNNING",
                                "2026-08-01T00:00:00", "Unknown", 3600, "gres/gpu=1"))
    done = parse_sacct(_line("500", "train", "tillicum", "", "normal", "COMPLETED",
                             "2026-08-01T00:00:00", "2026-08-01T05:00:00", 18000,
                             "gres/gpu=1"))
    assert len(new_rows(done, running)) == 1
    assert new_rows(done, done) == []          # ...but only once


def test_a_re_recorded_job_is_counted_once_not_twice(capsys):
    """The other half of re-appending: the ledger then holds both the RUNNING row
    and the finished one, and totalling every row bills the job for both. 5.0
    GPU-hours, not 6.0."""
    running = parse_sacct(_line("500", "train", "tillicum", "", "normal", "RUNNING",
                                "2026-08-01T00:00:00", "Unknown", 3600, "gres/gpu=1"))
    done = parse_sacct(_line("500", "train", "tillicum", "", "normal", "COMPLETED",
                             "2026-08-01T00:00:00", "2026-08-01T05:00:00", 18000,
                             "gres/gpu=1"))
    ledger_rows = running + new_rows(done, running)
    assert len(ledger_rows) == 2
    assert [r["state"] for r in latest_rows(ledger_rows)] == ["COMPLETED"]
    agg = summarize(ledger_rows)["tillicum"]
    assert agg["jobs"] == 1
    assert agg["gpu_hours"] == pytest.approx(5.0)
    assert agg["usd"] == pytest.approx(4.50)
    print_by_name(ledger_rows)
    assert "5.0" in capsys.readouterr().out


def test_terminal_states_include_the_ones_with_a_suffix():
    assert is_terminal("CANCELLED by 12345") and is_terminal("COMPLETED")
    assert is_terminal("PREEMPTED") and not is_terminal("RUNNING")
    assert not is_terminal("PENDING") and not is_terminal("")
    # A requeued incarnation is finished: it has an End time and its elapsed will
    # not grow, and the next incarnation carries a different start.
    assert is_terminal("REQUEUED")


def test_the_sacct_command_asks_for_duplicates_and_the_pinned_columns():
    """-D is not optional: without it Slurm reports only the last incarnation of a
    requeued job, and most of a preempted run's compute silently disappears."""
    cmd = sacct_command("jfroehli", "2026-07-01")
    assert "-D" in cmd and "-X" in cmd and "-P" in cmd
    assert "--format=" + ",".join(SACCT_FIELDS) in cmd
    # The parser indexes by position, so the two lists must stay in step.
    assert len(COLUMNS) == len(SACCT_FIELDS)


def _run_main(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["slurm_usage.py", *argv])
    return slurm_usage.main()


def test_a_dump_must_name_the_account_it_came_from(tmp_path, monkeypatch, capsys):
    """The committed klone dump is jfroehli's. Parsed on a laptop whose login is
    jonf, the old default stamped every row -- and the printed regeneration
    command -- with jonf. Nothing in a dump says whose it is, so the caller has to."""
    dump = tmp_path / "sacct.txt"
    dump.write_text(PREP + "\n", encoding="utf-8")
    monkeypatch.setenv("USER", "jonf")
    monkeypatch.setenv("USERNAME", "jonf")
    with pytest.raises(SystemExit) as exc:
        _run_main(monkeypatch, "--from-file", str(dump), "--dry-run")
    assert exc.value.code == 2
    assert "--user is required with --from-file" in capsys.readouterr().err
    # With the account named, the rows carry it and not the local login.
    out = tmp_path / "compute_log.jsonl"
    assert _run_main(monkeypatch, "--from-file", str(dump), "--user", "jfroehli",
                     "--out", str(out)) == 0
    assert [r["user"] for r in ledger.read_rows(str(out))] == ["jfroehli"]


def test_print_command_never_substitutes_the_local_login(monkeypatch, capsys):
    """The printed command is run ON the cluster, where sacct defaults to the
    caller; -u <laptop login> there is the wrong account or no account."""
    monkeypatch.setenv("USER", "jonf")
    monkeypatch.setenv("USERNAME", "jonf")
    assert _run_main(monkeypatch, "--print-command") == 0
    printed = capsys.readouterr().out
    assert "jonf" not in printed and " -u " not in printed
    assert _run_main(monkeypatch, "--print-command", "--user", "jfroehli") == 0
    assert " -u jfroehli " in capsys.readouterr().out


def test_no_user_means_sacct_default_not_a_none_in_argv():
    """With $USER unset and no --user, the live path used to put None in the argv
    list and die inside subprocess.run with a TypeError nothing caught."""
    cmd = sacct_command(None, "2026-07-01")
    assert "-u" not in cmd and all(isinstance(a, str) for a in cmd)
    assert "-D" in cmd


def test_the_ledger_round_trips_through_the_shared_writer(tmp_path):
    log = tmp_path / "compute_log.jsonl"
    ledger.append_rows(str(log), parse_sacct(PREP + "\n" + SMOKE))
    assert log.read_bytes().count(b"\r\n") == 0        # LF, on Windows too
    back = ledger.read_rows(str(log))
    assert [r["job_id"] for r in back] == ["198910", "198638"]
    # Both ledgers name the duration the same, so one reader can total them.
    rows, usd, hours, recovered = ledger.ledger_totals(str(log))
    assert rows == 2 and usd == pytest.approx(4.20, abs=0.005)
    assert hours == pytest.approx((16812 + 120) / 3600.0)
    assert recovered == 0        # sacct rows are measured, never reconstructed


def test_the_shared_reader_counts_a_re_recorded_job_once(tmp_path):
    """The other half of 'one reader can total both ledgers': the compute ledger
    holds a RUNNING row and its finished replacement for any job that spanned two
    pulls, and ledger_totals used to add them -- 6.0 h and $5.40 for a 5.0 h job.
    The moment a second pull landed, the number compare.py prints after every leg
    would have been wrong for every job that was in flight at the first one."""
    running = parse_sacct(_line("500", "train", "tillicum", "", "normal", "RUNNING",
                                "2026-08-01T00:00:00", "Unknown", 3600, "gres/gpu=1"))
    done = parse_sacct(_line("500", "train", "tillicum", "", "normal", "COMPLETED",
                             "2026-08-01T00:00:00", "2026-08-01T05:00:00", 18000,
                             "gres/gpu=1"))
    log = tmp_path / "compute_log.jsonl"
    ledger.append_rows(str(log), running)
    ledger.append_rows(str(log), new_rows(done, running))
    assert len(ledger.read_rows(str(log))) == 2          # both rows are on disk...
    rows, usd, hours, _ = ledger.ledger_totals(str(log))
    assert rows == 1                                     # ...one job is counted
    assert hours == pytest.approx(5.0) and usd == pytest.approx(4.50)


def test_api_rows_are_never_collapsed_by_the_shared_reader(tmp_path):
    """usage_log.jsonl rows carry no job_id: two legs on the same bundle with the
    same model are two spends, and nothing about them is a re-record."""
    leg = {"ts": "2026-08-18T14:54:02+00:00", "bundle": "annapolis",
           "model_id": "claude-sonnet-5", "est_cost_usd": 1.5, "elapsed_s": 1800}
    log = tmp_path / "usage_log.jsonl"
    ledger.append_rows(str(log), [leg, dict(leg)])
    rows, usd, hours, _ = ledger.ledger_totals(str(log))
    assert rows == 2 and usd == pytest.approx(3.0) and hours == pytest.approx(1.0)
    assert ledger.latest_rows([leg, dict(leg)]) == [leg, leg]


def test_a_pending_row_is_not_a_job_allocation():
    """A PENDING record has no start and no elapsed, and its key (cluster, id,
    Unknown) is never superseded once the job starts under a real start -- so it
    would sit in the ledger for good as a zero-hour job. The 2026-08-19 klone pull
    had one (38640313, the #135 cosine rung, then 6 h into a requeue wait)."""
    pending = _line("38640313", "rampnet_cosine_rung_135", "klone", "ckpt-all",
                    "ckpt-gpu", "PENDING", "Unknown", "Unknown", 0, "gres/gpu=8")
    started = _line("38640313", "rampnet_cosine_rung_135", "klone", "ckpt-all",
                    "ckpt-gpu", "RUNNING", "2026-08-20T01:00:00", "Unknown", 3600,
                    "gres/gpu=8")
    assert parse_sacct(pending) == []
    assert len(parse_sacct(pending + "\n" + started)) == 1
    # A job cancelled before it ever started is terminal: a final, zero-hour
    # record with a stable key, and it stays.
    never_ran = _line("7", "j", "klone", "ckpt-all", "ckpt", "CANCELLED by 1",
                      "None", "2026-08-01T00:00:00", 0, "gres/gpu=1")
    assert parse_sacct(never_ran)[0]["gpu_hours"] == 0.0


def test_the_committed_ledger_is_exactly_what_the_committed_dump_parses_to():
    """docs/compute_cost.md's numbers are claimed re-derivable from a clean clone.
    That is only true if the ledger is the dump's parse and nothing else: same
    rows, same order, differing only in the recorded_at stamp."""
    # Ten dumps, appended in this order: klone on 2026-08-19; Tillicum on 2026-09-21; two
    # klone pulls by job id on 2026-09-24, the three jobs of the #131 Phase 1 replication
    # (#185, merged first) and the five of the #86 context experiment (docs/context_fov_86.md);
    # the klone pull of 2026-09-26, the #86 resolution and seed arms (#187); and three klone
    # pulls on 2026-09-27, the ten jobs of the #48 pass-2 offload (#200), the #35 cascade
    # transfer job and the three #101 DA3 calibration jobs; then the klone pull of 2026-10-03,
    # the 43 allocations of the #82 augmentation fine-tune screen; then the klone pull of
    # 2026-10-19, the eleven jobs of the #254 Juneau GPU run; then the klone pull of
    # 2026-10-21, the two CPU-only #263 dataset re-stage jobs (three incarnations, 0 GPU-h);
    # then the klone pull of 2026-10-22, the #263 control arm (six training jobs, three of them
    # failed on a bad node, and five scoring jobs); then the klone pulls of 2026-10-22, the #258
    # validator scoring job and its richmond 4096 resolution control (appended after #263's
    # rows when main was merged into the #258 branch); then the klone pull of 2026-11-24, the 62
    # records of the #274 crosswalk detector (s1 to s5, run 2026-11-04 to 2026-11-09); then the
    # klone pull of 2026-11-25, the 71 records of the #285 crosswalk_s6 study (run 2026-11-13).
    # klone pull of 2026-12-13, the 49 records of the #107 DINOv3 backbone arm.
    parsed, stamps = [], []
    for dump, cluster, stamp in ((KLONE_DUMP, "klone", "2026-08-19T"),
                                 (TILLICUM_DUMP, "tillicum", "2026-09-21T"),
                                 (KLONE_DUMP_SA131, "klone", "2026-09-24T"),
                                 (KLONE_DUMP_CTX, "klone", "2026-09-24T"),
                                 (KLONE_DUMP_CTX2, "klone", "2026-09-26T"),
                                 (KLONE_DUMP_MV48, "klone", "2026-09-27T"),
                                 (KLONE_DUMP_C35, "klone", "2026-09-27T"),
                                 (KLONE_DUMP_DA3, "klone", "2026-09-27T"),
                                 (KLONE_DUMP_AUG82, "klone", "2026-10-03T"),
                                 (KLONE_DUMP_JUNEAU, "klone", "2026-10-19T"),
                                 (KLONE_DUMP_RESTAGE, "klone", "2026-10-21T"),
                                 (KLONE_DUMP_CONTROL, "klone", "2026-10-22T"),
                                 (KLONE_DUMP_V258, "klone", "2026-10-22T"),
                                 (KLONE_DUMP_V258_4096, "klone", "2026-10-22T"),
                                 (KLONE_DUMP_CW274, "klone", "2026-11-25T"),  # 2026-11-24 Pacific
                                 (KLONE_DUMP_CW285, "klone", "2026-11-25T"),
                                 (KLONE_DUMP_D107, "klone", "2026-12-14T")):   # 2026-12-13 Pacific
        with open(dump, encoding="utf-8") as fh:
            rows = parse_sacct(fh.read(), cluster=cluster, user="jfroehli")
        parsed += rows
        stamps += [stamp] * len(rows)
    committed = ledger.read_rows(os.path.join(REPO_ROOT, "analysis_out",
                                              "compute_log.jsonl"))
    assert len(committed) == len(parsed) == (3990 + 38 + 3 + 5 + 5 + 10 + 1 + 3 + 43 + 11 + 3
                                             + 11 + 1 + 1 + 62 + 71 + 49)
    # The #107 backbone arm (docs/compute_cost.md, klone 2026-12-13): 49 records, 210.82
    # GPU-hours, all free; four training records (194.21 GPU-h, seed 42 requeued once).
    d107 = [r for r in committed if r["cluster"] == "klone" and r["recorded_at"].startswith("2026-12-14T")]
    assert len(d107) == 49 and all(r["est_cost_usd"] == 0.0 for r in d107)
    assert round(sum(r["gpu_hours"] for r in d107), 2) == 210.82
    d_train = [r for r in d107 if r["gpus"] >= 4]
    assert [r["state"] for r in d_train] == ["REQUEUED", "COMPLETED", "COMPLETED", "COMPLETED"]
    assert round(sum(r["gpu_hours"] for r in d_train), 2) == 194.21
    # The #263 control arm (docs/control_arm_263.md, klone 2026-10-22): 34.20 GPU-hours of
    # training (3.48 of it the three runs that failed on g3110) and 3.10 of scoring, all free.
    # Selected by job name: the #258 rows below were pulled the same day.
    ctl = [r for r in committed if r["cluster"] == "klone"
           and r["recorded_at"].startswith("2026-10-22T")
           and r["job_name"] in ("rampnet_ctrl263", "control263_score")]
    assert len(ctl) == 11 and all(r["est_cost_usd"] == 0.0 for r in ctl)
    train = [r for r in ctl if r["job_name"] == "rampnet_ctrl263"]
    assert len(train) == 6 and [r["state"] for r in train].count("FAILED") == 3
    assert round(sum(r["gpu_hours"] for r in train), 2) == 34.20
    assert round(sum(r["gpu_hours"] for r in train if r["state"] == "FAILED"), 2) == 3.48
    assert round(sum(r["gpu_hours"] for r in ctl if r["job_name"] == "control263_score"), 2) == 3.10
    # The #274 crosswalk detector (docs/compute_cost.md, klone 2026-11-24): 62 records, 84.09
    # GPU-hours, all on ckpt-all and free; 20 four-GPU training records (77.22 GPU-h, s5 seed 1
    # preempted twice) and 42 one-GPU inference jobs (6.87 GPU-h). Selected by job name.
    cw = [r for r in committed if r["cluster"] == "klone"
          and r["job_name"].startswith(("cw274", "crosswalk274"))]
    assert len(cw) == 62 and all(r["est_cost_usd"] == 0.0 for r in cw)
    assert round(sum(r["gpu_hours"] for r in cw), 2) == 84.09
    cw_train = [r for r in cw if r["gpus"] == 4]
    assert len(cw_train) == 20 and round(sum(r["gpu_hours"] for r in cw_train), 2) == 77.22
    assert [r["state"] for r in cw if r["job_id"] == "43086644"] == ["PREEMPTED", "PREEMPTED", "COMPLETED"]
    # The #285 crosswalk_s6 study (docs/compute_cost.md, klone 2026-11-25): 71 records, 65.39
    # GPU-hours, all on ckpt-all and free. 14 four-GPU training records (60.55 GPU-h; 18.30 of it
    # the six runs that failed on the scrubbed quota error and were rerun), 10 calibration jobs
    # (0.48) and 47 inference jobs (4.36). Selected by job name.
    # math.fsum, not sum: the s6 inference total is 4.355 exactly, a rounding tie that Python 3.12's
    # compensated sum() rounds to 4.36 and 3.10's naive sum() to 4.35.
    import math
    c6 = [r for r in committed if r["cluster"] == "klone" and r["job_name"].startswith("cw285_")]
    assert len(c6) == 71 and all(r["est_cost_usd"] == 0.0 for r in c6)
    assert round(math.fsum(r["gpu_hours"] for r in c6), 2) == 65.39
    c6_train = [r for r in c6 if r["gpus"] == 4]
    assert len(c6_train) == 14 and round(math.fsum(r["gpu_hours"] for r in c6_train), 2) == 60.55
    assert round(math.fsum(r["gpu_hours"] for r in c6_train if r["state"] == "FAILED"), 2) == 18.30
    assert round(math.fsum(r["gpu_hours"] for r in c6 if r["job_name"].startswith("cw285_cal_")), 2) == 0.48
    assert round(math.fsum(r["gpu_hours"] for r in c6 if r["job_name"].startswith("cw285_inf_")), 2) == 4.36
    assert round(math.fsum(r["gpu_hours"] for r in c6 if r["gpus"] == 1), 2) == 4.83
    # The #258 validator scoring job and its richmond 4096 control (docs/verifier_258.md,
    # klone 2026-10-22): one row each, both free.
    v258 = [r for r in committed if r["job_id"] in ("42152480", "42153716")]
    assert [r["job_name"] for r in v258] == ["validator_258", "validator_258_4096"]
    assert all(r["est_cost_usd"] == 0.0 for r in v258)
    # The #254 Juneau run (docs/compute_cost.md, klone 2026-10-19): 11 records, 2.75 GPU-hours,
    # all free; five cancelled before starting.
    jun = [r for r in committed if r["cluster"] == "klone"
           and r["recorded_at"].startswith("2026-10-19T")]
    assert len(jun) == 11 and all(r["est_cost_usd"] == 0.0 for r in jun)
    assert round(sum(r["gpu_hours"] for r in jun), 2) == 2.75
    # The #263 re-stage (docs/restage_263.md, klone 2026-10-21): three CPU-only incarnations,
    # 0 GPU-hours, 6.89 wall-hours, all free.
    rst = [r for r in committed if r["cluster"] == "klone"
           and r["job_name"].startswith("rampnet_restage")
           and r["recorded_at"].startswith("2026-10-21T")]
    assert len(rst) == 3 and all(r["gpus"] == 0 and r["est_cost_usd"] == 0.0 for r in rst)
    assert round(sum(r["elapsed_s"] for r in rst) / 3600, 2) == 6.89
    # The #82 screen (docs/compute_cost.md, klone 2026-10-03): 108.66 GPU-hours, all free.
    aug = [r for r in committed if r["cluster"] == "klone"
           and r["job_name"].startswith("aug82")]
    assert len(aug) == 43 and all(r["est_cost_usd"] == 0.0 for r in aug)
    assert round(sum(r["gpu_hours"] for r in aug), 2) == 108.66
    for have, want, stamp in zip(committed, parsed, stamps):
        have = dict(have)
        assert have.pop("recorded_at").startswith(stamp)
        assert have == want
    # The #35 cascade transfer run (docs/cascade_cost_35.md, Transfer): one L40S job on the
    # lab's allocation, COMPLETED, free, 1,780 s.
    c35 = [r for r in committed if r["cluster"] == "klone" and r["job_id"] == "40774146"]
    assert [r["job_name"] for r in c35] == ["cascade35_transfer"]
    assert c35[0]["state"] == "COMPLETED" and c35[0]["est_cost_usd"] == 0.0
    assert c35[0]["gpus"] == 1 and round(c35[0]["gpu_hours"], 3) == 0.494
    # The context experiment: four L40S arms on the lab's allocation plus a CPU-only env
    # build on ckpt, all COMPLETED, so free. 16.54 GPU-hours; the doc's per-arm table reads
    # these rows. Selected by job id, not by position: another PR appending its own dump
    # after the 2026-09-21 snapshot (#185 did, first) must not shift these rows out from under
    # the check.
    ctx = [r for r in committed if r["cluster"] == "klone"
           and r["job_id"] in {"40485927", "40486691", "40486692", "40486693", "40486694"}]
    assert [r["job_name"] for r in ctx] == ["tagger_env_build", "ctx_viewport", "ctx_fov25",
                                            "ctx_fov50", "ctx_fov90"]
    assert all(r["state"] == "COMPLETED" and r["est_cost_usd"] == 0.0 for r in ctx)
    assert [r["gpus"] for r in ctx] == [0, 1, 1, 1, 1]
    assert round(sum(r["gpu_hours"] for r in ctx), 2) == 16.54
    # The context experiment's second pull (2026-09-26, PR #187): the CPU downsample on ckpt,
    # the two resolution arms and the seed-87 pair, all on the lab's L40S allocation, all
    # COMPLETED, free. 13.61 GPU-hours; docs/context_fov_86.md section 5 reads these rows.
    ctx2 = [r for r in committed if r["cluster"] == "klone"
            and r["job_id"] in {"40599892", "40599914", "40599915", "40599943", "40599944"}]
    assert [r["job_name"] for r in ctx2] == ["ctx_downsample", "ctx_fov25px57", "ctx_fov25px122",
                                             "ctx_fov25_s87", "ctx_fov90_s87"]
    assert all(r["state"] == "COMPLETED" and r["est_cost_usd"] == 0.0 for r in ctx2)
    assert [r["gpus"] for r in ctx2] == [0, 1, 1, 1, 1]
    assert round(sum(r["gpu_hours"] for r in ctx2), 2) == 13.61
    # The #131 replication: a CPU unpack on ckpt plus the same GPU job twice, once on the
    # lab's L40S allocation and once as a ckpt copy, both COMPLETED, free. 0.22 GPU-hours.
    # Selected by job id, not by position: another PR appending its own dump after the
    # 2026-09-21 snapshot (#180 does) must not shift these rows out from under the check.
    sa131 = [r for r in committed if r["cluster"] == "klone"
             and r["job_id"] in {"40546626", "40546727", "40549843"}]
    assert [r["job_name"] for r in sa131] == ["sa131_unpack", "sa131_phase1", "sa131_phase1"]
    assert all(r["state"] == "COMPLETED" and r["est_cost_usd"] == 0.0 for r in sa131)
    assert [r["gpus"] for r in sa131] == [0, 1, 1]
    assert round(sum(r["gpu_hours"] for r in sa131), 2) == 0.22
    # ...and the headline figures in the doc, from the ledger before that pull (the
    # 2026-08-19 snapshot the doc's opening line describes).
    snapshot = committed[:3990 + 38]
    agg = summarize(snapshot)["klone"]
    assert agg["jobs"] == 3990 and round(agg["gpu_hours"], 1) == 2684.4
    assert agg["usd"] == 0.0 and agg["unpriced"] == 0
    base = [r for r in snapshot
            if r["cluster"] == "klone" and r["job_name"] == "yolo_curb_ramp_train"]
    assert len(base) == 3857 and round(sum(r["gpu_hours"] for r in base), 1) == 2046.9
    assert len({r["job_id"] for r in base}) == 27
    assert sum(r["state"].startswith("PREEMPTED") for r in snapshot) == 3780
    assert sum(r["state"] == "REQUEUED" for r in snapshot) == 59
    running = [r for r in snapshot if r["state"] == "RUNNING"]
    assert len(running) == 3 and round(sum(r["gpu_hours"] for r in running), 1) == 158.0
    # Tillicum: the only billed compute. The rows that ended in the current billing
    # cycle must sum to what `hyakusage` billed for that cycle, to the cent -- read from
    # the committed report, not from a transcription of it.
    till = summarize(committed)["tillicum"]
    assert till["jobs"] == 38 and round(till["gpu_hours"], 2) == 674.74
    assert round(till["usd"], 2) == 607.24 and till["unpriced"] == 0
    bill = _hyakusage_figures()
    cycle = [r for r in committed if r["cluster"] == "tillicum"
             and r["end"] >= bill["cycle_start"]]
    assert len(cycle) == bill["jobs"] == 30
    assert round(sum(r["gpu_hours"] for r in cycle), 2) == bill["gpu_hours"] == 600.68
    assert round(sum(r["est_cost_usd"] for r in cycle), 2) == bill["usd"] == 540.61
    # The rows before that cycle were drawn from the $90 demo credit. This ledger prices
    # the `debug` smoke job at Slurm's UsageFactor 0 while hyakusage charged it $0.03, so
    # the credit arithmetic closes only once that one job is added back (compute_cost.md).
    earlier = [r for r in committed if r["cluster"] == "tillicum"
               and r["end"] < bill["cycle_start"]]
    assert len(earlier) == 8
    debug_hours = sum(r["gpu_hours"] for r in earlier if r["qos"] == "debug")
    ledger_usd = sum(r["est_cost_usd"] for r in earlier)
    assert round(ledger_usd, 2) == 66.62
    assert round(90.00 - ledger_usd - round(debug_hours * 0.90, 2), 2) == bill["credit"] == 23.35
    # Nothing on Tillicum was preempted or requeued: every allocation ran to its wall
    # or completed, which is the property the cluster is paid for.
    assert all(r["state"] in ("COMPLETED", "TIMEOUT", "FAILED")
               for r in committed if r["cluster"] == "tillicum")


def test_from_file_prints_the_dump_hash_and_the_doc_pins_the_committed_one(
        monkeypatch, capsys):
    """The ledger cannot be byte-compared on regeneration (recorded_at), so the
    dump is the artifact that can be, and its hash has to be both printed and
    written down. docs/compute_cost.md carries the committed dump's."""
    import hashlib
    import re
    with open(KLONE_DUMP, "rb") as fh:
        raw = fh.read()
    digest = hashlib.sha256(raw).hexdigest()
    assert _run_main(monkeypatch, "--from-file", KLONE_DUMP, "--user", "jfroehli",
                     "--cluster", "klone", "--dry-run") == 0
    out = capsys.readouterr().out
    assert f"sha256 {digest}" in out and f"({len(raw):,} bytes)" in out
    with open(os.path.join(REPO_ROOT, "docs", "compute_cost.md"), encoding="utf-8") as fh:
        doc = fh.read()
    pinned = re.search(r"sha256\s+`([0-9a-f]{64})`", doc).group(1)
    assert pinned == digest
    assert f"({len(raw):,} bytes" in doc
    # The Tillicum dump is pinned the same way, further down the same doc.
    with open(TILLICUM_DUMP, "rb") as fh:
        raw_t = fh.read()
    digest_t = hashlib.sha256(raw_t).hexdigest()
    assert digest_t in re.findall(r"sha256\s+`([0-9a-f]{64})`", doc)
    assert f"({len(raw_t):,} bytes" in doc
    # ...and the 2026-09-24 klone pull for the #131 replication.
    with open(KLONE_DUMP_SA131, "rb") as fh:
        raw_s = fh.read()
    assert hashlib.sha256(raw_s).hexdigest() in re.findall(r"sha256\s+`([0-9a-f]{64})`", doc)
    assert f"({len(raw_s):,} bytes" in doc
    assert raw_s.count(b"\r\n") == 0
    # ...and the 2026-09-24 klone pull for the context experiment.
    with open(KLONE_DUMP_CTX, "rb") as fh:
        raw_c = fh.read()
    assert hashlib.sha256(raw_c).hexdigest() in re.findall(r"sha256\s+`([0-9a-f]{64})`", doc)
    assert f"({len(raw_c):,} bytes" in doc
    assert raw_c.count(b"\r\n") == 0
    # ...and the 2026-09-26 klone pull for the context experiment's resolution and seed arms.
    with open(KLONE_DUMP_CTX2, "rb") as fh:
        raw_c2 = fh.read()
    assert hashlib.sha256(raw_c2).hexdigest() in re.findall(r"sha256\s+`([0-9a-f]{64})`", doc)
    assert f"({len(raw_c2):,} bytes" in doc
    assert raw_c2.count(b"\r\n") == 0
    # ...and the 2026-09-27 klone pull for the #48 pass-2 offload (setup + three arrays).
    with open(KLONE_DUMP_MV48, "rb") as fh:
        raw_m = fh.read()
    assert hashlib.sha256(raw_m).hexdigest() in re.findall(r"sha256\s+`([0-9a-f]{64})`", doc)
    assert f"({len(raw_m):,} bytes" in doc
    assert raw_m.count(b"\r\n") == 0
    # ...and the 2026-09-27 klone pull for the #35 cascade transfer run.
    with open(KLONE_DUMP_C35, "rb") as fh:
        raw_c35 = fh.read()
    assert hashlib.sha256(raw_c35).hexdigest() in re.findall(r"sha256\s+`([0-9a-f]{64})`", doc)
    assert f"({len(raw_c35):,} bytes" in doc
    assert raw_c35.count(b"\r\n") == 0
    # ...and the 2026-09-27 klone pull for the DA3 calibration (#101).
    with open(KLONE_DUMP_DA3, "rb") as fh:
        raw_d = fh.read()
    assert hashlib.sha256(raw_d).hexdigest() in re.findall(r"sha256\s+`([0-9a-f]{64})`", doc)
    assert f"({len(raw_d):,} bytes" in doc
    assert raw_d.count(b"\r\n") == 0
    # ...and the 2026-10-03 klone pull for the #82 augmentation screen.
    with open(KLONE_DUMP_AUG82, "rb") as fh:
        raw_a = fh.read()
    assert hashlib.sha256(raw_a).hexdigest() in re.findall(r"sha256\s+`([0-9a-f]{64})`", doc)
    assert f"({len(raw_a):,} bytes" in doc
    assert raw_a.count(b"\r\n") == 0
    # ...and the 2026-10-19 klone pull for the Juneau GPU run (#254).
    with open(KLONE_DUMP_JUNEAU, "rb") as fh:
        raw_j = fh.read()
    assert hashlib.sha256(raw_j).hexdigest() in re.findall(r"sha256\s+`([0-9a-f]{64})`", doc)
    assert f"({len(raw_j):,} bytes" in doc
    assert raw_j.count(b"\r\n") == 0
    # ...and the 2026-10-22 klone pull for the #263 control arm.
    with open(KLONE_DUMP_CONTROL, "rb") as fh:
        raw_k = fh.read()
    assert hashlib.sha256(raw_k).hexdigest() in re.findall(r"sha256\s+`([0-9a-f]{64})`", doc)
    assert f"({len(raw_k):,} bytes" in doc
    assert raw_k.count(b"\r\n") == 0
    # ...and the 2026-11-24 klone pull for the #274 crosswalk detector.
    with open(KLONE_DUMP_CW274, "rb") as fh:
        raw_cw = fh.read()
    assert hashlib.sha256(raw_cw).hexdigest() in re.findall(r"sha256\s+`([0-9a-f]{64})`", doc)
    assert f"({len(raw_cw):,} bytes" in doc
    assert raw_cw.count(b"\r\n") == 0
    # ...and the 2026-11-25 klone pull for the #285 crosswalk_s6 study.
    with open(KLONE_DUMP_CW285, "rb") as fh:
        raw_c6 = fh.read()
    assert hashlib.sha256(raw_c6).hexdigest() in re.findall(r"sha256\s+`([0-9a-f]{64})`", doc)
    assert f"({len(raw_c6):,} bytes" in doc
    assert raw_c6.count(b"\r\n") == 0
    # The pin only holds if git never normalises the dump's line endings: a
    # core.autocrlf=true clone checks it out CRLF and the hash above fails for a
    # file that is byte-correct. So .gitattributes must mark it -text (or binary),
    # and the same for the two ledgers append_rows writes LF.
    with open(os.path.join(REPO_ROOT, ".gitattributes"), encoding="utf-8") as fh:
        rules = [ln.split() for ln in fh if ln.strip() and not ln.startswith("#")]
    pinned_patterns = {r[0] for r in rules if "-text" in r[1:] or "binary" in r[1:]}
    assert "docs/data/compute/*" in pinned_patterns
    assert "analysis_out/*.jsonl" in pinned_patterns
    assert raw.count(b"\r\n") == 0          # ...and the dumps on disk are LF
    assert raw_t.count(b"\r\n") == 0
    # The hyakusage report is pinned too: it is the bill the Tillicum rows reconcile to.
    with open(HYAKUSAGE_REPORT, "rb") as fh:
        raw_h = fh.read()
    assert raw_h.count(b"\r\n") == 0
    assert hashlib.sha256(raw_h).hexdigest() in re.findall(r"sha256\s+`([0-9a-f]{64})`", doc)
    assert f"({len(raw_h):,} bytes" in doc


def test_the_compute_ledger_is_re_included_in_gitignore():
    """analysis_out/* is ignored wholesale, so a new committed artifact under it
    needs an explicit re-include or it is silently never committed — which is the
    class of failure this whole issue is about."""
    with open(os.path.join(REPO_ROOT, ".gitignore"), encoding="utf-8") as fh:
        assert "!analysis_out/compute_log.jsonl" in fh.read()


def test_a_snapshot_counts_elapsed_so_far_not_finished_jobs():
    """A figure copied from a live sacct counts a running job's hours up to that
    moment. A by-end running sum counts nothing of it until it ends -- which is how
    the 496.5 check was first done, and why it landed on the wrong instant."""
    from datetime import datetime
    rows = parse_sacct("\n".join([
        # 4 GPUs, started 2 h before the query and ran 3 h more: 8 GPU-h so far.
        _line("1", "train", "klone", "ckpt-all", "ckpt", "PREEMPTED",
              "2026-07-30T05:00:00", "2026-07-30T10:00:00", 18000, "gres/gpu=4"),
        # Ended before the window: sacct -S excludes it entirely.
        _line("2", "train", "klone", "ckpt-all", "ckpt", "COMPLETED",
              "2026-07-20T00:00:00", "2026-07-23T00:00:00", 259200, "gres/gpu=4"),
        # Alive across the window's start: counted in full, as -S does.
        _line("3", "train", "klone", "ckpt-all", "ckpt", "COMPLETED",
              "2026-07-23T23:00:00", "2026-07-24T01:00:00", 7200, "gres/gpu=1"),
        # Not started yet at query time.
        _line("4", "train", "klone", "ckpt-all", "ckpt", "COMPLETED",
              "2026-07-30T08:00:00", "2026-07-30T09:00:00", 3600, "gres/gpu=1"),
        # Another job name: out of scope when one is asked for.
        _line("5", "other", "klone", "ckpt-all", "ckpt", "COMPLETED",
              "2026-07-29T00:00:00", "2026-07-29T01:00:00", 3600, "gres/gpu=1"),
    ]))
    at, since = datetime(2026, 7, 30, 7), datetime(2026, 7, 24)
    assert gpu_hours_as_of(rows, at, since, "train") == (pytest.approx(10.0), 2)
    assert gpu_hours_as_of(rows, at, since) == (pytest.approx(11.0), 3)
    # No -S: the 288 GPU-h job that ended before the window counts too.
    assert gpu_hours_as_of(rows, at, None, "train") == (pytest.approx(298.0), 3)


def test_the_tillicum_496_5_reproduces_from_the_committed_dump_as_a_baseline_snapshot():
    """docs/compute_cost.md: the baseline-only snapshot at 07:00 on 2026-07-30 is
    497.5 GPU-hours (all job names: 553.2; last incarnation per job id: 85.8), and
    the by-end running sum crosses 496.5 only at 11:03 that day. Pinned so the doc's
    numbers cannot drift from the script that produces them."""
    from datetime import datetime
    with open(KLONE_DUMP, encoding="utf-8") as fh:
        rows = parse_sacct(fh.read(), cluster="klone", user="jfroehli")
    at, since = datetime(2026, 7, 30, 7), datetime(2026, 7, 24)
    hours, n = gpu_hours_as_of(rows, at, since, "yolo_curb_ramp_train")
    assert round(hours, 1) == 497.5 and n == 400
    assert round(gpu_hours_as_of(rows, at, since)[0], 1) == 553.2
    # 496.5 itself is passed at about 06:50, before the 07:07 commit that wrote it.
    assert gpu_hours_as_of(rows, datetime(2026, 7, 30, 6, 50), since,
                           "yolo_curb_ramp_train")[0] > 496.5
    assert gpu_hours_as_of(rows, datetime(2026, 7, 30, 6, 45), since,
                           "yolo_curb_ramp_train")[0] < 496.5
    # Without -D: the last incarnation per job id that had started by then.
    last = {}
    for r in sorted(rows, key=lambda r: r["start"]):
        if r["job_name"] == "yolo_curb_ramp_train" and r["start"] < "2026-07-30T07":
            last[r["job_id"]] = r
    assert round(gpu_hours_as_of(list(last.values()), at, since)[0], 1) == 85.8
    # The by-end sum the doc warns against: baseline crosses at 11:03, not 21:17.
    total, crossed = 0.0, None
    for r in sorted((r for r in rows if r["job_name"] == "yolo_curb_ramp_train"
                     and r["end"] >= "2026-07-24"), key=lambda r: r["end"]):
        total += r["gpu_hours"]
        if total >= 496.5:
            crossed = r["end"]
            break
    assert crossed == "2026-07-30T11:03:20"


def test_the_snapshot_script_prints_the_documented_figure(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "gpu_hours_as_of.py", "--from-file", KLONE_DUMP, "--since", "2026-07-24",
        "--at", "2026-07-30T07:00", "--job-name", "yolo_curb_ramp_train"])
    assert as_of_script.main() == 0
    out = capsys.readouterr().out
    assert out.startswith("497.5 GPU-hours as of 2026-07-30T07:00:00: 400 incarnation(s)")
