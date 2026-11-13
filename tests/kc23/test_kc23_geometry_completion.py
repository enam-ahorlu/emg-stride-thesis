"""c2_geometry_w400 and c6_geometry (6 November 2026): kc23_c6_geometry.py appends one row per rung to ladder_geometry.csv, so a
`|EXISTS` completion check passed after the first rung and the queue skipped a job that had 6 of its 7 rungs. The completion check
is now a row count equal to the number of requested rungs, and the job table must keep the two numbers in step."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import kc23.queue.kc23_queue as q

GEOMETRY_JOBS = ("c2_geometry_w400", "c6_geometry")


def _cpu_jobs():
    return {j.job_id: j for j in q.load_jobs(ROOT / "jobs" / "kc23_jobs_cpu.csv")}


def _job(tmp_path, spec):
    return q.Job({"job_id": "g", "stage": "C2", "seed": "", "command": "", "out_dir": str(tmp_path), "depends_on": "",
                  "gate_script": "", "expected_outputs": spec})


def _write_rows(tmp_path, n):
    pd.DataFrame({"rung": [str(i) for i in range(n)]}).to_csv(tmp_path / "ladder_geometry.csv", index=False)


@pytest.mark.parametrize("rows,ok", [(1, False), (6, False), (7, True), (8, False)])
def test_row_count_check_accepts_only_the_complete_geometry_file(tmp_path, rows, ok):
    _write_rows(tmp_path, rows)
    assert q.check_expected_outputs(_job(tmp_path, "ladder_geometry.csv|7"))[0] is ok


def test_the_old_exists_check_would_have_passed_a_partial_file(tmp_path):
    _write_rows(tmp_path, 6)                                       # the failure this change closes
    assert q.check_expected_outputs(_job(tmp_path, "ladder_geometry.csv|EXISTS"))[0] is True


@pytest.mark.parametrize("job_id", GEOMETRY_JOBS)
def test_job_table_row_count_equals_the_number_of_requested_rungs(job_id):
    job = _cpu_jobs()[job_id]
    pattern, spec = job.expected_outputs.rsplit("|", 1)
    assert pattern == "ladder_geometry.csv" and spec != "EXISTS"
    rungs = job.command.split("--rungs ")[1].split()[0].split(",")
    assert int(spec) == len(rungs) == len(set(rungs))
