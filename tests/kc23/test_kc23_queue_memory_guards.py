"""src/kc23/queue/kc23_queue.py --cpu-slots 3 and 4 (8 November 2026) and the memory guards that go with them. The laptop has 15.7 GB of RAM
shared with the desktop, the GPU job holds 1.4 to 2.8 GB of it (10 GB of commit at its peak), and Windows pages hard when too much is
hot at once, so an extra heavy CPU job starts only when (1) RAM is available, (2) commit headroom is left, (3) the machine is not
already reading pages back from disk, and one extra job at a time, a ramp apart. Everything is redirected into tmp_path."""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import kc23.queue.kc23_queue as q

PY = sys.executable


@pytest.fixture(autouse=True)
def redirect(tmp_path, monkeypatch):
    monkeypatch.setattr(q, "ROOT", tmp_path)
    monkeypatch.setattr(q, "HALT_MD", tmp_path / "docs/kc23/KC23_HALT.md")
    monkeypatch.setattr(q, "STATUS_MD", tmp_path / "docs/kc23/KC23_STATUS.md")
    monkeypatch.setattr(q, "LOG_DIR", tmp_path / "_run_logs")
    monkeypatch.setattr(q, "PYTHON", PY)
    monkeypatch.chdir(tmp_path)


def _job(job_id, command="", stage="S", expected=""):
    return q.Job({"job_id": job_id, "stage": stage, "seed": "", "command": command, "out_dir": ".",
                  "depends_on": "", "gate_script": "", "expected_outputs": expected})


def _sleeper(job_id, sleep):
    """A job that only sleeps; the runner's own launch and finish times are what the tests read (a BELOW_NORMAL python on a busy
    machine can take seconds just to start, so times written by the job itself would measure that, not the queue)."""
    return _job(job_id, command=f'"{PY}" -c "import time; time.sleep({sleep})"')


def _run(jobs, monkeypatch, **kw):
    launches, finishes = {}, {}
    real_launch, real_finish = q.launch, q.finish

    def traced_launch(job, low_priority=False):
        launches[job.job_id] = time.time()
        return real_launch(job, low_priority=low_priority)

    def traced_finish(job, *a, **k):
        finishes[job.job_id] = time.time()
        return real_finish(job, *a, **k)

    monkeypatch.setattr(q, "launch", traced_launch)
    monkeypatch.setattr(q, "finish", traced_finish)
    d = dict(poll_interval=0.05, max_jobs=None, adopt=None, retry=None, clear_halt=None)
    d.update(kw)
    q.run_queue(argparse.Namespace(**d), [], jobs, {j.job_id: j for j in jobs})
    return launches, finishes


def _open(monkeypatch):
    monkeypatch.setattr(q, "enough_memory", lambda gb: True)
    monkeypatch.setattr(q, "commit_headroom_gb", lambda: 100.0)
    monkeypatch.setattr(q, "paging_in_rate", lambda seconds=6: 0.0)


def _max_overlap(launches, finishes):
    return max(sum(1 for j in launches if launches[j] <= launches[i] < finishes[j]) for i in launches)


GUARDS = dict(min_free_gb=0.0, min_commit_gb=3.0, max_pagein=1500.0)


def test_four_slots_run_four_heavy_jobs_at_once_and_never_five(monkeypatch):
    _open(monkeypatch)
    jobs = [_sleeper(c, 4.0) for c in "abcd"] + [_sleeper("e", 0.2)]
    launches, finishes = _run(jobs, monkeypatch, cpu_slots=4, slot_ramp_min=0.0, **GUARDS)
    assert all(j.status == "done" for j in jobs)
    assert _max_overlap(launches, finishes) == 4
    assert launches["e"] >= min(finishes[c] for c in "abcd") - 0.05            # the fifth waited for a slot


def test_ramp_spaces_out_the_extra_launches(monkeypatch):
    _open(monkeypatch)
    jobs = [_sleeper("a", 9.0), _sleeper("b", 7.0), _sleeper("c", 5.0)]
    launches, finishes = _run(jobs, monkeypatch, cpu_slots=3, slot_ramp_min=0.07, **GUARDS)    # 4.2 s
    assert all(j.status == "done" for j in jobs)
    assert launches["c"] - launches["b"] >= 4.2 - 0.05                          # the second extra waited the ramp
    assert launches["b"] - launches["a"] < 1.0                                  # the first extra did not


@pytest.mark.parametrize("guard,value", [("commit_headroom_gb", 1.0), ("paging_in_rate", 5000.0)])
def test_a_tripped_memory_guard_keeps_the_extra_slot_closed(monkeypatch, guard, value):
    _open(monkeypatch)
    monkeypatch.setattr(q, guard, (lambda: value) if guard == "commit_headroom_gb" else (lambda seconds=6: value))
    jobs = [_sleeper("a", 2.0), _sleeper("b", 0.2)]
    launches, finishes = _run(jobs, monkeypatch, cpu_slots=3, slot_ramp_min=0.0, **GUARDS)
    assert all(j.status == "done" for j in jobs)
    assert launches["b"] >= finishes["a"] - 0.05                                # serial although three slots were allowed


def test_guards_that_cannot_be_read_do_not_block(monkeypatch):
    monkeypatch.setattr(q, "enough_memory", lambda gb: True)
    monkeypatch.setattr(q, "commit_headroom_gb", lambda: None)
    monkeypatch.setattr(q, "paging_in_rate", lambda seconds=6: None)
    assert q.extra_slot_open(2.5, 3.0, 1500.0) == (True, "")


def test_extra_slot_open_names_the_reason(monkeypatch):
    _open(monkeypatch)
    monkeypatch.setattr(q, "enough_memory", lambda gb: False)
    assert "RAM" in q.extra_slot_open(2.5, 3.0, 1500.0)[1]
    monkeypatch.setattr(q, "enough_memory", lambda gb: True)
    monkeypatch.setattr(q, "commit_headroom_gb", lambda: 2.0)
    assert "commit" in q.extra_slot_open(2.5, 3.0, 1500.0)[1]
    monkeypatch.setattr(q, "commit_headroom_gb", lambda: 50.0)
    monkeypatch.setattr(q, "paging_in_rate", lambda seconds=6: 9000.0)
    assert "paging" in q.extra_slot_open(2.5, 3.0, 1500.0)[1]
    assert q.extra_slot_open(2.5, 0.0, 0.0) == (True, "")                      # checks switched off with 0


def test_the_real_readings_are_plausible_on_this_machine():
    head = q.commit_headroom_gb()
    assert head is None or head > -1.0
    rate = q.paging_in_rate(2)
    assert rate is None or rate >= 0.0


def test_the_parser_takes_up_to_four_slots_and_no_more():
    ok = subprocess.run([PY, str(ROOT / "src" / "kc23" / "queue" / "kc23_queue.py"), "--cpu-slots", "4", "--dry-run"], capture_output=True, text=True,
                        cwd=str(ROOT))
    assert ok.returncode == 0, ok.stderr[-300:]
    bad = subprocess.run([PY, str(ROOT / "src" / "kc23" / "queue" / "kc23_queue.py"), "--cpu-slots", "5", "--dry-run"], capture_output=True, text=True,
                         cwd=str(ROOT))
    assert bad.returncode != 0


@pytest.fixture
def sleepers():
    ps = [subprocess.Popen([PY, "-c", "import time\ntime.sleep(120)"]) for _ in range(4)]
    time.sleep(0.5)
    yield ps
    for p in ps:
        p.kill()
        p.wait()


def test_auto_adopt_fills_three_extra_slots_and_refuses_a_fifth_job(sleepers):
    for i, p in enumerate(sleepers):
        q._write_json(q._running_path(), {**q._read_json(q._running_path(), {}),
                                          f"h{i}": {"pid": p.pid, "create_time": q._create_time(p.pid),
                                                    "started": "2026-11-08T08:00:00"}})
    by_id = {f"h{i}": _job(f"h{i}") for i in range(4)}
    spill = []
    gpu, cpu, light = q.auto_adopt(by_id, set(), set(by_id), set(), set(), spill=spill, max_extra=3)
    assert cpu is not None and len(spill) == 3
    with pytest.raises(SystemExit):
        q.auto_adopt(by_id, set(), set(by_id), set(), set(), spill=[], max_extra=2)
