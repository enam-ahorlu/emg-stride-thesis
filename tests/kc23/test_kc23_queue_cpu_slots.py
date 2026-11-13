"""src/kc23/queue/kc23_queue.py --cpu-slots 2 (4 November 2026): a second heavy CPU slot beside the first, for the days a single multi-hour
CPU job (c2_geometry_w400, 35 h and counting) holds up every other CPU stage. Default stays ONE slot. The extra slot starts jobs
at BELOW_NORMAL priority and only while enough RAM is free. Everything is redirected into tmp_path; nothing touches the live queue."""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / "src")))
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


def _job(job_id, command="", stage="S", out_dir=".", expected=""):
    return q.Job({"job_id": job_id, "stage": stage, "seed": "", "command": command, "out_dir": out_dir,
                  "depends_on": "", "gate_script": "", "expected_outputs": expected})


def _args(**kw):
    d = dict(poll_interval=0.05, max_jobs=None, adopt=None, retry=None, clear_halt=None)
    d.update(kw)
    return argparse.Namespace(**d)


def _cmd(code):
    return f'"{PY}" -c "{code}"'


def _timed(job_id, sleep):
    """A job that records its start and end times and the priority class it runs at."""
    code = (f"import time,psutil; t0=time.time(); open('{job_id}_start','w').write(str(t0)); time.sleep({sleep}); "
            f"open('{job_id}_prio','w').write(str(int(psutil.Process().nice()))); open('{job_id}_end','w').write(str(time.time()))")
    return _job(job_id, command=_cmd(code), expected=f"{job_id}_end|EXISTS")


def _read(tmp_path, name):
    return float((tmp_path / name).read_text())


def _run(jobs, **kw):
    by_id = {j.job_id: j for j in jobs}
    q.run_queue(_args(**kw), [], jobs, by_id)


def test_default_is_one_heavy_slot_and_jobs_run_one_after_the_other(tmp_path):
    a, b = _timed("a", 2.0), _timed("b", 0.2)
    _run([a, b])                                                    # no cpu_slots in the namespace: the original behaviour
    assert a.status == "done" and b.status == "done"
    assert _read(tmp_path, "b_start") >= _read(tmp_path, "a_end")


def test_two_slots_run_two_heavy_jobs_at_once_and_never_three(tmp_path):
    a, b, c = _timed("a", 2.5), _timed("b", 2.5), _timed("c", 0.2)
    _run([a, b, c], cpu_slots=2, min_free_gb=0.0)
    assert all(j.status == "done" for j in (a, b, c))
    assert _read(tmp_path, "b_start") < _read(tmp_path, "a_end")    # b overlapped a
    first_end = min(_read(tmp_path, "a_end"), _read(tmp_path, "b_end"))
    assert _read(tmp_path, "c_start") >= first_end - 0.05           # c waited for a slot: never three at once


def test_extra_slot_runs_below_normal_priority_and_first_slot_stays_normal(tmp_path):
    a, b = _timed("a", 2.0), _timed("b", 0.5)
    _run([a, b], cpu_slots=2, min_free_gb=0.0)
    assert int(_read(tmp_path, "a_prio")) == psutil.NORMAL_PRIORITY_CLASS
    assert int(_read(tmp_path, "b_prio")) == psutil.BELOW_NORMAL_PRIORITY_CLASS


def test_memory_guard_keeps_the_extra_slot_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(q, "enough_memory", lambda gb: False)
    a, b = _timed("a", 1.5), _timed("b", 0.2)
    _run([a, b], cpu_slots=2)
    assert a.status == "done" and b.status == "done"
    assert _read(tmp_path, "b_start") >= _read(tmp_path, "a_end")   # serial although two slots were allowed


def test_enough_memory_threshold():
    assert q.enough_memory(0.0)
    assert not q.enough_memory(10_000.0)


def test_light_job_still_runs_beside_two_heavy_ones(tmp_path):
    a, b = _timed("a", 3.0), _timed("b", 3.0)
    lite = _job("lite", command=_cmd("open('lite_done','w').write('x')"), expected="lite_done|EXISTS")
    lite.light = True
    _run([a, b, lite], cpu_slots=2, min_free_gb=0.0)
    assert lite.status == "done"
    assert (tmp_path / "lite_done").stat().st_mtime < (tmp_path / "a_end").stat().st_mtime


def test_a_failing_extra_job_is_recorded_failed_without_stopping_the_other_job(tmp_path):
    a = _timed("a", 2.0)
    bad = _job("bad", command=_cmd("raise SystemExit(3)"), stage="X", expected="never|EXISTS")
    _run([a, bad], cpu_slots=2, min_free_gb=0.0)
    assert bad.status == "failed" and a.status == "done"


@pytest.fixture
def sleepers():
    ps = [subprocess.Popen([PY, "-c", "import time\ntime.sleep(120)"]) for _ in range(3)]
    time.sleep(0.5)
    yield ps
    for p in ps:
        p.kill()
        p.wait()


def _record(jid, p):
    q._write_json(q._running_path(), {**q._read_json(q._running_path(), {}),
                                      jid: {"pid": p.pid, "create_time": q._create_time(p.pid), "started": "2026-11-04T20:00:00"}})


def test_auto_adopt_puts_a_second_live_heavy_job_in_the_extra_slot(sleepers):
    _record("h1", sleepers[0])
    _record("h2", sleepers[1])
    by_id = {"h1": _job("h1"), "h2": _job("h2")}
    spill = []
    gpu, cpu, light = q.auto_adopt(by_id, set(), {"h1", "h2"}, set(), set(), spill=spill, max_extra=1)
    assert gpu is None and light is None and cpu is not None and len(spill) == 1
    assert {cpu.job_id, spill[0].job_id} == {"h1", "h2"}
    assert cpu.status == spill[0].status == "running"


def test_auto_adopt_still_refuses_two_heavy_jobs_without_an_extra_slot(sleepers):
    _record("h1", sleepers[0])
    _record("h2", sleepers[1])
    by_id = {"h1": _job("h1"), "h2": _job("h2")}
    with pytest.raises(SystemExit):
        q.auto_adopt(by_id, set(), {"h1", "h2"}, set(), set())
    with pytest.raises(SystemExit):
        q.auto_adopt(by_id, set(), {"h1", "h2"}, set(), set(), spill=[], max_extra=0)


def test_auto_adopt_refuses_three_heavy_jobs_with_one_extra_slot(sleepers):
    for i, p in enumerate(sleepers):
        _record(f"h{i}", p)
    by_id = {f"h{i}": _job(f"h{i}") for i in range(3)}
    with pytest.raises(SystemExit):
        q.auto_adopt(by_id, set(), set(by_id), set(), set(), spill=[], max_extra=1)
