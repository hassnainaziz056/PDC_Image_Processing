"""Benchmark runners, experiment model, CSV / JSON export and the CLI benchmark."""
import csv
import json
import os
import subprocess
import sys

import pytest

import engine as eng
from core import benchmark as B
from conftest import ROOT


def small_scaling_cfg(**kw):
    cfg = dict(algorithms=[eng.FILTER_GAUSS, eng.FILTER_CANNY], sizes=[64, 96], threads=[1, 2, 4],
               schedule="static", chunk=0, reps=3, warmup=1)
    cfg.update(kw)
    return cfg


def test_parse_int_list():
    assert B.parse_int_list("4, 1,2;2") == [1, 2, 4]
    with pytest.raises(ValueError):
        B.parse_int_list("1,x")
    with pytest.raises(ValueError):
        B.parse_int_list("")
    with pytest.raises(ValueError):
        B.parse_int_list("0,2", lo=1)


def test_default_thread_counts():
    assert B.default_thread_counts(12) == [1, 2, 4, 8, 12]
    assert B.default_thread_counts(1) == [1]
    assert B.default_thread_counts(16) == [1, 2, 4, 8, 16]


def test_thread_scaling(engine):
    events = []

    class Ctx(B.NullContext):
        def emit(self, kind, payload):
            events.append(kind)

    exp = B.run_thread_scaling(engine, small_scaling_cfg(), Ctx(), system={"cpu": "x"})
    assert not exp.cancelled and exp.finished
    assert len(exp.measurements) == 2 * 2 * 4 and events.count("measurement") == 16
    groups = exp.groups()
    assert len(groups) == 4
    for key, g in groups.items():
        assert g["seq"] is not None and g["seq"].threads == 0 and g["seq"].mode == "sequential"
        assert [m.threads for m in g["par"]] == [1, 2, 4]
    for m in exp.measurements:
        assert len(m.times) == 3 and all(t > 0 for t in m.times)
        st = m.stats
        assert st.min <= st.median <= st.max and st.min <= st.mean <= st.max
        if not m.is_sequential:
            assert m.correct is True and m.max_diff == 0
            s = exp.speedup(m)
            assert s == pytest.approx(exp.baseline(m).stats.median / st.median)
            assert exp.efficiency(m) == pytest.approx(s / m.threads)
    canny_seq = groups[("Canny Edge Detection", "64x64")]["seq"]
    assert canny_seq.serial_median > 0
    assert exp.best(("Gaussian Blur", "96x96")).threads in (1, 2, 4)
    fit, pts, kf = exp.amdahl(("Gaussian Blur", "96x96"))
    assert len(pts) == 3 and fit.points == 2 and len(kf) == 2
    assert exp.all_correct() is True


def test_speedup_basis(engine):
    exp = B.run_thread_scaling(engine, small_scaling_cfg(algorithms=[1], sizes=[64]))
    m = exp.groups()[("Gaussian Blur", "64x64")]["par"][-1]
    for basis in B.BASES:
        seq = exp.baseline(m).stats.get(basis)
        assert exp.speedup(m, basis) == pytest.approx(seq / m.stats.get(basis))


def test_loaded_image_and_params(engine):
    img = eng.make_test_image(50, height=40)
    exp = B.run_thread_scaling(engine, dict(algorithms=[eng.FILTER_MEDIAN], sizes=[], image=img,
                                            image_label="Loaded", threads=[2], reps=1, warmup=0,
                                            params={eng.FILTER_MEDIAN: {"median_size": 5}}))
    assert {(m.width, m.height) for m in exp.measurements} == {(50, 40)}
    assert exp.measurements[0].params["median_size"] == 5


def test_invalid_config(engine):
    with pytest.raises(ValueError):
        B.run_thread_scaling(engine, small_scaling_cfg(reps=0))
    with pytest.raises(ValueError):
        B.run_thread_scaling(engine, small_scaling_cfg(sizes=[]))
    with pytest.raises(ValueError):
        B.run_thread_scaling(engine, small_scaling_cfg(
            algorithms=[eng.FILTER_GAUSS], params={eng.FILTER_GAUSS: {"ksize": 4}}))


def test_cancellation_keeps_partial_results(engine):
    class Ctx(B.NullContext):
        n = 0

        def progress(self, f, text=""):
            Ctx.n += 1
            if Ctx.n > 12:
                self.cancel()

    exp = B.run_thread_scaling(engine, small_scaling_cfg(), Ctx())
    assert exp.cancelled
    assert 0 < len(exp.measurements) < 16
    assert all(len(m.times) == 3 for m in exp.measurements)     # no half-finished configs
    engine.clear_cancel()


def test_scheduling(engine):
    cfg = dict(algorithm=eng.FILTER_SHARPEN, size=80, threads=3,
               schedules=["static", "dynamic", "guided"], chunks=[0, 1, 7], reps=3, warmup=1)
    exp = B.run_scheduling(engine, cfg)
    assert exp.kind == B.KIND_SCHEDULING and not exp.cancelled
    assert len(exp.measurements) == 1 + 3 * 3
    assert exp.measurements[0].is_sequential
    combos = {(m.schedule, m.chunk) for m in exp.measurements if not m.is_sequential}
    assert len(combos) == 9
    assert all(len(m.times) == 3 for m in exp.measurements)
    assert all(m.correct for m in exp.measurements if not m.is_sequential)
    assert all(m.threads == 3 for m in exp.measurements if not m.is_sequential)


def test_scheduling_cancel_trims_to_equal_reps(engine):
    class Ctx(B.NullContext):
        n = 0

        def progress(self, f, text=""):
            Ctx.n += 1
            if Ctx.n == 4 + 5 + 3:   # 5 configs: warm-ups, one full round, part of round two
                self.cancel()

    cfg = dict(algorithm=eng.FILTER_GAUSS, size=60, threads=2, schedules=["static", "dynamic"],
               chunks=[0, 4], reps=5, warmup=1)
    exp = B.run_scheduling(engine, cfg, Ctx())
    engine.clear_cancel()
    assert exp.cancelled
    lens = {len(m.times) for m in exp.measurements}
    assert len(lens) == 1 and lens.pop() >= 1


def test_csv_and_json_roundtrip(engine, tmp_path):
    exp = B.run_thread_scaling(engine, small_scaling_cfg(algorithms=[2], sizes=[48]))
    path = tmp_path / "out.csv"
    exp.to_csv(str(path))
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(exp.measurements)
    assert rows[0]["threads"] == "sequential" and rows[1]["threads"] == "1"
    assert set(B.Experiment.CSV_FIELDS) == set(rows[0])
    assert float(rows[1]["median_s"]) > 0 and rows[1]["output_matches_sequential"] == "True"
    saved = exp.save_json(str(tmp_path))
    with open(saved, encoding="utf-8") as f:
        again = B.Experiment.from_dict(json.load(f))
    assert len(again.measurements) == len(exp.measurements)
    assert again.speedup(again.measurements[-1]) == pytest.approx(exp.speedup(exp.measurements[-1]))
    assert B.load_latest(B.KIND_SCALING, str(tmp_path)) is not None
    assert B.load_latest(B.KIND_SCHEDULING, str(tmp_path)) is None


def test_cli_benchmark(tmp_path):
    exe = os.path.join(ROOT, "build", "bench.exe" if sys.platform.startswith("win") else "bench")
    if not os.path.exists(exe):
        pytest.skip("CLI benchmark not built")
    out = tmp_path / "bench.csv"
    r = subprocess.run([exe, "--sizes", "64", "--threads", "1,2", "--filters", "0,5,6",
                        "--schedules", "0,1", "--chunks", "0,4", "--reps", "2", "--csv", str(out)],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    with open(out, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3 * (1 + 2 * 2 * 2)
    assert all(row["match"] == "1" for row in rows if row["mode"] == "parallel")
    assert "NO" not in r.stdout
    bad = subprocess.run([exe, "--bogus"], capture_output=True, text=True, timeout=30)
    assert bad.returncode != 0
