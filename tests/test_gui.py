"""GUI smoke tests: start the real application, visit every page and run real
background jobs through the TaskRunner without freezing the event loop."""
import os
import time

import numpy as np
import pytest

tk = pytest.importorskip("tkinter")


def _pump(app, cond, timeout=120):
    end = time.time() + timeout
    while time.time() < end:
        app.update()
        if cond():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture(scope="module")
def app(engine, tmp_path_factory):
    try:
        import app as appmod
        from core import benchmark as B
        # keep test runs from writing into results/experiments
        B.EXPERIMENTS_DIR = str(tmp_path_factory.mktemp("exp"))
        a = appmod.App(engine)
    except tk.TclError as e:
        pytest.skip(f"no display available: {e}")
    a.withdraw()
    yield a
    a.destroy()


def test_all_pages_open(app):
    for key in app.pages:
        app.navigate(key)
        app.update()
        assert app.current == key
        assert app.h_title.cget("text") == app.pages[key].title


def test_processing_job(app):
    import engine as eng
    page = app.pages["processing"]
    app.navigate("processing")
    app.set_input(eng.make_test_image(160), "test")
    page.algo.set("Median Filter")
    page._algo_changed()
    page.mode.set("compare")
    page.threads.set("4")
    page.reps.set("2")
    page.run()
    assert app.runner.busy
    assert _pump(app, lambda: not app.runner.busy)
    res = app.state.result
    assert res is not None and res["mode"] == "compare"
    assert set(res["stats"]) == {"seq", "par"}
    assert np.array_equal(res["seq_image"], res["image"])
    assert "Identical" in page.tiles["match"].value.cget("text")


def test_processing_validation_does_not_start_job(app, monkeypatch):
    page = app.pages["processing"]
    errors = []
    monkeypatch.setattr("pages.processing.error", lambda *a: errors.append(a))
    page.threads.set("0")
    page.mode.set("parallel")
    page.run()
    assert errors and not app.runner.busy
    page.threads.set("4")


def test_benchmark_job_and_cancel(app):
    page = app.pages["benchmark"]
    app.navigate("benchmark")
    for k, v in page.algo_vars.items():
        v.set(k == 2)
    for n, v in page.size_vars.items():
        v.set(False)
    page.custom_sizes.set("96")
    page.threads.set("1,2")
    page.reps.set("2")
    page.run()
    assert _pump(app, lambda: not app.runner.busy)
    exp = app.state.scaling
    assert exp is not None and len(exp.measurements) == 3 and not exp.cancelled
    assert len(page.table.tree.get_children()) == 3
    # start a long run and cancel it: GUI must stay responsive and report a stop
    page.custom_sizes.set("2500")
    page.threads.set("1,2,3,4,5,6")
    page.reps.set("20")
    page.run()
    assert app.runner.busy
    _pump(app, lambda: False, timeout=0.5)
    app.runner.cancel()
    assert _pump(app, lambda: not app.runner.busy, timeout=60)
    app.engine.clear_cancel()


def test_scheduling_and_quality_and_report(app, tmp_path, monkeypatch):
    sch = app.pages["scheduling"]
    app.navigate("scheduling")
    sch.source.set("512")
    sch.chunks.set("0,4")
    sch.reps.set("2")
    sch.threads.set("4")
    sch.run()
    assert _pump(app, lambda: not app.runner.busy)
    assert app.state.scheduling is not None
    assert len(sch.table.tree.get_children()) == 1 + 3 * 2

    q = app.pages["quality"]
    app.navigate("quality")                  # may auto-start "original vs processed"
    assert _pump(app, lambda: not app.runner.busy)
    q.use_seq_vs_par()
    assert app.runner.busy
    assert _pump(app, lambda: not app.runner.busy)
    assert q.t_max.value.cget("text") == "0"            # parallel == sequential
    assert q.names[0] == "Sequential output"
    # a pair change while a job runs is refused, not silently mislabelled
    q.use_processing_result()
    q.use_seq_vs_par()
    assert q.names[0] == "Original"
    assert _pump(app, lambda: not app.runner.busy)

    rp = app.pages["reports"]
    app.navigate("reports")
    out = tmp_path / "gui_report.pdf"
    monkeypatch.setattr("pages.reports.filedialog.asksaveasfilename", lambda **k: str(out))
    monkeypatch.setattr("pages.reports.open_path", lambda p: None)
    rp.generate()
    assert _pump(app, lambda: not app.runner.busy, timeout=180)
    assert out.exists() and out.read_bytes().startswith(b"%PDF")


def test_monitor_samples(app):
    m = app.pages["monitor"]
    app.navigate("monitor")
    if not m.sampler.available:
        pytest.skip("psutil not installed")
    assert _pump(app, lambda: m.last is not None, timeout=10)
    assert 0 <= m.last["cpu_total"] <= 100
    assert os.getpid() > 0
