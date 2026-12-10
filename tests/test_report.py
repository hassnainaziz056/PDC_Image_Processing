"""PDF report, observations, system information and image I/O utilities."""
import numpy as np
import pytest
from PIL import Image

import engine as eng
from core import benchmark as B
from utils import image_utils as iu
from utils import report_generator as RG
from utils import system_info as SI


@pytest.fixture(scope="module")
def experiments(engine):
    system = SI.collect_system_info(engine)
    sc = B.run_thread_scaling(engine, dict(algorithms=[eng.FILTER_GAUSS, eng.FILTER_CANNY],
                                           sizes=[64, 128], threads=[1, 2, 4], reps=2, warmup=1),
                              system=system)
    sh = B.run_scheduling(engine, dict(algorithm=eng.FILTER_CANNY, size=96, threads=4,
                                       schedules=["static", "dynamic", "guided"], chunks=[0, 1],
                                       reps=2, warmup=1), system=system)
    return sc, sh, system


def test_system_info(engine):
    info = SI.collect_system_info(engine)
    for key in ("os", "cpu", "logical_processors", "python", "engine_version", "openmp"):
        assert key in info
    assert info["logical_processors"] >= 1
    assert info["openmp"] is True
    assert SI.describe(None) == "Unavailable"


def test_resource_sampler():
    s = SI.ResourceSampler()
    if not s.available:
        assert s.sample() is None
        return
    sample = s.sample()
    assert 0 <= sample["cpu_total"] <= 100
    assert 0 < sample["mem_percent"] <= 100
    assert sample["proc_rss_mb"] > 0
    assert len(sample["cpu_per_core"]) >= 1


def test_observations_are_data_driven(experiments):
    sc, sh, system = experiments
    obs = RG.scaling_observations(sc, system)
    assert any("best measured speedup" in o for o in obs)
    assert any("Amdahl" in o for o in obs)
    assert any("hysteresis" in o for o in obs)          # measured Canny serial part
    assert any("bit-for-bit identical" in o for o in obs)
    so = RG.scheduling_observations(sh)
    assert so[0].startswith("Fastest configuration")
    assert "speedup" in RG.conclusion(sc, sh)
    assert RG.scaling_observations(None) == [] and RG.scheduling_observations(None) == []


@pytest.mark.parametrize("which", ["both", "scaling", "scheduling"])
def test_pdf_report(experiments, tmp_path, which):
    sc, sh, system = experiments
    path = tmp_path / f"report_{which}.pdf"
    RG.generate_report(str(path), sc if which != "scheduling" else None,
                       sh if which != "scaling" else None, system, notes="test notes",
                       user_p=0.9)
    data = path.read_bytes()
    assert data.startswith(b"%PDF") and len(data) > 20_000
    assert data.count(b"/Type /Page") >= 3 or data.count(b"/Type/Page") >= 3


def test_pdf_requires_data(tmp_path):
    with pytest.raises(ValueError):
        RG.generate_report(str(tmp_path / "x.pdf"), None, None)


@pytest.mark.parametrize("mode,shape", [("RGB", (9, 7, 3)), ("L", (9, 7)), ("RGBA", (9, 7, 4))])
def test_image_io_layouts(tmp_path, mode, shape):
    arr = np.random.default_rng(0).integers(0, 256, shape, dtype=np.uint8)
    p = tmp_path / f"img_{mode}.png"
    Image.fromarray(arr, mode).save(p)
    back = iu.load_image(str(p))
    assert back.shape == arr.shape and np.array_equal(back, arr)
    assert back.flags["C_CONTIGUOUS"]
    iu.save_image(back, str(tmp_path / "out.jpg"))        # RGBA -> JPEG must not fail
    assert iu.describe(back).startswith("7 × 9")


def test_image_io_errors(tmp_path):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"this is not an image")
    with pytest.raises(ValueError):
        iu.load_image(str(bad))
    with pytest.raises(ValueError):
        iu.load_image(str(tmp_path / "missing.png"))


def test_match_layout():
    a = np.zeros((4, 4, 3), np.uint8)
    g = np.full((4, 4), 9, np.uint8)
    assert iu.match_layout(a, g).shape == (4, 4, 3)
