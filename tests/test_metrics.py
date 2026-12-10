"""Statistics, speedup / efficiency, Amdahl's law and image-quality formulas."""
import math

import numpy as np
import pytest

from utils import metrics as M


def test_timing_stats():
    s = M.timing_stats([3.0, 1.0, 2.0, 10.0])
    assert (s.n, s.min, s.max) == (4, 1.0, 10.0)
    assert s.mean == pytest.approx(4.0)
    assert s.median == pytest.approx(2.5)
    assert s.std == pytest.approx(np.std([3, 1, 2, 10], ddof=1))
    one = M.timing_stats([0.5])
    assert one.std == 0 and one.median == 0.5 and one.cv == 0
    with pytest.raises(ValueError):
        M.timing_stats([])
    with pytest.raises(ValueError):
        M.timing_stats([1.0, -1.0])
    with pytest.raises(ValueError):
        M.timing_stats([1.0, float("nan")])


def test_speedup_efficiency():
    assert M.speedup(10.0, 2.5) == 4.0
    assert M.efficiency(4.0, 8) == 0.5
    assert math.isnan(M.speedup(1.0, 0))
    assert math.isnan(M.efficiency(2.0, 0))


def test_amdahl_formula():
    assert M.amdahl_speedup(1.0, 8) == pytest.approx(8.0)
    assert M.amdahl_speedup(0.0, 8) == pytest.approx(1.0)
    assert M.amdahl_speedup(0.9, 10) == pytest.approx(1 / (0.1 + 0.09))
    assert M.amdahl_limit(0.95) == pytest.approx(20.0)
    assert math.isinf(M.amdahl_limit(1.0))
    np.testing.assert_allclose(M.amdahl_speedup(0.5, np.array([1, 2])), [1.0, 4 / 3])
    with pytest.raises(ValueError):
        M.amdahl_speedup(1.2, 4)


@pytest.mark.parametrize("p", [0.5, 0.8, 0.95, 0.99])
def test_fit_recovers_parallel_fraction(p):
    n = [1, 2, 4, 8, 16]
    s = [float(M.amdahl_speedup(p, k)) for k in n]
    fit = M.fit_parallel_fraction(n, s)
    assert fit.valid and fit.p == pytest.approx(p, abs=1e-9) and fit.r2 == pytest.approx(1.0)
    assert fit.points == 4                       # N = 1 carries no information


def test_fit_edge_cases():
    assert not M.fit_parallel_fraction([1], [1.0]).valid
    sup = M.fit_parallel_fraction([2, 4], [2.5, 5.0])          # super-linear
    assert sup.p == 1.0 and sup.p_raw > 1 and "super-linear" in sup.note
    slow = M.fit_parallel_fraction([2, 4], [0.5, 0.4])
    assert slow.p == 0.0 and "slower" in slow.note


def test_karp_flatt():
    # perfect Amdahl with serial fraction 0.1 -> e = 0.1 for every N
    for n in (2, 4, 8):
        assert M.karp_flatt(float(M.amdahl_speedup(0.9, n)), n) == pytest.approx(0.1)
    assert math.isnan(M.karp_flatt(1.0, 1))


def test_psnr():
    assert math.isinf(M.psnr_from_mse(0.0))
    assert M.psnr_from_mse(255.0 ** 2) == pytest.approx(0.0)
    assert M.psnr_from_mse(1.0) == pytest.approx(48.1308, abs=1e-3)
    assert "identical" in M.format_psnr(float("inf"))


def test_reference_mse():
    a = np.array([[0, 10]], np.uint8)
    b = np.array([[3, 6]], np.uint8)
    assert M.reference_mse(a, b) == pytest.approx((9 + 16) / 2)


def test_formatting():
    assert M.fmt_time(0.0005) == "500 µs"
    assert M.fmt_time(0.0123) == "12.30 ms"
    assert M.fmt_time(2.5) == "2.500 s"
    assert M.fmt_x(3.456) == "3.46×"
    assert M.fmt_pct(0.5) == "50.0%"
    assert M.fmt_x(float("nan")) == "-"
