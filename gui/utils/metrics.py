"""
metrics.py - Statistics, speedup / efficiency, Amdahl's law and image-quality
formulas. Pure functions with no GUI dependency (unit-tested in tests/).

Conventions
-----------
* Speedup S(N)    = T_sequential / T_parallel(N)   (sequential = threads 0, no OpenMP)
* Efficiency E(N) = S(N) / N
* Amdahl          S(N) = 1 / ((1 - P) + P / N)
* Karp-Flatt      e(N) = (1/S - 1/N) / (1 - 1/N)  - experimentally determined serial fraction
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

STAT_KEYS = ("min", "mean", "median", "max", "std")
STAT_LABELS = {"min": "Minimum", "mean": "Mean", "median": "Median", "max": "Maximum",
               "std": "Std. deviation"}


# ---------------------------------------------------------------- statistics
@dataclass
class TimingStats:
    n: int
    min: float
    mean: float
    median: float
    max: float
    std: float          # sample standard deviation (n - 1), 0 for a single run

    @property
    def cv(self):
        """Coefficient of variation (std / mean), a measure of run-to-run noise."""
        return self.std / self.mean if self.mean > 0 else 0.0

    def get(self, basis):
        return getattr(self, basis)

    def to_dict(self):
        return asdict(self)


def timing_stats(times) -> TimingStats:
    arr = np.asarray(list(times), dtype=np.float64)
    if arr.size == 0:
        raise ValueError("At least one timing sample is required.")
    if np.any(~np.isfinite(arr)) or np.any(arr < 0):
        raise ValueError("Timing samples must be finite and non-negative.")
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return TimingStats(int(arr.size), float(arr.min()), float(arr.mean()),
                       float(np.median(arr)), float(arr.max()), std)


def speedup(t_seq, t_par):
    if t_par is None or t_seq is None or t_par <= 0:
        return float("nan")
    return t_seq / t_par


def efficiency(s, threads):
    if threads is None or threads <= 0 or not math.isfinite(s):
        return float("nan")
    return s / threads


# ---------------------------------------------------------------- Amdahl
def amdahl_speedup(p, n):
    """Theoretical speedup for parallel fraction p on n processors (array-friendly)."""
    n = np.asarray(n, dtype=np.float64)
    p = float(p)
    if not 0.0 <= p <= 1.0:
        raise ValueError("Parallel fraction P must be in [0, 1].")
    return 1.0 / ((1.0 - p) + p / n)


def amdahl_limit(p):
    """Maximum speedup as N -> infinity."""
    return float("inf") if p >= 1.0 else 1.0 / (1.0 - p)


def karp_flatt(s, n):
    """Experimentally determined serial fraction e for one measurement (n > 1)."""
    if n <= 1 or not math.isfinite(s) or s <= 0:
        return float("nan")
    return (1.0 / s - 1.0 / n) / (1.0 - 1.0 / n)


@dataclass
class AmdahlFit:
    p: float                 # estimated parallel fraction (clipped to [0, 1])
    p_raw: float             # unclipped least-squares value
    r2: float                # goodness of fit on 1/S
    points: int
    valid: bool
    note: str

    @property
    def serial_fraction(self):
        return 1.0 - self.p

    @property
    def max_speedup(self):
        return amdahl_limit(self.p)


def fit_parallel_fraction(threads, speedups) -> AmdahlFit:
    """
    Least-squares estimate of P from measured (N, S) pairs.

    Amdahl gives 1/S - 1 = P * (1/N - 1), a line through the origin in
    x = 1/N - 1, y = 1/S - 1, so  P = sum(x*y) / sum(x*x).
    Only N > 1 points carry information. This is an *estimate* that assumes
    Amdahl's model (fixed serial part, perfect scaling of the rest); memory
    bandwidth limits, SMT and frequency scaling all violate it.
    """
    pts = [(float(n), float(s)) for n, s in zip(threads, speedups)
           if n and n > 1 and s and math.isfinite(s) and s > 0]
    if len(pts) < 1:
        return AmdahlFit(float("nan"), float("nan"), float("nan"), 0, False,
                         "Need at least one measurement with more than one thread.")
    x = np.array([1.0 / n - 1.0 for n, _ in pts])
    y = np.array([1.0 / s - 1.0 for _, s in pts])
    p_raw = float(np.dot(x, y) / np.dot(x, x))
    p = min(max(p_raw, 0.0), 1.0)
    inv_pred = (1.0 - p) + p / np.array([n for n, _ in pts])
    inv_meas = np.array([1.0 / s for _, s in pts])
    ss_res = float(np.sum((inv_meas - inv_pred) ** 2))
    ss_tot = float(np.sum((inv_meas - inv_meas.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-15 else (1.0 if ss_res < 1e-15 else 0.0)
    notes = []
    if p_raw > 1.0:
        notes.append("Measured speedup is super-linear (S > N) for some points, which "
                     "Amdahl's model cannot represent; P was clipped to 1.")
    if p_raw < 0.0:
        notes.append("Parallel runs were slower than sequential; P was clipped to 0.")
    if len(pts) < 2:
        notes.append("Only one multi-thread point - the estimate is not over-determined.")
    if math.isfinite(r2) and r2 < 0.8 and len(pts) >= 3:
        notes.append(f"Poor fit (R² = {r2:.2f}): scaling is limited by effects outside "
                     "Amdahl's model (memory bandwidth, SMT / hybrid cores, overheads).")
    return AmdahlFit(p, p_raw, r2, len(pts), True, " ".join(notes))


# ---------------------------------------------------------------- image quality
def mse_from_sse(sse, samples):
    return float(sse) / samples if samples else float("nan")


def psnr_from_mse(mse, peak=255.0):
    """PSNR in dB. Identical images give +inf."""
    if mse is None or not math.isfinite(mse):
        return float("nan")
    if mse <= 0:
        return float("inf")
    return 10.0 * math.log10(peak * peak / mse)


def format_psnr(psnr):
    if math.isinf(psnr):
        return "∞ dB (identical)"
    if math.isnan(psnr):
        return "-"
    return f"{psnr:.2f} dB"


def reference_mse(a, b):
    """NumPy reference implementation (used by the tests to check the C++ result)."""
    d = a.astype(np.float64) - b.astype(np.float64)
    return float(np.mean(d * d))


# ---------------------------------------------------------------- formatting
def fmt_time(t):
    if t is None or (isinstance(t, float) and not math.isfinite(t)):
        return "-"
    if t < 1e-3:
        return f"{t * 1e6:.0f} µs"
    if t < 1:
        return f"{t * 1000:.2f} ms"
    return f"{t:.3f} s"


def fmt_x(v, digits=2):
    return "-" if v is None or not math.isfinite(v) else f"{v:.{digits}f}×"


def fmt_pct(v, digits=1):
    return "-" if v is None or not math.isfinite(v) else f"{v * 100:.{digits}f}%"
