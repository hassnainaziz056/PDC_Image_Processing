"""
engine.py - Python bridge (ctypes) to the C++/OpenMP image processing engine.

All heavy work happens inside the compiled C++ library. ctypes releases the
Python GIL while a C function runs, so the GUI stays responsive and the OpenMP
threads run truly in parallel.

This module also contains the algorithm registry (names, parameters, limits)
that the GUI, benchmark runner and tests share, so there is a single source of
truth for what each algorithm accepts.
"""
from __future__ import annotations

import ctypes
import os
import sys
from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------- constants
FILTER_EDGE, FILTER_GAUSS, FILTER_SHARPEN = 0, 1, 2
FILTER_GRAYSCALE, FILTER_NEGATIVE, FILTER_MEDIAN, FILTER_CANNY, FILTER_EMBOSS = 3, 4, 5, 6, 7

SCHED_STATIC, SCHED_DYNAMIC, SCHED_GUIDED = 0, 1, 2
SCHEDULE_NAMES = {"static": SCHED_STATIC, "dynamic": SCHED_DYNAMIC, "guided": SCHED_GUIDED}
SCHEDULE_LABELS = {v: k for k, v in SCHEDULE_NAMES.items()}

IP_OK, IP_ERR_ARGS, IP_ERR_MEMORY, IP_ERR_CANCELLED, IP_ERR_INTERNAL = 0, -1, -2, -3, -4

KSIZE_MIN, KSIZE_MAX = 3, 31
MEDIAN_MIN, MEDIAN_MAX = 3, 15
CANNY_MAX = 2000.0
STRENGTH_MIN, STRENGTH_MAX = 0.1, 10.0
MAX_THREADS = 1024
MAX_DIM = 65536

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD_DIR = os.path.join(ROOT, "build")

OPENMP_VERSIONS = {200505: "2.5", 200805: "3.0", 201107: "3.1", 201307: "4.0",
                   201511: "4.5", 201811: "5.0", 202011: "5.1", 202111: "5.2"}


# ---------------------------------------------------------------- errors
class EngineError(RuntimeError):
    """Any failure reported by the engine."""


class EngineNotBuiltError(EngineError):
    """The compiled library could not be found or loaded."""


class EngineCancelled(EngineError):
    """The running job was cancelled with Engine.cancel()."""


class EngineMemoryError(EngineError, MemoryError):
    """The engine could not allocate its working buffers."""


# ---------------------------------------------------------------- registry
@dataclass(frozen=True)
class ParamSpec:
    key: str
    label: str
    kind: str              # "odd" (odd int), "int", "float"
    default: float
    minimum: float
    maximum: float
    step: float = 1
    help: str = ""


@dataclass(frozen=True)
class AlgorithmSpec:
    id: int
    key: str
    name: str
    category: str
    description: str
    params: tuple = field(default_factory=tuple)
    stages: str = ""

    def defaults(self):
        return {p.key: p.default for p in self.params}


_KSIZE = ParamSpec("ksize", "Kernel size", "odd", 7, KSIZE_MIN, KSIZE_MAX, 2,
                   "Odd kernel width (3-31). Cost grows with ksize squared.")
_SIGMA = ParamSpec("sigma", "Sigma (0 = auto)", "float", 0.0, 0.0, 100.0, 0.5,
                   "Gaussian standard deviation; 0 uses ksize / 6.")

ALGORITHMS = (
    AlgorithmSpec(FILTER_EDGE, "sobel", "Sobel Edge Detection", "Edges",
                  "3x3 Sobel Gx/Gy gradient magnitude on the grayscale image.",
                  stages="grayscale -> Sobel magnitude (2 parallel passes)"),
    AlgorithmSpec(FILTER_GAUSS, "gaussian", "Gaussian Blur", "Smoothing",
                  "Full 2-D k x k Gaussian convolution on every colour channel. "
                  "The most compute-intensive filter (k² multiply-adds per sample).",
                  params=(_KSIZE, _SIGMA), stages="k x k convolution (1 parallel pass)"),
    AlgorithmSpec(FILTER_SHARPEN, "sharpen", "Sharpening", "Enhancement",
                  "3x3 kernel [0 -1 0; -1 5 -1; 0 -1 0].",
                  stages="3 x 3 convolution (1 parallel pass)"),
    AlgorithmSpec(FILTER_GRAYSCALE, "grayscale", "Grayscale", "Colour",
                  "ITU-R BT.601 luma Y = 0.299R + 0.587G + 0.114B, replicated to RGB. "
                  "A memory-bound point operation.",
                  stages="per-pixel luma (1 parallel pass)"),
    AlgorithmSpec(FILTER_NEGATIVE, "negative", "Negative", "Colour",
                  "Inverts every colour sample (255 - v). The lightest, most memory-bound "
                  "algorithm.", stages="per-sample inversion (1 parallel pass)"),
    AlgorithmSpec(FILTER_MEDIAN, "median", "Median Filter", "Denoising",
                  "k x k median of each channel - removes salt-and-pepper noise while "
                  "keeping edges sharp. 3x3 uses a 19-exchange sorting network.",
                  params=(ParamSpec("median_size", "Window size", "odd", 3, MEDIAN_MIN,
                                    MEDIAN_MAX, 2, "Odd window width (3-15)."),),
                  stages="k x k median selection (1 parallel pass)"),
    AlgorithmSpec(FILTER_CANNY, "canny", "Canny Edge Detection", "Edges",
                  "Complete Canny pipeline: grayscale, Gaussian smoothing, Sobel gradient, "
                  "non-maximum suppression, double threshold and hysteresis edge tracking.",
                  params=(ParamSpec("ksize", "Smoothing kernel", "odd", 5, KSIZE_MIN, KSIZE_MAX,
                                    2, "Gaussian smoothing kernel (odd)."),
                          ParamSpec("sigma", "Sigma (0 = auto)", "float", 1.4, 0.0, 100.0, 0.1,
                                    "Smoothing standard deviation."),
                          ParamSpec("low_thresh", "Low threshold", "float", 40.0, 0.0, CANNY_MAX,
                                    5, "Weak-edge gradient threshold."),
                          ParamSpec("high_thresh", "High threshold", "float", 100.0, 0.0,
                                    CANNY_MAX, 5, "Strong-edge gradient threshold.")),
                  stages="5 parallel passes + sequential hysteresis (measured serial part)"),
    AlgorithmSpec(FILTER_EMBOSS, "emboss", "Emboss", "Stylise",
                  "3x3 directional kernel s·[-1 -1 0; -1 0 1; 0 1 1] plus a 128 bias.",
                  params=(ParamSpec("strength", "Strength", "float", 1.0, STRENGTH_MIN,
                                    STRENGTH_MAX, 0.1, "Kernel scale factor."),),
                  stages="3 x 3 convolution (1 parallel pass)"),
)
ALGO_BY_ID = {a.id: a for a in ALGORITHMS}
ALGO_BY_NAME = {a.name: a for a in ALGORITHMS}
ALGO_BY_KEY = {a.key: a for a in ALGORITHMS}

# Backwards-compatible name map (v1 used these three).
FILTER_NAMES = {a.id: a.name for a in ALGORITHMS}


def get_algorithm(algo):
    """Accept an id, key, display name or AlgorithmSpec."""
    if isinstance(algo, AlgorithmSpec):
        return algo
    if isinstance(algo, (int, np.integer)) and int(algo) in ALGO_BY_ID:
        return ALGO_BY_ID[int(algo)]
    if isinstance(algo, str):
        if algo in ALGO_BY_KEY:
            return ALGO_BY_KEY[algo]
        if algo in ALGO_BY_NAME:
            return ALGO_BY_NAME[algo]
    raise EngineError(f"Unknown algorithm: {algo!r}")


def normalize_params(algo, params=None):
    """
    Merge user parameters with the defaults and validate them.
    Raises ValueError with a user-friendly message on invalid input.
    """
    spec = get_algorithm(algo)
    merged = spec.defaults()
    if params:
        for k, v in params.items():
            if k in merged:
                merged[k] = v
    for p in spec.params:
        raw = merged[p.key]
        try:
            val = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"{p.label} must be a number.") from None
        if not np.isfinite(val):
            raise ValueError(f"{p.label} must be a finite number.")
        if p.kind in ("odd", "int"):
            if val != int(val):
                raise ValueError(f"{p.label} must be a whole number.")
            val = int(val)
            if p.kind == "odd" and val % 2 == 0:
                raise ValueError(f"{p.label} must be odd (3, 5, 7, ...).")
        if not p.minimum <= val <= p.maximum:
            raise ValueError(f"{p.label} must be between {p.minimum:g} and {p.maximum:g}.")
        merged[p.key] = val
    if spec.id == FILTER_CANNY and merged["low_thresh"] > merged["high_thresh"]:
        raise ValueError("Low threshold must not exceed the high threshold.")
    return merged


def validate_execution(threads, schedule, chunk):
    if not isinstance(threads, (int, np.integer)) or not 0 <= threads <= MAX_THREADS:
        raise ValueError(f"Threads must be a whole number between 0 and {MAX_THREADS}.")
    if schedule not in SCHEDULE_LABELS:
        raise ValueError("Schedule must be static, dynamic or guided.")
    if not isinstance(chunk, (int, np.integer)) or chunk < 0:
        raise ValueError("Chunk size must be a whole number >= 0 (0 = OpenMP default).")


# ---------------------------------------------------------------- ctypes
class IpParams(ctypes.Structure):
    _fields_ = [("ksize", ctypes.c_int), ("sigma", ctypes.c_float),
                ("median_size", ctypes.c_int), ("low_thresh", ctypes.c_float),
                ("high_thresh", ctypes.c_float), ("strength", ctypes.c_float)]


class IpResult(ctypes.Structure):
    _fields_ = [("total_seconds", ctypes.c_double), ("serial_seconds", ctypes.c_double),
                ("parallel_regions", ctypes.c_int)]


@dataclass
class RunResult:
    image: np.ndarray
    seconds: float
    serial_seconds: float
    parallel_regions: int


@dataclass
class CompareResult:
    sse: np.ndarray          # per channel sum of squared differences (uint64)
    samples_per_channel: int
    max_diff: int
    changed_pixels: int
    total_pixels: int
    diff_map: np.ndarray | None

    @property
    def mse_per_channel(self):
        return self.sse.astype(np.float64) / self.samples_per_channel

    @property
    def mse(self):
        return float(self.sse.sum()) / (self.samples_per_channel * len(self.sse))


def _library_candidates():
    env = os.environ.get("PDC_ENGINE_LIB")
    if env:
        yield env
    if sys.platform.startswith("win"):
        names = ["imgproc.dll", "libimgproc.dll"]
    elif sys.platform == "darwin":
        names = ["libimgproc.dylib"]
    else:
        names = ["libimgproc.so"]
    for name in names:
        yield os.path.join(BUILD_DIR, name)


BUILD_HELP = (
    "The C++/OpenMP engine library was not found in the 'build' folder.\n\n"
    "Build it first:\n"
    "  Windows (PowerShell):  .\\build_windows.bat\n"
    "      needs MinGW-w64 g++ (MSYS2 UCRT64: pacman -S mingw-w64-ucrt-x86_64-gcc)\n"
    "  Linux / macOS:         make\n")


def as_image(image):
    """Return a C-contiguous uint8 array and its (h, w, c)."""
    if image is None:
        raise EngineError("No image loaded.")
    img = np.ascontiguousarray(image, dtype=np.uint8)
    if img.ndim == 2:
        h, w = img.shape
        c = 1
    elif img.ndim == 3 and img.shape[2] in (1, 3, 4):
        h, w, c = img.shape
    else:
        raise EngineError(f"Unsupported image shape {img.shape} (need HxW, HxWx3 or HxWx4).")
    if h < 1 or w < 1:
        raise EngineError("Image is empty.")
    if h > MAX_DIM or w > MAX_DIM:
        raise EngineError(f"Image dimensions exceed the {MAX_DIM} pixel limit.")
    return img, h, w, c


class Engine:
    def __init__(self, path=None):
        candidates = [path] if path else list(_library_candidates())
        found = next((p for p in candidates if p and os.path.exists(p)), None)
        if not found:
            raise EngineNotBuiltError(BUILD_HELP)
        self.path = found
        self._dll_dir = None
        if sys.platform.startswith("win") and hasattr(os, "add_dll_directory"):
            # Lets Windows find dependent DLLs next to imgproc.dll (only needed if
            # the engine was linked dynamically against libgomp).
            self._dll_dir = os.add_dll_directory(os.path.dirname(os.path.abspath(found)))
        try:
            self.lib = ctypes.CDLL(found)
        except OSError as e:
            raise EngineNotBuiltError(
                f"Could not load {found}:\n{e}\n\n"
                "If you built with a dynamically linked OpenMP runtime, make sure "
                "libgomp-1.dll is next to the DLL or on PATH, or rebuild with "
                "build_windows.bat (static linking).") from e
        self._bind()

    def _bind(self):
        L = self.lib
        u8p = ctypes.POINTER(ctypes.c_uint8)
        u64p = ctypes.POINTER(ctypes.c_uint64)
        try:
            L.ip_run.argtypes = [u8p, u8p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                 ctypes.POINTER(IpParams), ctypes.c_int, ctypes.c_int,
                                 ctypes.c_int, ctypes.POINTER(IpResult)]
            L.ip_run.restype = ctypes.c_int
        except AttributeError as e:
            raise EngineNotBuiltError(
                "The engine library is from an older version (ip_run is missing).\n"
                "Rebuild it with build_windows.bat or make.") from e
        L.ip_apply_filter.argtypes = [u8p, u8p] + [ctypes.c_int] * 5 + [ctypes.c_float] + \
            [ctypes.c_int] * 3
        L.ip_apply_filter.restype = ctypes.c_double
        L.ip_default_params.argtypes = [ctypes.POINTER(IpParams)]
        L.ip_default_params.restype = None
        L.ip_validate_params.argtypes = [ctypes.c_int, ctypes.POINTER(IpParams)]
        L.ip_validate_params.restype = ctypes.c_int
        L.ip_histogram.argtypes = [u8p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                   u64p]
        L.ip_histogram.restype = ctypes.c_int
        L.ip_compare.argtypes = [u8p, u8p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                 u64p, ctypes.POINTER(ctypes.c_int), u64p, u8p]
        L.ip_compare.restype = ctypes.c_int
        L.ip_add_salt_pepper.argtypes = [u8p, u8p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                         ctypes.c_float, ctypes.c_uint32, ctypes.c_int]
        L.ip_add_salt_pepper.restype = ctypes.c_int
        for fn in ("ip_request_cancel", "ip_clear_cancel"):
            getattr(L, fn).argtypes = []
            getattr(L, fn).restype = None
        L.ip_progress.restype = ctypes.c_double
        for fn in ("ip_max_threads", "ip_num_procs", "ip_has_openmp", "ip_openmp_version",
                   "ip_filter_count"):
            getattr(L, fn).restype = ctypes.c_int
        for fn in ("ip_version", "ip_compiler"):
            getattr(L, fn).restype = ctypes.c_char_p
        L.ip_filter_name.argtypes = [ctypes.c_int]
        L.ip_filter_name.restype = ctypes.c_char_p
        L.ip_error_string.argtypes = [ctypes.c_int]
        L.ip_error_string.restype = ctypes.c_char_p

    # ------------------------------------------------------------ info
    @property
    def max_threads(self):
        return self.lib.ip_max_threads()

    @property
    def num_procs(self):
        return self.lib.ip_num_procs()

    @property
    def has_openmp(self):
        return bool(self.lib.ip_has_openmp())

    @property
    def openmp_version(self):
        v = self.lib.ip_openmp_version()
        return OPENMP_VERSIONS.get(v, str(v) if v else "none")

    @property
    def version(self):
        return self.lib.ip_version().decode()

    @property
    def compiler(self):
        return self.lib.ip_compiler().decode()

    def filter_name(self, fid):
        return self.lib.ip_filter_name(int(fid)).decode()

    @property
    def filter_count(self):
        return self.lib.ip_filter_count()

    # ------------------------------------------------------------ job control
    def cancel(self):
        self.lib.ip_request_cancel()

    def clear_cancel(self):
        self.lib.ip_clear_cancel()

    def progress(self):
        return float(self.lib.ip_progress())

    # ------------------------------------------------------------ processing
    @staticmethod
    def _ptr(a):
        return a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

    def _raise(self, rc, what="processing"):
        if rc == IP_ERR_CANCELLED:
            raise EngineCancelled("Operation cancelled.")
        if rc == IP_ERR_MEMORY:
            raise EngineMemoryError(f"Out of memory while {what} the image.")
        if rc == IP_ERR_ARGS:
            raise EngineError(f"The engine rejected the settings for {what} "
                              "(check parameters, thread count and image size).")
        msg = self.lib.ip_error_string(int(rc)).decode()
        raise EngineError(f"Engine error during {what}: {msg} (code {rc}).")

    def make_params(self, algo, params=None):
        values = normalize_params(algo, params)
        p = IpParams()
        self.lib.ip_default_params(ctypes.byref(p))
        for k, v in values.items():
            setattr(p, k, v)
        return p

    def run(self, image, algorithm, params=None, threads=0, schedule=SCHED_STATIC, chunk=0,
            out=None):
        """
        Run an algorithm on an HxW / HxWx3 / HxWx4 uint8 image.
        threads=0 -> sequential baseline, threads>0 -> OpenMP with that many threads.
        """
        spec = get_algorithm(algorithm)
        validate_execution(threads, schedule, chunk)
        img, h, w, c = as_image(image)
        p = self.make_params(spec, params)
        if out is None or out.shape != img.shape or out.dtype != np.uint8 or \
                not out.flags["C_CONTIGUOUS"] or np.may_share_memory(out, img):
            out = np.empty_like(img)
        res = IpResult()
        rc = self.lib.ip_run(self._ptr(img), self._ptr(out), w, h, c, spec.id, ctypes.byref(p),
                             int(threads), int(schedule), int(chunk), ctypes.byref(res))
        if rc != IP_OK:
            self._raise(rc)
        return RunResult(out, res.total_seconds, res.serial_seconds, res.parallel_regions)

    def apply(self, image, filt, threads=0, ksize=7, sigma=0.0, schedule=SCHED_STATIC, chunk=0,
              out=None):
        """v1-compatible API. Returns (output_image, seconds)."""
        spec = get_algorithm(filt)
        params = {}
        if "ksize" in spec.defaults():
            params["ksize"] = ksize
        if "sigma" in spec.defaults():
            params["sigma"] = sigma
        r = self.run(image, spec, params, threads, schedule, chunk, out)
        return r.image, r.seconds

    # ------------------------------------------------------------ analysis
    def histogram(self, image, threads=0):
        """Per-channel 256-bin histogram -> uint64 array of shape (channels, 256)."""
        img, h, w, c = as_image(image)
        hist = np.zeros((c, 256), dtype=np.uint64)
        rc = self.lib.ip_histogram(self._ptr(img), w, h, c, int(threads),
                                   hist.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)))
        if rc != IP_OK:
            self._raise(rc, "computing the histogram of")
        return hist

    def compare(self, a, b, threads=0, diff_map=True):
        img_a, h, w, c = as_image(a)
        img_b, h2, w2, c2 = as_image(b)
        if (h, w, c) != (h2, w2, c2):
            raise EngineError(f"Images must have the same size and channels "
                              f"({w}x{h}x{c} vs {w2}x{h2}x{c2}).")
        sse = np.zeros(c, dtype=np.uint64)
        mx = ctypes.c_int(0)
        changed = ctypes.c_uint64(0)
        dmap = np.empty((h, w), dtype=np.uint8) if diff_map else None
        rc = self.lib.ip_compare(self._ptr(img_a), self._ptr(img_b), w, h, c, int(threads),
                                 sse.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                                 ctypes.byref(mx), ctypes.byref(changed),
                                 self._ptr(dmap) if dmap is not None else None)
        if rc != IP_OK:
            self._raise(rc, "comparing")
        return CompareResult(sse, h * w, mx.value, changed.value, h * w, dmap)

    def add_salt_pepper(self, image, amount=0.05, seed=1, threads=0):
        img, h, w, c = as_image(image)
        if not 0.0 <= float(amount) <= 1.0:
            raise ValueError("Noise amount must be between 0 and 1.")
        out = np.empty_like(img)
        rc = self.lib.ip_add_salt_pepper(self._ptr(img), self._ptr(out), w, h, c, float(amount),
                                         int(seed) & 0xFFFFFFFF, int(threads))
        if rc != IP_OK:
            self._raise(rc, "adding noise to")
        return out


def make_test_image(size, seed=0, height=None):
    """
    Synthetic RGB test image (gradients, checkerboard, circles, noise).
    Built in horizontal strips so even 8000x8000 images use little extra memory.
    (Test-data generation only; it is not part of any measured algorithm.)
    """
    size = int(size)
    height = int(height) if height else size
    if size < 1 or height < 1:
        raise ValueError("Image size must be at least 1 pixel.")
    rng = np.random.default_rng(seed)
    out = np.empty((height, size, 3), dtype=np.uint8)
    ref = max(size, height)
    xs = np.arange(size, dtype=np.float32) / ref
    cells = max(ref // 16, 1)
    circles = [(0.70, 0.30, 0.15, (255, 230, 40)),
               (0.75, 0.75, 0.18, (30, 60, 220)),
               (0.30, 0.75, 0.12, (230, 40, 90))]
    strip = 512
    for y0 in range(0, height, strip):
        y1 = min(y0 + strip, height)
        y = (np.arange(y0, y1, dtype=np.float32) / ref)[:, None]
        x = xs[None, :]
        img = np.empty((y1 - y0, size, 3), dtype=np.float32)
        img[..., 0] = x * 255
        img[..., 1] = y * 255
        img[..., 2] = 128 + 127 * np.sin(12 * np.pi * x) * np.cos(12 * np.pi * y)
        check = ((np.arange(y0, y1) // cells)[:, None] + (np.arange(size) // cells)[None, :]) % 2
        img[check.astype(bool) & (x < 0.5)] *= 0.55
        for cx, cy, rad, col in circles:
            img[(x - cx) ** 2 + (y - cy) ** 2 < rad ** 2] = col
        img += rng.normal(0, 12, img.shape).astype(np.float32)
        out[y0:y1] = np.clip(img, 0, 255).astype(np.uint8)
    return out
