"""C++/OpenMP engine: correctness, sequential/parallel equivalence, boundaries,
validation, cancellation and the analysis helpers."""
import ctypes

import numpy as np
import pytest

import engine as eng
from conftest import random_image

ALGOS = [a.id for a in eng.ALGORITHMS]
SHAPES = [(1, 1), (1, 7), (7, 1), (2, 2), (3, 3), (17, 33), (64, 48)]
CHANNELS = [1, 3, 4]


# ---------------------------------------------------------------- info
def test_engine_info(engine):
    assert engine.has_openmp, "engine must be compiled with OpenMP (-fopenmp)"
    assert engine.openmp_version != "none"
    assert engine.max_threads >= 1 and engine.num_procs >= 1
    assert engine.filter_count == len(eng.ALGORITHMS)
    for a in eng.ALGORITHMS:
        assert engine.filter_name(a.id) == a.name
    assert "2.0" in engine.version


# ---------------------------------------------------------------- equivalence
@pytest.mark.parametrize("algo", ALGOS)
@pytest.mark.parametrize("c", CHANNELS)
@pytest.mark.parametrize("shape", SHAPES)
def test_parallel_equals_sequential(engine, rng, algo, c, shape):
    img = random_image(rng, *shape, c)
    seq = engine.run(img, algo, threads=0).image
    assert seq.shape == img.shape and seq.dtype == np.uint8
    for threads in (1, 2, 3, 8):
        for sched in (eng.SCHED_STATIC, eng.SCHED_DYNAMIC, eng.SCHED_GUIDED):
            for chunk in (0, 1, 5):
                par = engine.run(img, algo, threads=threads, schedule=sched, chunk=chunk).image
                assert np.array_equal(seq, par), (algo, c, shape, threads, sched, chunk)


@pytest.mark.parametrize("algo", ALGOS)
def test_large_image_equivalence_and_more_threads_than_rows(engine, algo):
    img = eng.make_test_image(300, seed=3, height=257)
    seq = engine.run(img, algo, threads=0).image
    for t in (engine.max_threads, 300):        # 300 threads > 257 rows
        assert np.array_equal(seq, engine.run(img, algo, threads=t,
                                              schedule=eng.SCHED_DYNAMIC).image)


@pytest.mark.parametrize("algo", ALGOS)
def test_alpha_channel_preserved(engine, rng, algo):
    img = random_image(rng, 20, 30, 4)
    out = engine.run(img, algo, threads=4).image
    assert np.array_equal(out[..., 3], img[..., 3])


@pytest.mark.parametrize("algo", ALGOS)
def test_input_not_modified(engine, rng, algo):
    img = random_image(rng, 25, 25, 3)
    before = img.copy()
    engine.run(img, algo, threads=4)
    assert np.array_equal(img, before)


# ---------------------------------------------------------------- known values
def _pad(img, r):
    return np.pad(img.astype(np.float64), ((r, r), (r, r), (0, 0)), mode="edge")


def _conv_ref(img, k):
    r = k.shape[0] // 2
    p = _pad(img, r)
    h, w = img.shape[:2]
    out = np.zeros(img.shape, dtype=np.float64)
    for dy in range(k.shape[0]):
        for dx in range(k.shape[1]):
            out += k[dy, dx] * p[dy:dy + h, dx:dx + w]
    return np.clip(np.floor(out + 0.5), 0, 255)


def test_negative_exact(engine, rng):
    img = random_image(rng, 13, 11, 3)
    assert np.array_equal(engine.run(img, eng.FILTER_NEGATIVE).image, 255 - img)


def test_grayscale_formula(engine, rng):
    img = random_image(rng, 16, 16, 3)
    out = engine.run(img, eng.FILTER_GRAYSCALE, threads=2).image
    f = img.astype(np.float32)
    y = np.float32(0.299) * f[..., 0] + np.float32(0.587) * f[..., 1] + np.float32(0.114) * f[..., 2]
    ref = np.clip(np.floor(y + np.float32(0.5)), 0, 255).astype(np.uint8)
    assert np.array_equal(out[..., 0], ref)
    assert np.array_equal(out[..., 0], out[..., 1]) and np.array_equal(out[..., 1], out[..., 2])


def test_gaussian_matches_reference(engine, rng):
    img = random_image(rng, 20, 24, 3)
    ks, sigma = 5, 1.2
    out = engine.run(img, eng.FILTER_GAUSS, {"ksize": ks, "sigma": sigma}, threads=3).image
    ax = np.arange(ks) - ks // 2
    k = np.exp(-(ax[:, None] ** 2 + ax[None, :] ** 2) / (2 * sigma ** 2))
    k /= k.sum()
    assert np.abs(out.astype(int) - _conv_ref(img, k)).max() <= 1


def test_sharpen_matches_reference(engine, rng):
    img = random_image(rng, 15, 19, 3)
    k = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float64)
    out = engine.run(img, eng.FILTER_SHARPEN, threads=2).image
    assert np.array_equal(out, _conv_ref(img, k).astype(np.uint8))


def test_emboss_matches_reference(engine, rng):
    img = random_image(rng, 12, 12, 3)
    s = 1.5
    k = s * np.array([[-1, -1, 0], [-1, 0, 1], [0, 1, 1]], dtype=np.float64)
    out = engine.run(img, eng.FILTER_EMBOSS, {"strength": s}, threads=2).image
    r = k.shape[0] // 2
    p = _pad(img, r)
    acc = sum(k[dy, dx] * p[dy:dy + 12, dx:dx + 12] for dy in range(3) for dx in range(3))
    ref = np.clip(np.floor(acc + 128 + 0.5), 0, 255)
    assert np.abs(out.astype(int) - ref).max() <= 1


def test_sobel_matches_reference(engine, rng):
    img = random_image(rng, 18, 22, 1)
    out = engine.run(img, eng.FILTER_EDGE, threads=2).image
    p = np.pad(img.astype(np.int64), 1, mode="edge")
    gx = (p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[1:-1, :-2] + p[2:, :-2])
    gy = (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[:-2, 1:-1] + p[:-2, 2:])
    ref = np.clip(np.floor(np.sqrt((gx * gx + gy * gy).astype(np.float32)) + 0.5), 0, 255)
    assert np.abs(out.astype(int) - ref.astype(int)).max() <= 1


def test_median_matches_reference(engine, rng):
    img = random_image(rng, 14, 17, 3)
    for k in (3, 5):
        out = engine.run(img, eng.FILTER_MEDIAN, {"median_size": k}, threads=4).image
        r = k // 2
        p = np.pad(img, ((r, r), (r, r), (0, 0)), mode="edge")
        win = np.stack([p[dy:dy + 14, dx:dx + 17] for dy in range(k) for dx in range(k)])
        ref = np.sort(win, axis=0)[win.shape[0] // 2]
        assert np.array_equal(out, ref), k


@pytest.mark.parametrize("algo,expected", [
    (eng.FILTER_GAUSS, 77), (eng.FILTER_SHARPEN, 77), (eng.FILTER_MEDIAN, 77),
    (eng.FILTER_EDGE, 0), (eng.FILTER_CANNY, 0), (eng.FILTER_EMBOSS, 128),
    (eng.FILTER_NEGATIVE, 178)])
def test_constant_image(engine, algo, expected):
    img = np.full((21, 19, 3), 77, dtype=np.uint8)
    assert np.all(engine.run(img, algo, threads=3).image == expected)


def test_median_removes_impulse_noise(engine):
    img = np.full((30, 30), 100, dtype=np.uint8)
    img[5, 5], img[20, 9], img[0, 0], img[29, 29] = 255, 0, 255, 0
    out = engine.run(img, eng.FILTER_MEDIAN, {"median_size": 3}, threads=2).image
    assert np.all(out == 100)


def test_canny_step_edge_is_thin(engine):
    img = np.zeros((40, 40), dtype=np.uint8)
    img[:, 20:] = 200
    out = engine.run(img, eng.FILTER_CANNY, {"low_thresh": 20, "high_thresh": 60}, threads=4).image
    cols = np.where(out.any(axis=0))[0]
    assert len(cols) >= 1 and all(17 <= c <= 22 for c in cols)
    per_row = (out > 0).sum(axis=1)
    assert np.all(per_row[3:-3] >= 1) and np.all(per_row <= 2)    # NMS keeps edges thin
    assert set(np.unique(out)) <= {0, 255}


def test_canny_thresholds(engine):
    img = eng.make_test_image(120, seed=5)
    none = engine.run(img, eng.FILTER_CANNY, {"low_thresh": 1999, "high_thresh": 2000}).image
    assert not none.any()
    lo = engine.run(img, eng.FILTER_CANNY, {"low_thresh": 10, "high_thresh": 30}).image
    hi = engine.run(img, eng.FILTER_CANNY, {"low_thresh": 60, "high_thresh": 150}).image
    assert (lo > 0).sum() > (hi > 0).sum() > 0


def test_canny_hysteresis_keeps_connected_weak_edges(engine):
    # One continuous vertical edge whose contrast fades from strong (top) to weak (bottom),
    # plus an isolated weak blob. (A T-junction is avoided on purpose: NMS legitimately
    # leaves a gap at corners, which would break 8-connectivity.)
    img = np.zeros((60, 60), dtype=np.uint8)
    ramp = np.linspace(200, 50, 56).astype(np.uint8)
    img[2:58, 30:] = ramp[:, None]
    img[40:52, 5:10] = 50                # isolated weak blob
    p = {"ksize": 3, "sigma": 0.8, "low_thresh": 40, "high_thresh": 500}
    out = engine.run(img, eng.FILTER_CANNY, p).image
    edge_rows = np.where(out[:, 27:33].any(axis=1))[0]
    assert edge_rows.min() <= 8 and edge_rows.max() >= 50     # weak lower part kept
    assert not out[36:58, 0:14].any()                         # isolated weak blob removed
    # with an unreachable high threshold there are no strong seeds -> nothing survives
    p["high_thresh"] = 1999
    assert not engine.run(img, eng.FILTER_CANNY, p).image.any()


def test_serial_section_reported_only_for_canny(engine):
    img = eng.make_test_image(200)
    for a in eng.ALGORITHMS:
        r = engine.run(img, a.id, threads=2)
        assert r.seconds > 0
        assert (r.serial_seconds > 0) == (a.id == eng.FILTER_CANNY), a.name
        assert 0 <= r.serial_seconds <= r.seconds


# ---------------------------------------------------------------- legacy API
@pytest.mark.parametrize("filt", [0, 1, 2])
def test_legacy_apply(engine, rng, filt):
    img = random_image(rng, 30, 30, 3)
    out, t = engine.apply(img, filt, threads=0, ksize=5)
    out2, t2 = engine.apply(img, filt, threads=4, ksize=5, schedule=eng.SCHED_GUIDED)
    assert t > 0 and t2 > 0 and np.array_equal(out, out2)


def test_out_buffer_reuse(engine, rng):
    img = random_image(rng, 30, 40, 3)
    buf = np.empty_like(img)
    r = engine.run(img, eng.FILTER_SHARPEN, out=buf)
    assert r.image is buf
    r2 = engine.run(img, eng.FILTER_SHARPEN, out=img)      # aliasing input -> new buffer
    assert r2.image is not img


# ---------------------------------------------------------------- validation
@pytest.mark.parametrize("algo,params", [
    (eng.FILTER_GAUSS, {"ksize": 4}), (eng.FILTER_GAUSS, {"ksize": 1}),
    (eng.FILTER_GAUSS, {"ksize": 33}), (eng.FILTER_GAUSS, {"sigma": -1}),
    (eng.FILTER_GAUSS, {"sigma": float("nan")}), (eng.FILTER_GAUSS, {"ksize": "abc"}),
    (eng.FILTER_GAUSS, {"ksize": 5.5}), (eng.FILTER_MEDIAN, {"median_size": 4}),
    (eng.FILTER_MEDIAN, {"median_size": 17}), (eng.FILTER_CANNY, {"low_thresh": 90, "high_thresh": 50}),
    (eng.FILTER_CANNY, {"high_thresh": 5000}), (eng.FILTER_EMBOSS, {"strength": 0}),
    (eng.FILTER_EMBOSS, {"strength": 11})])
def test_invalid_params_rejected(engine, rng, algo, params):
    img = random_image(rng, 8, 8, 3)
    with pytest.raises(ValueError):
        engine.run(img, algo, params)


@pytest.mark.parametrize("kw", [{"threads": -1}, {"threads": 5000}, {"schedule": 7},
                                {"chunk": -2}, {"threads": 2.5}])
def test_invalid_execution_settings(engine, rng, kw):
    with pytest.raises(ValueError):
        engine.run(random_image(rng, 8, 8, 3), eng.FILTER_GAUSS, **kw)


@pytest.mark.parametrize("bad", [None, np.zeros((4, 4, 2), np.uint8), np.zeros((0, 5, 3), np.uint8),
                                 np.zeros((3,), np.uint8)])
def test_invalid_images(engine, bad):
    with pytest.raises(eng.EngineError):
        engine.run(bad, eng.FILTER_GAUSS)


def test_unknown_algorithm(engine, rng):
    with pytest.raises(eng.EngineError):
        engine.run(random_image(rng, 4, 4, 3), 99)


def test_c_level_validation(engine, rng):
    """The C API validates on its own (it must not trust the Python layer)."""
    img = random_image(rng, 8, 8, 3)
    out = np.empty_like(img)
    p = engine.make_params(eng.FILTER_GAUSS)
    u8 = ctypes.POINTER(ctypes.c_uint8)
    L = engine.lib
    run = lambda i, o, w, h, c, f, t, s, ch: L.ip_run(  # noqa: E731
        i.ctypes.data_as(u8), o.ctypes.data_as(u8), w, h, c, f, ctypes.byref(p), t, s, ch, None)
    assert run(img, out, 8, 8, 3, 0, 0, 0, 0) == eng.IP_OK
    assert run(img, img, 8, 8, 3, 0, 0, 0, 0) == eng.IP_ERR_ARGS          # in == out
    assert run(img, out, 0, 8, 3, 0, 0, 0, 0) == eng.IP_ERR_ARGS          # width 0
    assert run(img, out, 8, 8, 2, 0, 0, 0, 0) == eng.IP_ERR_ARGS          # 2 channels
    assert run(img, out, 8, 8, 3, 42, 0, 0, 0) == eng.IP_ERR_ARGS         # bad filter
    assert run(img, out, 8, 8, 3, 0, -1, 0, 0) == eng.IP_ERR_ARGS         # bad threads
    assert run(img, out, 8, 8, 3, 0, 2, 9, 0) == eng.IP_ERR_ARGS          # bad schedule
    p.ksize = 4
    assert run(img, out, 8, 8, 3, 1, 0, 0, 0) == eng.IP_ERR_ARGS          # even kernel
    assert L.ip_apply_filter(img.ctypes.data_as(u8), img.ctypes.data_as(u8), 8, 8, 3, 0, 7,
                             0.0, 0, 0, 0) == eng.IP_ERR_ARGS


def test_memory_error_is_reported(engine, rng, monkeypatch):
    """IP_ERR_MEMORY from the engine becomes EngineMemoryError (a MemoryError)."""
    real = engine.lib

    class FakeLib:
        def __getattr__(self, name):
            return getattr(real, name)

        @staticmethod
        def ip_run(*a):
            return eng.IP_ERR_MEMORY

    monkeypatch.setattr(engine, "lib", FakeLib())
    with pytest.raises(MemoryError):
        engine.run(random_image(rng, 8, 8, 3), eng.FILTER_GAUSS)


# ---------------------------------------------------------------- job control
def test_cancel_and_progress(engine):
    img = eng.make_test_image(256)
    engine.clear_cancel()
    engine.run(img, eng.FILTER_CANNY, threads=2)
    assert engine.progress() == pytest.approx(1.0)
    engine.cancel()
    try:
        with pytest.raises(eng.EngineCancelled):
            engine.run(img, eng.FILTER_GAUSS, threads=2)
    finally:
        engine.clear_cancel()
    assert engine.run(img, eng.FILTER_GAUSS, threads=2).seconds > 0


def test_cancel_during_run(engine):
    import threading
    img = eng.make_test_image(1500)
    engine.clear_cancel()
    timer = threading.Timer(0.05, engine.cancel)
    timer.start()
    try:
        with pytest.raises(eng.EngineCancelled):
            engine.run(img, eng.FILTER_GAUSS, {"ksize": 31}, threads=0)
    finally:
        timer.cancel()
        engine.clear_cancel()


# ---------------------------------------------------------------- analysis helpers
@pytest.mark.parametrize("c", CHANNELS)
@pytest.mark.parametrize("threads", [0, 1, 5])
def test_histogram(engine, rng, c, threads):
    img = random_image(rng, 37, 29, c)
    h = engine.histogram(img, threads)
    flat = img.reshape(-1, c)
    for ch in range(c):
        assert np.array_equal(h[ch], np.bincount(flat[:, ch], minlength=256))


@pytest.mark.parametrize("threads", [0, 3])
def test_compare(engine, rng, threads):
    a = random_image(rng, 31, 27, 3)
    b = a.copy()
    b[3, 4, 1] = (int(b[3, 4, 1]) + 40) % 256
    b[10, 2] = 255 - b[10, 2]
    r = engine.compare(a, b, threads)
    d = a.astype(np.int64) - b
    assert np.array_equal(r.sse, (d * d).reshape(-1, 3).sum(axis=0).astype(np.uint64))
    assert r.max_diff == np.abs(d).max()
    assert r.changed_pixels == np.count_nonzero(np.abs(d).max(axis=2))
    assert np.array_equal(r.diff_map, np.abs(d).max(axis=2))
    assert r.mse == pytest.approx(np.mean(d.astype(float) ** 2))
    same = engine.compare(a, a, threads)
    assert same.mse == 0 and same.max_diff == 0 and same.changed_pixels == 0


def test_compare_shape_mismatch(engine, rng):
    with pytest.raises(eng.EngineError):
        engine.compare(random_image(rng, 5, 5, 3), random_image(rng, 5, 6, 3))


def test_salt_pepper(engine):
    img = np.full((200, 200, 3), 128, np.uint8)
    a = engine.add_salt_pepper(img, 0.1, seed=3, threads=0)
    b = engine.add_salt_pepper(img, 0.1, seed=3, threads=7)
    assert np.array_equal(a, b)                                        # thread independent
    frac = np.mean(np.any(a != 128, axis=2))
    assert 0.08 < frac < 0.12
    assert set(np.unique(a)) <= {0, 128, 255}
    assert np.array_equal(engine.add_salt_pepper(img, 0.0), img)
    with pytest.raises(ValueError):
        engine.add_salt_pepper(img, 1.5)
