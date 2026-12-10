"""
benchmark.py - Experiment runners and the experiment data model.

Methodology (applies to every experiment)
-----------------------------------------
* The sequential baseline is threads = 0: a plain C++ loop with no OpenMP
  region. "1 thread" is a separate measurement: an OpenMP region with one
  thread, which includes the OpenMP runtime overhead.
* Every configuration gets `warmup` untimed runs first (page faults, caches,
  thread-pool creation), then `reps` timed runs. Times are measured inside the
  C++ engine with std::chrono::steady_clock, so Python overhead is excluded.
* All statistics (min / mean / median / max / sample std) are kept. Speedup
  and efficiency use the selected basis (median by default - robust to
  outliers caused by OS noise).
* Every parallel output is compared with the sequential output (exact,
  integer comparison in C++).
* Scheduling experiments interleave configurations round-robin (rep loop
  outside, configuration loop inside) so slow drifts such as thermal
  throttling affect every schedule equally.
"""
from __future__ import annotations

import csv
import datetime as _dt
import json
import math
import os
from dataclasses import asdict, dataclass, field

import engine as eng
from utils.metrics import (TimingStats, efficiency, fit_parallel_fraction, karp_flatt, speedup,
                           timing_stats)

RESULTS_DIR = os.path.join(eng.ROOT, "results")
EXPERIMENTS_DIR = os.path.join(RESULTS_DIR, "experiments")

KIND_SCALING = "thread_scaling"
KIND_SCHEDULING = "scheduling"
KIND_TITLES = {KIND_SCALING: "Thread-scaling benchmark", KIND_SCHEDULING: "Scheduling comparison"}
BASES = ("median", "mean", "min")


# ---------------------------------------------------------------- helpers
def parse_int_list(text, name="Value", lo=1, hi=1_000_000):
    """'1, 2,4' -> [1, 2, 4] (sorted, unique) with friendly validation errors."""
    items = [t for t in str(text).replace(";", ",").replace(" ", ",").split(",") if t]
    if not items:
        raise ValueError(f"{name}: enter at least one value, e.g. 1,2,4,8")
    vals = set()
    for t in items:
        try:
            v = int(t)
        except ValueError:
            raise ValueError(f"{name}: '{t}' is not a whole number.") from None
        if not lo <= v <= hi:
            raise ValueError(f"{name}: {v} is outside the allowed range {lo}-{hi}.")
        vals.add(v)
    return sorted(vals)


def default_thread_counts(max_threads):
    """1, 2, 4, 8, ... up to and including the number of logical processors."""
    out, t = [], 1
    while t < max_threads:
        out.append(t)
        t *= 2
    out.append(max_threads)
    return sorted(set(out))


def now_iso():
    return _dt.datetime.now().replace(microsecond=0).isoformat(sep=" ")


# ---------------------------------------------------------------- data model
@dataclass
class Measurement:
    algorithm: str
    algorithm_id: int
    params: dict
    image: str
    width: int
    height: int
    channels: int
    mode: str                 # "sequential" | "parallel"
    threads: int              # 0 for the sequential baseline
    schedule: str | None
    chunk: int | None
    warmup: int
    times: list = field(default_factory=list)
    serial_times: list = field(default_factory=list)
    correct: bool | None = None
    max_diff: int | None = None

    @property
    def stats(self) -> TimingStats:
        return timing_stats(self.times)

    @property
    def is_sequential(self):
        return self.mode == "sequential"

    @property
    def group(self):
        return (self.algorithm, self.image)

    @property
    def config_label(self):
        if self.is_sequential:
            return "Sequential"
        ch = "default" if not self.chunk else str(self.chunk)
        return f"{self.threads}T {self.schedule} (chunk {ch})"

    @property
    def serial_median(self):
        if not self.serial_times:
            return 0.0
        s = sorted(self.serial_times)
        n = len(s)
        return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


@dataclass
class Experiment:
    kind: str
    config: dict
    system: dict
    created: str = field(default_factory=now_iso)
    finished: str | None = None
    cancelled: bool = False
    measurements: list = field(default_factory=list)
    basis: str = "median"

    # ------------------------------------------------------------ queries
    @property
    def title(self):
        return KIND_TITLES.get(self.kind, self.kind)

    def groups(self):
        """Ordered {(algorithm, image): {"seq": Measurement|None, "par": [Measurement]}}."""
        out = {}
        for m in self.measurements:
            g = out.setdefault(m.group, {"seq": None, "par": []})
            if m.is_sequential:
                g["seq"] = m
            else:
                g["par"].append(m)
        return out

    def baseline(self, m):
        return self.groups().get(m.group, {}).get("seq")

    def time(self, m, basis=None):
        return m.stats.get(basis or self.basis)

    def speedup(self, m, basis=None):
        seq = self.baseline(m)
        if seq is None:
            return float("nan")
        basis = basis or self.basis
        return speedup(seq.stats.get(basis), m.stats.get(basis))

    def efficiency(self, m, basis=None):
        if m.is_sequential:
            return float("nan")
        return efficiency(self.speedup(m, basis), m.threads)

    def best(self, group_key):
        """Fastest parallel configuration in a group (lowest time on the basis)."""
        par = self.groups().get(group_key, {}).get("par", [])
        return min(par, key=lambda m: self.time(m)) if par else None

    def amdahl(self, group_key, schedule=None):
        """Fit P for one group (thread-scaling experiments)."""
        par = [m for m in self.groups().get(group_key, {}).get("par", [])
               if schedule is None or m.schedule == schedule]
        n = [m.threads for m in par]
        s = [self.speedup(m) for m in par]
        fit = fit_parallel_fraction(n, s)
        kf = [(m.threads, karp_flatt(self.speedup(m), m.threads)) for m in par if m.threads > 1]
        return fit, list(zip(n, s)), kf

    def all_correct(self):
        par = [m for m in self.measurements if not m.is_sequential]
        return all(m.correct for m in par) if par else None

    # ------------------------------------------------------------ export
    CSV_FIELDS = ["experiment", "created", "algorithm", "params", "image", "width", "height",
                  "channels", "mode", "threads", "schedule", "chunk", "warmup", "reps",
                  "min_s", "mean_s", "median_s", "max_s", "std_s", "cv",
                  "speedup_median", "speedup_mean", "speedup_min", "efficiency_median",
                  "serial_section_median_s", "output_matches_sequential", "max_abs_diff"]

    def csv_rows(self):
        for m in self.measurements:
            st = m.stats
            seq = m.is_sequential
            yield {
                "experiment": self.kind, "created": self.created, "algorithm": m.algorithm,
                "params": json.dumps(m.params, sort_keys=True), "image": m.image,
                "width": m.width, "height": m.height, "channels": m.channels, "mode": m.mode,
                "threads": "sequential" if seq else m.threads,
                "schedule": "" if seq else m.schedule,
                "chunk": "" if seq else (m.chunk or 0), "warmup": m.warmup, "reps": st.n,
                "min_s": f"{st.min:.6f}", "mean_s": f"{st.mean:.6f}",
                "median_s": f"{st.median:.6f}", "max_s": f"{st.max:.6f}",
                "std_s": f"{st.std:.6f}", "cv": f"{st.cv:.4f}",
                "speedup_median": _f(self.speedup(m, "median")),
                "speedup_mean": _f(self.speedup(m, "mean")),
                "speedup_min": _f(self.speedup(m, "min")),
                "efficiency_median": "" if seq else _f(self.efficiency(m, "median")),
                "serial_section_median_s": f"{m.serial_median:.6f}",
                "output_matches_sequential": "" if seq else m.correct,
                "max_abs_diff": "" if seq else m.max_diff,
            }

    def to_csv(self, path):
        write_csv(path, [self])

    def to_dict(self):
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d):
        ms = [Measurement(**m) for m in d.get("measurements", [])]
        return cls(kind=d["kind"], config=d.get("config", {}), system=d.get("system", {}),
                   created=d.get("created", ""), finished=d.get("finished"),
                   cancelled=d.get("cancelled", False), measurements=ms,
                   basis=d.get("basis", "median"))

    def save_json(self, directory=None):
        directory = directory or EXPERIMENTS_DIR      # resolved at call time
        os.makedirs(directory, exist_ok=True)
        stamp = self.created.replace(":", "").replace("-", "").replace(" ", "_")
        path = os.path.join(directory, f"{self.kind}_{stamp}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=1)
        return path


def _f(v):
    return "" if v is None or not math.isfinite(v) else f"{v:.4f}"


def write_csv(path, experiments):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=Experiment.CSV_FIELDS)
        w.writeheader()
        for exp in experiments:
            for row in exp.csv_rows():
                w.writerow(row)


def load_latest(kind, directory=None):
    """Most recent saved experiment of a kind (or None). Only real saved runs."""
    directory = directory or EXPERIMENTS_DIR
    if not os.path.isdir(directory):
        return None
    files = sorted(f for f in os.listdir(directory) if f.startswith(kind) and f.endswith(".json"))
    for name in reversed(files):
        try:
            with open(os.path.join(directory, name), encoding="utf-8") as fh:
                exp = Experiment.from_dict(json.load(fh))
            if exp.measurements:
                return exp
        except Exception:
            continue
    return None


def load_experiment(path):
    with open(path, encoding="utf-8") as fh:
        return Experiment.from_dict(json.load(fh))


# ---------------------------------------------------------------- runners
class NullContext:
    """Minimal context used when running without the GUI (tests / scripts)."""

    def __init__(self):
        self._cancel = False

    def cancelled(self):
        return self._cancel

    def cancel(self):
        self._cancel = True

    def progress(self, fraction, text=""):
        pass

    def emit(self, kind, payload):
        pass


class _Counter:
    def __init__(self, ctx, total):
        self.ctx, self.total, self.done = ctx, max(total, 1), 0

    def step(self, text):
        self.done += 1
        self.ctx.progress(min(self.done / self.total, 1.0), text)


def _image_jobs(cfg):
    """Yield (label, image) lazily so large synthetic images are generated one at a time."""
    for n in cfg.get("sizes", []):
        yield f"{n}x{n}", (lambda n=n: eng.make_test_image(n))
    if cfg.get("image") is not None:
        img = cfg["image"]
        h, w = img.shape[:2]
        yield cfg.get("image_label") or f"Loaded {w}x{h}", (lambda img=img: img)


def _shape(img):
    h, w = img.shape[:2]
    return w, h, (1 if img.ndim == 2 else img.shape[2])


def _verify(engine, seq_out, par_out):
    r = engine.compare(seq_out, par_out, threads=0, diff_map=False)
    return r.max_diff == 0, int(r.max_diff)


def run_thread_scaling(engine, cfg, ctx=None, system=None):
    """
    cfg keys: algorithms [ids], params {id: dict}, sizes [N], image (ndarray|None),
              image_label, threads [N], schedule (str), chunk (int), reps, warmup
    Emits ("measurement", (experiment, measurement)) as each configuration finishes.
    """
    ctx = ctx or NullContext()
    algos = [eng.get_algorithm(a) for a in cfg["algorithms"]]
    threads = list(cfg["threads"])
    reps, warmup = int(cfg.get("reps", 5)), int(cfg.get("warmup", 1))
    sched_name = cfg.get("schedule", "static")
    sched = eng.SCHEDULE_NAMES[sched_name]
    chunk = int(cfg.get("chunk", 0))
    if reps < 1 or warmup < 0:
        raise ValueError("Repetitions must be >= 1 and warm-up runs >= 0.")
    params = {a.id: eng.normalize_params(a, cfg.get("params", {}).get(a.id)) for a in algos}
    n_images = len(cfg.get("sizes", [])) + (1 if cfg.get("image") is not None else 0)
    if not n_images or not algos or not threads:
        raise ValueError("Select at least one algorithm, image and thread count.")

    public_cfg = {k: v for k, v in cfg.items() if k not in ("image",)}
    public_cfg["algorithms"] = [a.name for a in algos]
    public_cfg["params"] = {a.name: params[a.id] for a in algos}
    exp = Experiment(KIND_SCALING, public_cfg, system or {})
    counter = _Counter(ctx, n_images * len(algos) * (1 + len(threads)) * (reps + warmup))
    engine.clear_cancel()
    try:
        for label, make in _image_jobs(cfg):
            if ctx.cancelled():
                raise eng.EngineCancelled()
            ctx.progress(counter.done / counter.total, f"Preparing {label} image...")
            img = make()
            w, h, c = _shape(img)
            seq_out = None
            par_out = None
            for a in algos:
                configs = [(0, None)] + [(t, sched_name) for t in threads]
                for t, sname in configs:
                    m = Measurement(a.name, a.id, params[a.id], label, w, h, c,
                                    "sequential" if t == 0 else "parallel", t, sname,
                                    None if t == 0 else chunk, warmup)
                    what = "sequential baseline" if t == 0 else f"{t} thread(s), {sname}"
                    for i in range(warmup + reps):
                        if ctx.cancelled():
                            raise eng.EngineCancelled()
                        out = seq_out if t == 0 else par_out
                        r = engine.run(img, a.id, params[a.id], threads=t,
                                       schedule=sched if t else 0, chunk=chunk if t else 0,
                                       out=out)
                        if t == 0:
                            seq_out = r.image
                        else:
                            par_out = r.image
                        if i >= warmup:
                            m.times.append(r.seconds)
                            m.serial_times.append(r.serial_seconds)
                        tag = "warm-up" if i < warmup else f"run {i - warmup + 1}/{reps}"
                        counter.step(f"{a.name} · {label} · {what} · {tag}")
                    if t > 0:
                        m.correct, m.max_diff = _verify(engine, seq_out, par_out)
                    exp.measurements.append(m)
                    ctx.emit("measurement", (exp, m))
            del img, seq_out, par_out
    except eng.EngineCancelled:
        exp.cancelled = True
    exp.finished = now_iso()
    return exp


def run_scheduling(engine, cfg, ctx=None, system=None):
    """
    cfg keys: algorithm (id), params (dict), size (N) or image (ndarray) + image_label,
              threads (int), schedules [names], chunks [ints], reps, warmup
    """
    ctx = ctx or NullContext()
    a = eng.get_algorithm(cfg["algorithm"])
    params = eng.normalize_params(a, cfg.get("params"))
    threads = int(cfg["threads"])
    schedules = list(cfg.get("schedules", ["static", "dynamic", "guided"]))
    chunks = list(cfg.get("chunks", [0]))
    reps, warmup = int(cfg.get("reps", 5)), int(cfg.get("warmup", 1))
    if threads < 1:
        raise ValueError("Scheduling comparison needs at least 1 thread.")
    if reps < 1 or warmup < 0:
        raise ValueError("Repetitions must be >= 1 and warm-up runs >= 0.")
    if cfg.get("image") is not None:
        img = cfg["image"]
        h0, w0 = img.shape[:2]
        label = cfg.get("image_label") or f"Loaded {w0}x{h0}"
    else:
        n = int(cfg["size"])
        ctx.progress(0.0, f"Preparing {n}x{n} image...")
        img = eng.make_test_image(n)
        label = f"{n}x{n}"
    w, h, c = _shape(img)

    public_cfg = {k: v for k, v in cfg.items() if k != "image"}
    public_cfg["algorithm"] = a.name
    public_cfg["params"] = params
    exp = Experiment(KIND_SCHEDULING, public_cfg, system or {})
    configs = [Measurement(a.name, a.id, params, label, w, h, c, "sequential", 0, None, None,
                           warmup)]
    for s in schedules:
        for ch in chunks:
            configs.append(Measurement(a.name, a.id, params, label, w, h, c, "parallel", threads,
                                       s, ch, warmup))
    counter = _Counter(ctx, len(configs) * (reps + warmup))
    engine.clear_cancel()
    seq_out = par_out = None

    def run_one(m):
        nonlocal seq_out, par_out
        out = seq_out if m.is_sequential else par_out
        r = engine.run(img, a.id, params, threads=m.threads,
                       schedule=eng.SCHEDULE_NAMES[m.schedule] if m.schedule else 0,
                       chunk=m.chunk or 0, out=out)
        if m.is_sequential:
            seq_out = r.image
        else:
            par_out = r.image
        return r

    try:
        # Warm-up every configuration first (sequential baseline first).
        for m in configs:
            for _ in range(warmup):
                if ctx.cancelled():
                    raise eng.EngineCancelled()
                run_one(m)
                counter.step(f"Warm-up · {m.config_label}")
        # Round-robin timed repetitions.
        for rep in range(reps):
            for m in configs:
                if ctx.cancelled():
                    raise eng.EngineCancelled()
                r = run_one(m)
                m.times.append(r.seconds)
                m.serial_times.append(r.serial_seconds)
                if not m.is_sequential and m.correct is None:
                    m.correct, m.max_diff = _verify(engine, seq_out, par_out)
                counter.step(f"Round {rep + 1}/{reps} · {m.config_label}")
            ctx.emit("round", rep + 1)
    except eng.EngineCancelled:
        exp.cancelled = True
    # Keep only configurations that completed at least one timed repetition, and
    # trim to a common number of repetitions so the comparison stays fair.
    done = [m for m in configs if m.times]
    if done:
        k = min(len(m.times) for m in done)
        for m in done:
            del m.times[k:]
            del m.serial_times[k:]
    exp.measurements = done
    exp.finished = now_iso()
    return exp
