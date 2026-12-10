"""
report_generator.py - Academic PDF experiment report (matplotlib PdfPages).

Only real measurements from saved / just-run experiments are used. Every
observation sentence is derived from those numbers by explicit rules, and
theoretical values (Amdahl, ideal speedup) are labelled as such. Uses the
object-oriented matplotlib API (no pyplot), so it is safe to run in a
background thread.
"""
from __future__ import annotations

import datetime as _dt
import math
import textwrap

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from utils import charts
from utils.metrics import amdahl_limit, fmt_pct, fmt_time, fmt_x

PROJECT_TITLE = "Parallel Image Processing and Convolution Filtering Using OpenMP"
COURSE = "Parallel and Distributed Computing (PDC) — Semester Project"
TEAM = [("Hasnain Aziz", "23K-0905", "OpenMP parallelisation & performance engine"),
        ("Kabir Raj", "23K-0702", "Image-processing functionality"),
        ("Sabihuddin", "23K-0872", "GUI and integration")]

PAGE_W, PAGE_H = 8.27, 11.69          # A4 in inches
MARGIN = 0.75
TEXT = "#111111"
MUTED = "#555555"
ACCENT = "#1f5fbf"
RULE = "#cccccc"


# ======================================================================
# Observations (rule-based, from measured data only)
# ======================================================================
def scaling_observations(exp, system=None):
    obs = []
    if exp is None or not exp.measurements:
        return obs
    system = system or exp.system or {}
    logical = system.get("logical_processors")
    physical = system.get("physical_cores")
    groups = exp.groups()
    best_by_group = {}
    for key, g in groups.items():
        seq, par = g["seq"], sorted(g["par"], key=lambda m: m.threads)
        if not seq or not par:
            continue
        name = f"{key[0]} on {key[1]}"
        best = exp.best(key)
        sb = exp.speedup(best)
        best_by_group[key] = (best, sb)
        obs.append(f"{name}: the best measured speedup was {sb:.2f}× with {best.threads} "
                   f"threads ({fmt_time(exp.time(best))} vs {fmt_time(exp.time(seq))} "
                   f"sequential, efficiency {fmt_pct(exp.efficiency(best))}).")
        one = next((m for m in par if m.threads == 1), None)
        if one:
            ov = exp.time(one) / exp.time(seq) - 1.0
            if ov > 0:
                obs.append(f"{name}: a one-thread OpenMP run was {ov * 100:.1f}% slower than the "
                           "sequential baseline — the cost of the OpenMP runtime (team set-up, "
                           "scheduling, barriers) without any parallel gain.")
            else:
                obs.append(f"{name}: a one-thread OpenMP run was {-ov * 100:.1f}% faster than "
                           "the sequential baseline; with identical work this reflects measurement "
                           "noise / CPU frequency and cache effects, not a parallel gain.")
        low = next((m for m in par if m.threads > 1 and exp.efficiency(m) < 0.5), None)
        if low:
            obs.append(f"{name}: parallel efficiency first fell below 50% at {low.threads} "
                       f"threads ({fmt_pct(exp.efficiency(low))}).")
        if len(par) >= 2:
            last, prev = par[-1], par[-2]
            if exp.speedup(last) < exp.speedup(prev):
                obs.append(f"{name}: increasing from {prev.threads} to {last.threads} threads "
                           f"reduced the speedup ({exp.speedup(prev):.2f}× → "
                           f"{exp.speedup(last):.2f}×).")
        fit, _, _ = exp.amdahl(key)
        if fit.valid and math.isfinite(fit.p):
            lim = amdahl_limit(fit.p)
            lim_s = "unbounded" if math.isinf(lim) else f"{lim:.1f}×"
            obs.append(f"{name}: fitting Amdahl's law to the measured speedups gives an estimated "
                       f"parallel fraction P ≈ {fit.p:.3f} (R² = {fit.r2:.2f}); under that "
                       f"model the theoretical speedup limit is {lim_s}. This is a model-based "
                       "estimate, not a measurement.")
        if seq.serial_median > 0:
            frac = seq.serial_median / exp.time(seq, "median")
            obs.append(f"{name}: the inherently sequential hysteresis stage took "
                       f"{fmt_time(seq.serial_median)} ({frac * 100:.1f}% of the sequential run) "
                       "— a directly measured serial fraction.")
    if len({k[0] for k in best_by_group}) > 1:
        by_algo = {}
        for (algo, _), (_, s) in best_by_group.items():
            by_algo[algo] = max(by_algo.get(algo, 0), s)
        top = max(by_algo, key=by_algo.get)
        bottom = min(by_algo, key=by_algo.get)
        obs.append(f"Across algorithms, {top} scaled best (up to {by_algo[top]:.2f}×) and "
                   f"{bottom} scaled least (up to {by_algo[bottom]:.2f}×). Algorithms with "
                   "more arithmetic per pixel usually scale better than memory-bound ones.")
    by_algo_sizes = {}
    for (algo, _), (best, s) in best_by_group.items():
        by_algo_sizes.setdefault(algo, []).append((best.width * best.height, s))
    for algo, vals in by_algo_sizes.items():
        if len(vals) >= 2:
            vals.sort()
            (p0, s0), (p1, s1) = vals[0], vals[-1]
            trend = "higher" if s1 > s0 else "lower"
            obs.append(f"{algo}: the largest image ({p1 / 1e6:.1f} MP) reached a {trend} best "
                       f"speedup than the smallest ({p0 / 1e6:.1f} MP): {s1:.2f}× vs "
                       f"{s0:.2f}×.")
    if logical and physical and logical > physical:
        obs.append(f"The machine reports {physical} physical cores and {logical} logical "
                   "processors, so thread counts above the physical core count rely on "
                   "simultaneous multithreading or slower efficiency cores and cannot be "
                   "expected to scale linearly.")
    if logical:
        over = [m for m in exp.measurements if not m.is_sequential and m.threads > logical]
        if over:
            obs.append(f"{len(over)} measurement(s) used more threads than the {logical} logical "
                       "processors (oversubscription).")
    cvs = [m.stats.cv for m in exp.measurements if m.stats.n > 1]
    if cvs:
        worst = max(cvs)
        obs.append(f"Run-to-run variation was at most {worst * 100:.1f}% (coefficient of "
                   "variation)" + (" — high, so results should be repeated with more "
                                   "repetitions on an idle machine." if worst > 0.10 else "."))
    ok = exp.all_correct()
    if ok is True:
        obs.append("Every parallel output was bit-for-bit identical to the sequential output.")
    elif ok is False:
        bad = [m for m in exp.measurements if not m.is_sequential and not m.correct]
        obs.append(f"WARNING: {len(bad)} parallel output(s) differed from the sequential output.")
    if exp.cancelled:
        obs.append("Note: the benchmark was stopped early, so the results are incomplete.")
    return obs


def scheduling_observations(exp):
    obs = []
    if exp is None:
        return obs
    par = [m for m in exp.measurements if not m.is_sequential]
    if not par:
        return obs
    seq = next((m for m in exp.measurements if m.is_sequential), None)
    best = min(par, key=exp.time)
    worst = max(par, key=exp.time)
    obs.append(f"Fastest configuration: {best.schedule} schedule, chunk "
               f"{best.chunk or 'default'} ({fmt_time(exp.time(best))}"
               + (f", speedup {exp.speedup(best):.2f}×" if seq else "") + ").")
    spread = exp.time(worst) / exp.time(best) - 1
    obs.append(f"Slowest configuration: {worst.schedule}, chunk {worst.chunk or 'default'} "
               f"({fmt_time(exp.time(worst))}), {spread * 100:.1f}% slower than the fastest.")
    per_sched = {}
    for m in par:
        if m.schedule not in per_sched or exp.time(m) < exp.time(per_sched[m.schedule]):
            per_sched[m.schedule] = m
    if len(per_sched) > 1:
        parts = [f"{s} {fmt_time(exp.time(m))}" for s, m in per_sched.items()]
        obs.append("Best time per schedule: " + ", ".join(parts) + ".")
    for s in per_sched:
        small = [m for m in par if m.schedule == s and m.chunk == 1]
        if small and s in ("dynamic", "guided"):
            dflt = [m for m in par if m.schedule == s and not m.chunk]
            if dflt:
                d = exp.time(small[0]) / exp.time(dflt[0]) - 1
                obs.append(f"{s} with chunk 1 was {abs(d) * 100:.1f}% "
                           f"{'slower' if d > 0 else 'faster'} than {s} with the default chunk "
                           "(per-chunk scheduling overhead vs load balance).")
    ok = all(m.correct for m in par)
    obs.append("All schedules produced output identical to the sequential baseline."
               if ok else "WARNING: some schedules produced output that differs from the "
                          "sequential baseline.")
    if exp.cancelled:
        obs.append("Note: the comparison was stopped early; all configurations were trimmed "
                   "to the same number of completed repetitions.")
    return obs


def conclusion(scaling, sched):
    parts = []
    if scaling is not None and scaling.measurements:
        best = None
        for key in scaling.groups():
            b = scaling.best(key)
            if b and (best is None or scaling.speedup(b) > scaling.speedup(best[1])):
                best = (key, b)
        if best:
            (algo, img), m = best
            s = (f"The OpenMP row-parallel implementation achieved a maximum measured speedup "
                 f"of {scaling.speedup(m):.2f}× ({algo}, {img}, {m.threads} threads) over "
                 "the sequential baseline")
            s += (", with output identical to the sequential version." if scaling.all_correct()
                  else ", but some parallel outputs differed from the sequential version.")
            parts.append(s)
            parts.append("Speedup grows sub-linearly with the thread count: efficiency declines "
                         "as threads are added because of memory bandwidth limits, the OpenMP "
                         "runtime overhead, sequential parts of the work and, on this machine, "
                         "the difference between physical cores and logical processors."
                         if any(scaling.efficiency(x) < 0.9 for x in scaling.measurements
                                if not x.is_sequential) else
                         "Efficiency stayed above 90% for every measured thread count.")
    if sched is not None and any(not m.is_sequential for m in sched.measurements):
        par = [m for m in sched.measurements if not m.is_sequential]
        b = min(par, key=sched.time)
        parts.append(f"For {par[0].algorithm} with {par[0].threads} threads the {b.schedule} "
                     f"schedule (chunk {b.chunk or 'default'}) was the fastest of the "
                     f"{len(par)} scheduling configurations tested.")
    if not parts:
        parts.append("No experiments were included in this report.")
    return " ".join(parts)


# ======================================================================
# Simple flowing PDF layout
# ======================================================================
class PdfDoc:
    def __init__(self, path, title, subtitle=""):
        self.pdf = PdfPages(path)
        self.title = title
        self.page_no = 0
        self.fig = None
        self.y = 0.0
        self._new_page()

    # coordinates: x, y in inches from the top-left corner
    def _fx(self, x):
        return x / PAGE_W

    def _fy(self, y):
        return 1.0 - y / PAGE_H

    @property
    def width(self):
        return PAGE_W - 2 * MARGIN

    def _footer(self):
        self.fig.text(self._fx(MARGIN), self._fy(PAGE_H - 0.45), self.title, fontsize=7,
                      color=MUTED)
        self.fig.text(self._fx(PAGE_W - MARGIN), self._fy(PAGE_H - 0.45), f"Page {self.page_no}",
                      fontsize=7, color=MUTED, ha="right")

    def _new_page(self):
        if self.fig is not None:
            self._footer()
            self.pdf.savefig(self.fig)
        self.fig = Figure(figsize=(PAGE_W, PAGE_H))
        self.page_no += 1
        self.y = MARGIN

    def ensure(self, h):
        if self.y + h > PAGE_H - MARGIN - 0.3:
            self._new_page()

    def space(self, h):
        self.y += h

    def text(self, s, size=9.5, color=TEXT, weight="normal", indent=0.0, leading=1.45,
             family=None):
        cpl = max(20, int((self.width - indent) * 72 / (size * 0.52)))
        lines = []
        for para in str(s).split("\n"):
            lines += textwrap.wrap(para, cpl) or [""]
        lh = size * leading / 72
        for line in lines:
            self.ensure(lh)
            kw = {"fontfamily": family} if family else {}
            self.fig.text(self._fx(MARGIN + indent), self._fy(self.y + size / 72), line,
                          fontsize=size, color=color, fontweight=weight, va="baseline", **kw)
            self.y += lh

    def heading(self, s, level=1, keep=0.9):
        """keep = inches of following content that must fit on the same page (no orphans)."""
        size = {0: 20, 1: 14, 2: 11}[level]
        self.ensure(size / 72 * 3 + keep)
        self.space(0.12 if level else 0)
        self.text(s, size=size, color=ACCENT if level else TEXT, weight="bold", leading=1.3)
        if level == 1:
            self.fig.add_artist(_hline(self, self.y + 0.02))
            self.space(0.1)
        else:
            self.space(0.03)

    def bullets(self, items, size=9.5):
        for it in items:
            self.ensure(size / 72 * 1.5)
            self.fig.text(self._fx(MARGIN + 0.08), self._fy(self.y + size / 72), "•",
                          fontsize=size, color=ACCENT)
            self.text(it, size=size, indent=0.25)
            self.space(0.03)

    def kv(self, rows, key_w=2.2, size=9):
        lh = size * 1.55 / 72
        for k, v in rows:
            cpl = max(20, int((self.width - key_w) * 72 / (size * 0.52)))
            vlines = textwrap.wrap(str(v), cpl) or ["-"]
            self.ensure(lh * len(vlines))
            self.fig.text(self._fx(MARGIN), self._fy(self.y + size / 72), k, fontsize=size,
                          color=MUTED, fontweight="bold")
            for i, line in enumerate(vlines):
                self.fig.text(self._fx(MARGIN + key_w), self._fy(self.y + size / 72), line,
                              fontsize=size, color=TEXT)
                self.y += lh

    def table(self, header, rows, widths=None, size=7.5, align=None):
        n = len(header)
        widths = widths or [self.width / n] * n
        scale = self.width / sum(widths)
        widths = [w * scale for w in widths]
        align = align or (["left"] + ["right"] * (n - 1))
        lh = size * 1.75 / 72

        def draw_row(vals, bold=False, shade=False):
            self.ensure(lh)
            if shade:
                from matplotlib.patches import Rectangle
                self.fig.add_artist(Rectangle((self._fx(MARGIN), self._fy(self.y + lh)),
                                              self.width / PAGE_W, lh / PAGE_H,
                                              transform=self.fig.transFigure,
                                              facecolor="#eef3fb", edgecolor="none"))
            x = MARGIN
            for v, w, al in zip(vals, widths, align):
                tx = x + 0.04 if al == "left" else x + w - 0.04
                self.fig.text(self._fx(tx), self._fy(self.y + lh * 0.7), str(v), fontsize=size,
                              color=TEXT, ha=al, fontweight="bold" if bold else "normal")
                x += w
            self.y += lh

        draw_row(header, bold=True, shade=True)
        self.fig.add_artist(_hline(self, self.y))
        for i, r in enumerate(rows):
            if self.y + lh > PAGE_H - MARGIN - 0.3:
                self._new_page()
                draw_row(header, bold=True, shade=True)
                self.fig.add_artist(_hline(self, self.y))
            draw_row(r)
        self.fig.add_artist(_hline(self, self.y))
        self.space(0.12)

    def chart(self, draw, height=3.2):
        """Axes box with 0.4 in reserved above (title) and 0.5 in below (tick / axis labels)."""
        self.ensure(height + 0.1)
        ax = self.fig.add_axes([self._fx(MARGIN + 0.5), self._fy(self.y + height - 0.5),
                                (self.width - 0.6) / PAGE_W, (height - 0.9) / PAGE_H])
        draw(ax)
        self.y += height + 0.1

    def close(self):
        self._footer()
        self.pdf.savefig(self.fig)
        d = self.pdf.infodict()
        d["Title"] = self.title
        d["Subject"] = COURSE
        self.pdf.close()


def _hline(doc, y):
    from matplotlib.lines import Line2D
    return Line2D([doc._fx(MARGIN), doc._fx(PAGE_W - MARGIN)], [doc._fy(y), doc._fy(y)],
                  transform=doc.fig.transFigure, color=RULE, lw=0.8)


# ======================================================================
# Report
# ======================================================================
def _system_rows(system):
    def v(key, suffix=""):
        val = system.get(key)
        return "Unavailable" if val in (None, "") else f"{val}{suffix}"
    omp = system.get("openmp")
    return [
        ("Operating system", v("os")),
        ("CPU", v("cpu")),
        ("Logical processors", v("logical_processors")),
        ("Physical cores", v("physical_cores")),
        ("CPU frequency (OS-reported)", v("cpu_max_mhz", " MHz")),
        ("System memory", v("ram_total_gb", " GB")),
        ("Architecture", v("architecture")),
        ("Engine", v("engine_version")),
        ("Compiler", v("compiler")),
        ("OpenMP", ("Enabled, version " + str(system.get("openmp_version"))) if omp else
         ("Disabled" if omp is False else "Unavailable")),
        ("OpenMP max threads", v("omp_max_threads")),
        ("Python / NumPy", f"{v('python')} / {v('numpy')}"),
    ]


def _stats_rows(exp):
    rows = []
    for m in exp.measurements:
        st = m.stats
        seq = m.is_sequential
        rows.append([
            m.algorithm[:22], m.image, "Seq" if seq else m.threads,
            "-" if seq else m.schedule, "-" if seq else (m.chunk or "def"), st.n,
            _t(st.min), _t(st.mean), _t(st.median), _t(st.max),
            _t(st.std), "1.00×" if seq else fmt_x(exp.speedup(m)),
            "-" if seq else fmt_pct(exp.efficiency(m)),
            "-" if seq else ("yes" if m.correct else "NO")])
    return rows


STATS_HEADER = ["Algorithm", "Image", "Thr", "Sched", "Chunk", "n", "Min", "Mean", "Median",
                "Max", "Std", "Speedup", "Eff.", "Match"]
STATS_WIDTHS = [1.5, 0.78, 0.34, 0.52, 0.44, 0.24, 0.62, 0.62, 0.62, 0.62, 0.58, 0.56, 0.52, 0.44]


def _t(t):
    """Compact time for dense tables (4 significant digits at most)."""
    if t < 1e-3:
        return f"{t * 1e6:.0f} µs"
    if t < 0.1:
        return f"{t * 1e3:.2f} ms"
    if t < 1:
        return f"{t * 1e3:.1f} ms"
    return f"{t:.3f} s"


def generate_report(path, scaling=None, scheduling=None, system=None, notes="", user_p=None):
    """Write the PDF. At least one experiment is required. Returns the path."""
    if scaling is None and scheduling is None:
        raise ValueError("No experiment data: run a benchmark or scheduling comparison first.")
    system = system or (scaling.system if scaling else scheduling.system) or {}
    theme = charts.LIGHT
    doc = PdfDoc(path, "PDC Experiment Report")

    # ---- 1. Title & project information
    doc.space(0.3)
    doc.text("EXPERIMENT REPORT", size=9, color=ACCENT, weight="bold")
    doc.text(PROJECT_TITLE, size=19, weight="bold", leading=1.25)
    doc.text(COURSE, size=10.5, color=MUTED)
    doc.space(0.15)
    doc.kv([("Generated", _dt.datetime.now().strftime("%Y-%m-%d %H:%M")),
            ("Experiments", ", ".join(e.title + f" ({e.created})"
                                      for e in (scaling, scheduling) if e is not None))])
    doc.space(0.1)
    doc.heading("1. Project information")
    doc.text("A C++17 image-processing engine parallelised with OpenMP (row-wise domain "
             "decomposition) and driven by a Python/Tkinter desktop application through ctypes. "
             "Every algorithm has a sequential baseline (no OpenMP) and an OpenMP version that "
             "share the same per-row code, so outputs are bit-for-bit identical and only the work "
             "distribution differs.")
    doc.space(0.05)
    doc.table(["Team member", "Roll no.", "Responsibility"], [list(t) for t in TEAM],
              widths=[1.6, 1.0, 3.6], size=8.5, align=["left", "left", "left"])

    # ---- 2-5. Hardware & software
    doc.heading("2. Hardware and software environment")
    doc.kv(_system_rows(system))
    doc.space(0.05)
    doc.text("Values reported as Unavailable could not be read on this system; none are estimated.",
             size=8, color=MUTED)

    # ---- methodology
    doc.heading("3. Methodology")
    doc.bullets([
        "Sequential baseline = threads 0: a plain C++ loop without any OpenMP region. "
        "\"1 thread\" is a separate OpenMP run and includes the runtime overhead.",
        "Each configuration runs untimed warm-up iterations, then the timed repetitions. Time is "
        "measured inside C++ with std::chrono::steady_clock (Python overhead excluded).",
        "Reported statistics: minimum, mean, median, maximum and sample standard deviation. "
        f"Speedup = T_seq / T_par and efficiency = speedup / threads use the "
        f"{(scaling or scheduling).basis}.",
        "Each parallel output is compared with the sequential output (exact integer comparison).",
        "Scheduling configurations are interleaved round-robin so drift (e.g. thermal "
        "throttling) affects all schedules equally.",
    ])

    sec = 4
    # ---- thread scaling
    if scaling is not None and scaling.measurements:
        cfg = scaling.config
        doc.heading(f"{sec}. Thread-scaling experiment")
        sec += 1
        sizes = sorted({(m.width, m.height, m.channels) for m in scaling.measurements})
        doc.kv([
            ("Algorithm(s)", ", ".join(cfg.get("algorithms", []))),
            ("Parameters", "; ".join(f"{k}: {v}" for k, v in cfg.get("params", {}).items() if v)
             or "none"),
            ("Image dimensions", ", ".join(f"{w}×{h}×{c}" for w, h, c in sizes)),
            ("Thread configurations", ", ".join(str(t) for t in cfg.get("threads", []))),
            ("OpenMP schedule", f"{cfg.get('schedule')} (chunk "
                                f"{cfg.get('chunk') or 'default'})"),
            ("Repetitions", f"{cfg.get('reps')} timed + {cfg.get('warmup')} warm-up per "
                            "configuration"),
        ])
        doc.heading("Summary: sequential vs best parallel", 2)
        rows = []
        for key, g in scaling.groups().items():
            if not g["seq"]:
                continue
            b = scaling.best(key)
            rows.append([key[0], key[1], fmt_time(scaling.time(g["seq"])),
                         fmt_time(scaling.time(b)) if b else "-", b.threads if b else "-",
                         fmt_x(scaling.speedup(b)) if b else "-",
                         fmt_pct(scaling.efficiency(b)) if b else "-"])
        doc.table(["Algorithm", "Image", "Sequential", "Best parallel", "Threads", "Speedup",
                   "Efficiency"], rows, widths=[1.9, 0.9, 0.9, 0.9, 0.6, 0.7, 0.7], size=8)
        doc.heading("Statistical results (all measurements)", 2, keep=1.5)
        doc.table(STATS_HEADER, _stats_rows(scaling), STATS_WIDTHS, size=6.4)
        doc.heading("Performance charts", 2, keep=3.3)
        doc.chart(lambda ax: charts.plot_time_vs_threads(ax, scaling, theme))
        doc.chart(lambda ax: charts.plot_speedup(ax, scaling, theme))
        doc.chart(lambda ax: charts.plot_efficiency(ax, scaling, theme))
        doc.chart(lambda ax: charts.plot_seq_vs_par(ax, scaling, theme))
        if any(len([k for k in scaling.groups() if k[0] == a]) > 1
               for a in {k[0] for k in scaling.groups()}):
            doc.chart(lambda ax: charts.plot_size_vs_time(ax, scaling, theme))

        # ---- Amdahl
        doc.heading(f"{sec}. Amdahl's law analysis")
        sec += 1
        doc.text("Amdahl's law: S(N) = 1 / ((1 − P) + P / N), where P is the parallelisable "
                 "fraction and N the number of threads. P is estimated by least squares from the "
                 "measured speedups (1/S − 1 = P·(1/N − 1)). The Karp–Flatt "
                 "metric e = (1/S − 1/N) / (1 − 1/N) is the experimentally determined "
                 "serial fraction for each N; e growing with N indicates parallel overhead rather "
                 "than a fixed serial part. Curves derived from P are THEORETICAL; dots are "
                 "MEASURED.")
        doc.space(0.05)
        arows = []
        for key in scaling.groups():
            fit, pts, kf = scaling.amdahl(key)
            if not pts:
                continue
            lim = amdahl_limit(fit.p) if fit.valid else float("nan")
            arows.append([f"{key[0]} · {key[1]}",
                          f"{fit.p:.3f}" if fit.valid else "-",
                          f"{fit.r2:.2f}" if fit.valid and math.isfinite(fit.r2) else "-",
                          ("∞" if math.isinf(lim) else f"{lim:.1f}×")
                          if math.isfinite(fit.p) else "-",
                          ", ".join(f"N={n}: {e:.3f}" for n, e in kf if math.isfinite(e)) or "-"])
        doc.table(["Series", "Est. P", "R²", "Limit S(∞)", "Karp–Flatt e(N)"], arows,
                  widths=[1.9, 0.6, 0.5, 0.8, 2.9], size=7,
                  align=["left", "right", "right", "right", "left"])
        for key in list(scaling.groups())[:4]:
            fit, pts, _ = scaling.amdahl(key)
            if pts:
                doc.chart(lambda ax, fit=fit, pts=pts, key=key: charts.plot_amdahl(
                    ax, theme, pts, fit, user_p, title=f"Amdahl: {key[0]} · {key[1]}"),
                    height=3.0)
                if fit.note:
                    doc.text("Note: " + fit.note, size=8, color=MUTED)
        doc.heading("Performance limitations", 2)
        doc.bullets([
            "Memory bandwidth: light algorithms (negative, grayscale, sharpen) move more bytes "
            "than they compute, so extra threads soon wait on memory.",
            "OpenMP overhead: creating / waking the thread team and the barrier at the end of "
            "every parallel loop (multi-pass algorithms such as Canny pay it several times).",
            "Inherently sequential work: Canny's hysteresis edge tracking is a graph traversal "
            "executed serially (its time is measured separately).",
            "Load imbalance and heterogeneous cores: rows have similar cost, but hybrid "
            "CPUs mix fast and slow cores and SMT threads share one core.",
        ])

    # ---- scheduling
    if scheduling is not None and scheduling.measurements:
        cfg = scheduling.config
        doc.heading(f"{sec}. OpenMP scheduling comparison")
        sec += 1
        m0 = scheduling.measurements[0]
        doc.kv([("Algorithm", m0.algorithm), ("Image", f"{m0.image} ({m0.width}×{m0.height}"
                                                      f"×{m0.channels})"),
                ("Threads", cfg.get("threads")), ("Schedules", ", ".join(cfg.get("schedules", []))),
                ("Chunk sizes", ", ".join("default" if not c else str(c)
                                          for c in cfg.get("chunks", []))),
                ("Repetitions", f"{cfg.get('reps')} timed (round-robin) + {cfg.get('warmup')} "
                                "warm-up per configuration")])
        par = [m for m in scheduling.measurements if not m.is_sequential]
        best = min(par, key=scheduling.time) if par else None
        rows = []
        for m in scheduling.measurements:
            st = m.stats
            delta = "-" if m.is_sequential or not best else \
                f"+{(scheduling.time(m) / scheduling.time(best) - 1) * 100:.1f}%"
            rows.append(["Sequential" if m.is_sequential else m.schedule,
                         "-" if m.is_sequential else (m.chunk or "default"),
                         fmt_time(st.min), fmt_time(st.median), fmt_time(st.mean),
                         fmt_time(st.std),
                         "1.00×" if m.is_sequential else fmt_x(scheduling.speedup(m)),
                         "-" if m.is_sequential else fmt_pct(scheduling.efficiency(m)),
                         "best" if m is best else delta])
        doc.table(["Schedule", "Chunk", "Min", "Median", "Mean", "Std", "Speedup", "Efficiency",
                   "vs best"], rows, widths=[1.0, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7], size=7.5)
        doc.chart(lambda ax: charts.plot_scheduling_time(ax, scheduling, theme), height=3.4)
        doc.chart(lambda ax: charts.plot_scheduling_speedup(ax, scheduling, theme), height=3.2)

    # ---- observations & conclusion
    doc.heading(f"{sec}. Experimental observations")
    sec += 1
    obs = scaling_observations(scaling, system) + scheduling_observations(scheduling)
    doc.bullets(obs or ["No observations (no complete measurements)."])
    if notes and notes.strip():
        doc.heading("Additional notes (entered by the authors)", 2)
        doc.text(notes.strip())
    doc.heading(f"{sec}. Conclusion")
    doc.text(conclusion(scaling, scheduling))
    doc.close()
    return path
