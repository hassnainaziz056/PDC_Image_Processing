"""
charts.py - Matplotlib chart builders shared by the GUI (dark theme) and the
PDF report / exported graphs (light theme).

Every chart draws only measured data from an Experiment. Theoretical curves
(Amdahl, ideal linear speedup) are always labelled as theoretical. When there
is no data, an explicit empty state is drawn instead of a placeholder chart.

Palette: validated categorical palette (fixed slot order, dark and light steps
chosen separately for their surfaces). Colour follows the entity: a series keeps
its colour for the whole experiment.
"""
from __future__ import annotations

import math

import numpy as np

from utils.metrics import amdahl_speedup

DARK = {
    "name": "dark", "surface": "#1b1e25", "figure": "#1b1e25", "text": "#e8eaef",
    "muted": "#9aa1b2", "grid": "#2c313c", "axis": "#3a404d", "ideal": "#8a8f99",
    "series": ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c",
               "#9085e9", "#e66767"],
}
LIGHT = {
    "name": "light", "surface": "#ffffff", "figure": "#ffffff", "text": "#0b0b0b",
    "muted": "#52514e", "grid": "#e6e6e3", "axis": "#bdbdb8", "ideal": "#8a8a85",
    "series": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300",
               "#6250d6", "#e34948"],
}
SCHEDULE_SLOT = {"static": 0, "dynamic": 1, "guided": 2}


# ---------------------------------------------------------------- styling
def style_axes(ax, theme, title, xlabel=None, ylabel=None):
    ax.set_facecolor(theme["surface"])
    ax.set_title(title, color=theme["text"], fontsize=10, fontweight="bold", loc="left", pad=8)
    if xlabel:
        ax.set_xlabel(xlabel, color=theme["muted"], fontsize=8.5)
    if ylabel:
        ax.set_ylabel(ylabel, color=theme["muted"], fontsize=8.5)
    ax.tick_params(colors=theme["muted"], labelsize=8, length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(theme["axis"])
    ax.grid(True, color=theme["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def time_axis(ax, theme, basis, extra=""):
    """Label a seconds-valued y axis in ms or s depending on its range."""
    from matplotlib.ticker import FuncFormatter
    top = ax.get_ylim()[1]
    if top < 2.0:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v * 1000:g}"))
        unit = "ms"
    else:
        unit = "s"
    ax.set_ylabel(f"Time ({unit}, {basis}{extra})", color=theme["muted"], fontsize=8.5)


def legend(ax, theme, **kw):
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return
    kw.setdefault("fontsize", 7.5)
    kw.setdefault("loc", "best")
    lg = ax.legend(frameon=True, **kw)
    lg.get_frame().set_facecolor(theme["surface"])
    lg.get_frame().set_edgecolor(theme["grid"])
    for t in lg.get_texts():
        t.set_color(theme["text"])


def empty_state(ax, theme, title, message):
    style_axes(ax, theme, title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.text(0.5, 0.5, message, transform=ax.transAxes, ha="center", va="center",
            color=theme["muted"], fontsize=9, wrap=True)


def color_for(theme, index):
    s = theme["series"]
    return s[index % len(s)]


def group_label(key, many_algorithms, many_images):
    algo, image = key
    if many_algorithms and many_images:
        return f"{algo} · {image}"
    if many_algorithms:
        return algo
    return image


def scaling_series(exp, algorithm=None):
    """[(label, color_index, seq_measurement, [parallel measurements sorted])]."""
    groups = exp.groups()
    keys = list(groups)
    algos = {k[0] for k in keys}
    images = {k[1] for k in keys}
    out = []
    for i, key in enumerate(keys):
        if algorithm and key[0] != algorithm:
            continue
        g = groups[key]
        par = sorted(g["par"], key=lambda m: m.threads)
        out.append((group_label(key, len(algos) > 1, len(images) > 1), i, key, g["seq"], par))
    return out


def _thread_ticks(ax, threads, include_seq=False):
    ticks = sorted(set(threads))
    labels = [str(t) for t in ticks]
    if include_seq:
        ticks = [0] + ticks
        labels = ["Seq"] + labels
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)


# ---------------------------------------------------------------- scaling charts
def plot_time_vs_threads(ax, exp, theme, algorithm=None):
    title = "Execution time vs thread count"
    series = scaling_series(exp, algorithm) if exp else []
    if not series or not any(p for *_, p in series):
        return empty_state(ax, theme, title, "No thread-scaling measurements yet.\n"
                                             "Run a benchmark to populate this chart.")
    style_axes(ax, theme, title, "Threads (Seq = sequential baseline, no OpenMP)")
    all_t = []
    for label, ci, _, seq, par in series:
        col = color_for(theme, ci)
        xs = [0] if seq else []
        ms = ([seq] if seq else []) + par
        xs += [m.threads for m in par]
        ys = [m.stats.get(exp.basis) for m in ms]
        es = [m.stats.std for m in ms]
        ax.errorbar(xs, ys, yerr=es, color=col, lw=2, marker="o", ms=5, capsize=3,
                    elinewidth=1, label=label)
        all_t += [m.threads for m in par]
    _thread_ticks(ax, all_t, include_seq=True)
    ax.set_ylim(bottom=0)
    time_axis(ax, theme, exp.basis, "; bars = ±1 std")
    legend(ax, theme)


def plot_speedup(ax, exp, theme, algorithm=None):
    title = "Speedup vs thread count"
    series = scaling_series(exp, algorithm) if exp else []
    if not series or not any(p for *_, p in series):
        return empty_state(ax, theme, title, "No measurements yet.")
    style_axes(ax, theme, title, "Threads", f"Speedup (T_seq / T_par, {exp.basis})")
    all_t = []
    for label, ci, _, seq, par in series:
        if not seq or not par:
            continue
        xs = [m.threads for m in par]
        ys = [exp.speedup(m) for m in par]
        ax.plot(xs, ys, color=color_for(theme, ci), lw=2, marker="o", ms=5, label=label)
        all_t += xs
    if all_t:
        mx = max(all_t)
        ax.plot([1, mx], [1, mx], ls="--", lw=1.2, color=theme["ideal"],
                label="Ideal linear speedup (theoretical)")
        _thread_ticks(ax, all_t)
    ax.set_ylim(bottom=0)
    legend(ax, theme, loc="upper left")


def plot_efficiency(ax, exp, theme, algorithm=None):
    title = "Parallel efficiency vs thread count"
    series = scaling_series(exp, algorithm) if exp else []
    if not series or not any(p for *_, p in series):
        return empty_state(ax, theme, title, "No measurements yet.")
    style_axes(ax, theme, title, "Threads", "Efficiency (speedup / threads, %)")
    all_t = []
    for label, ci, _, seq, par in series:
        if not seq or not par:
            continue
        xs = [m.threads for m in par]
        ys = [exp.efficiency(m) * 100 for m in par]
        ax.plot(xs, ys, color=color_for(theme, ci), lw=2, marker="o", ms=5, label=label)
        all_t += xs
    ax.axhline(100, ls="--", lw=1.2, color=theme["ideal"], label="Ideal (100%)")
    if all_t:
        _thread_ticks(ax, all_t)
    ax.set_ylim(bottom=0)
    legend(ax, theme)


def _bar_labels(ax, bars, theme, fmt):
    for b in bars:
        h = b.get_height()
        if h > 0 and math.isfinite(h):
            ax.annotate(fmt(h), (b.get_x() + b.get_width() / 2, h), xytext=(0, 2),
                        textcoords="offset points", ha="center", va="bottom", fontsize=7,
                        color=theme["text"])


def _short_time(t):
    return f"{t * 1000:.0f} ms" if t < 1 else f"{t:.2f} s"


def plot_seq_vs_par(ax, exp, theme, algorithm=None):
    title = "Sequential vs best parallel execution time"
    series = scaling_series(exp, algorithm) if exp else []
    series = [s for s in series if s[3] and s[4]]
    if not series:
        return empty_state(ax, theme, title, "No measurements yet.")
    style_axes(ax, theme, title)
    labels = [s[0] for s in series]
    seq_t = [s[3].stats.get(exp.basis) for s in series]
    best = [min(s[4], key=lambda m: m.stats.get(exp.basis)) for s in series]
    par_t = [m.stats.get(exp.basis) for m in best]
    x = np.arange(len(labels))
    w = 0.38
    b1 = ax.bar(x - w / 2 - 0.01, seq_t, w, color=theme["ideal"], label="Sequential baseline")
    b2 = ax.bar(x + w / 2 + 0.01, par_t, w, color=color_for(theme, 0), label="Best parallel")
    _bar_labels(ax, b1, theme, _short_time)
    _bar_labels(ax, b2, theme, _short_time)
    ticks = [f"{lb}\n{m.threads} threads · {exp.speedup(m):.2f}×"
             for lb, m in zip(labels, best)]
    ax.set_xticks(x)
    ax.set_xticklabels(ticks, fontsize=7.5)
    ax.grid(axis="x", visible=False)
    ax.margins(y=0.12)
    time_axis(ax, theme, exp.basis)
    legend(ax, theme)


def plot_size_vs_time(ax, exp, theme, algorithm=None):
    title = "Image size vs execution time"
    groups = exp.groups() if exp else {}
    by_algo = {}
    for key, g in groups.items():
        if algorithm and key[0] != algorithm:
            continue
        if g["seq"] is None:
            continue
        by_algo.setdefault(key[0], []).append(g)
    if not by_algo or all(len(v) < 2 for v in by_algo.values()):
        return empty_state(ax, theme, title,
                           "Needs at least two image sizes for the same algorithm.")
    style_axes(ax, theme, title, "Image size (megapixels)")
    for ci, (algo, gs) in enumerate(by_algo.items()):
        gs = sorted(gs, key=lambda g: g["seq"].width * g["seq"].height)
        mp = [g["seq"].width * g["seq"].height / 1e6 for g in gs]
        col = color_for(theme, ci)
        ax.plot(mp, [g["seq"].stats.get(exp.basis) for g in gs], ls="--", lw=2, marker="s", ms=5,
                color=col, label=f"{algo} · sequential")
        best = [min(g["par"], key=lambda m: m.stats.get(exp.basis)) if g["par"] else None
                for g in gs]
        pts = [(x, m.stats.get(exp.basis)) for x, m in zip(mp, best) if m]
        if pts:
            ax.plot(*zip(*pts), ls="-", lw=2, marker="o", ms=5, color=col,
                    label=f"{algo} · best parallel")
    ax.set_ylim(bottom=0)
    time_axis(ax, theme, exp.basis)
    legend(ax, theme)


def plot_amdahl(ax, theme, points, fit=None, user_p=None, max_n=None, title=None):
    """
    points: [(threads, measured speedup)]. fit: AmdahlFit. user_p: P chosen by the user.
    Theoretical curves are dashed and labelled 'theoretical'; measured values are dots.
    """
    title = title or "Amdahl's law: theoretical vs measured speedup"
    pts = [(n, s) for n, s in points if n and math.isfinite(s)]
    if not pts:
        return empty_state(ax, theme, title, "Run a thread-scaling benchmark first.")
    style_axes(ax, theme, title, "Threads (N)", "Speedup")
    mx = max(max_n or 0, max(n for n, _ in pts))
    n = np.linspace(1, mx, 200)
    ax.plot([1, mx], [1, mx], ls=":", lw=1.2, color=theme["ideal"],
            label="Ideal linear (theoretical)")
    if fit is not None and fit.valid and math.isfinite(fit.p):
        ax.plot(n, amdahl_speedup(fit.p, n), ls="--", lw=2, color=color_for(theme, 1),
                label=f"Amdahl, fitted P = {fit.p:.3f} (theoretical)")
    if user_p is not None:
        ax.plot(n, amdahl_speedup(user_p, n), ls="-.", lw=1.6, color=color_for(theme, 2),
                label=f"Amdahl, P = {user_p:.2f} (what-if, theoretical)")
    ax.plot([p[0] for p in pts], [p[1] for p in pts], ls="none", marker="o", ms=7,
            color=color_for(theme, 0), markeredgecolor=theme["surface"], markeredgewidth=1.5,
            label="Measured speedup", zorder=5)
    _thread_ticks(ax, [p[0] for p in pts])
    ax.set_ylim(bottom=0)
    ax.set_xlim(0.5, mx + 0.5)
    legend(ax, theme, loc="upper left")


# ---------------------------------------------------------------- scheduling charts
def _sched_data(exp):
    seq = next((m for m in exp.measurements if m.is_sequential), None)
    par = [m for m in exp.measurements if not m.is_sequential]
    schedules = list(dict.fromkeys(m.schedule for m in par))
    chunks = list(dict.fromkeys(m.chunk or 0 for m in par))
    table = {(m.schedule, m.chunk or 0): m for m in par}
    return seq, schedules, chunks, table


def _chunk_label(c):
    return "default" if not c else str(c)


def plot_scheduling_time(ax, exp, theme):
    title = "Execution time by schedule and chunk size"
    if not exp or not any(not m.is_sequential for m in exp.measurements):
        return empty_state(ax, theme, title, "No scheduling measurements yet.\n"
                                             "Run a comparison to populate this chart.")
    seq, schedules, chunks, table = _sched_data(exp)
    threads = next(m.threads for m in exp.measurements if not m.is_sequential)
    style_axes(ax, theme, f"{title} ({threads} threads)", "Chunk size (rows)")
    x = np.arange(len(chunks))
    w = 0.8 / max(len(schedules), 1)
    best = min(table.values(), key=lambda m: m.stats.get(exp.basis))
    for i, s in enumerate(schedules):
        ms = [table.get((s, c)) for c in chunks]
        ys = [m.stats.get(exp.basis) if m else 0 for m in ms]
        es = [m.stats.std if m else 0 for m in ms]
        pos = x - 0.4 + w * (i + 0.5)
        bars = ax.bar(pos, ys, w * 0.94, yerr=es, capsize=2,
                      error_kw={"elinewidth": 1, "ecolor": theme["muted"]},
                      color=color_for(theme, SCHEDULE_SLOT.get(s, i)), label=s)
        for b, m in zip(bars, ms):
            if m is best:
                ax.annotate("best", (b.get_x() + b.get_width() / 2, b.get_height()),
                            xytext=(0, 12), textcoords="offset points", ha="center",
                            fontsize=7, color=theme["text"], fontweight="bold")
    if seq:
        ax.axhline(seq.stats.get(exp.basis), ls="--", lw=1.2, color=theme["ideal"],
                   label=f"Sequential baseline ({_short_time(seq.stats.get(exp.basis))})")
    ax.set_xticks(x)
    ax.set_xticklabels([_chunk_label(c) for c in chunks])
    ax.grid(axis="x", visible=False)
    ax.margins(y=0.18)
    time_axis(ax, theme, exp.basis, "; ±1 std")
    legend(ax, theme, loc="best", framealpha=0.92)


def plot_scheduling_speedup(ax, exp, theme):
    title = "Speedup by schedule and chunk size"
    if not exp or not any(not m.is_sequential for m in exp.measurements):
        return empty_state(ax, theme, title, "No scheduling measurements yet.")
    seq, schedules, chunks, table = _sched_data(exp)
    if not seq:
        return empty_state(ax, theme, title, "No sequential baseline was measured.")
    threads = next(m.threads for m in exp.measurements if not m.is_sequential)
    style_axes(ax, theme, f"{title} ({threads} threads)", "Chunk size (rows)",
               f"Speedup vs sequential ({exp.basis})")
    x = np.arange(len(chunks))
    w = 0.8 / max(len(schedules), 1)
    for i, s in enumerate(schedules):
        ys = [exp.speedup(table[(s, c)]) if (s, c) in table else 0 for c in chunks]
        bars = ax.bar(x - 0.4 + w * (i + 0.5), ys, w * 0.94,
                      color=color_for(theme, SCHEDULE_SLOT.get(s, i)), label=s)
        _bar_labels(ax, bars, theme, lambda v: f"{v:.2f}×")
    ax.axhline(threads, ls="--", lw=1.2, color=theme["ideal"],
               label=f"Ideal ({threads}×, theoretical)")
    ax.set_xticks(x)
    ax.set_xticklabels([_chunk_label(c) for c in chunks])
    ax.grid(axis="x", visible=False)
    ax.margins(y=0.15)
    legend(ax, theme, loc="best", framealpha=0.92)


# ---------------------------------------------------------------- image charts
def plot_histograms(ax, theme, hist, title, channels_labels=None):
    style_axes(ax, theme, title, "Intensity", "Pixel count")
    c = hist.shape[0]
    if c == 1:
        cols, labels = [theme["muted"]], ["Gray"]
    else:
        cols = ["#e66767" if theme["name"] == "dark" else "#e34948",
                "#0ca30c" if theme["name"] == "dark" else "#008300",
                color_for(theme, 0)]
        labels = ["Red", "Green", "Blue"]
    x = np.arange(256)
    for ch in range(min(c, 3)):
        ax.plot(x, hist[ch], color=cols[ch], lw=1.3, label=labels[ch])
        ax.fill_between(x, hist[ch], color=cols[ch], alpha=0.12, lw=0)
    ax.set_xlim(0, 255)
    _clip_spikes(ax, theme, hist[:min(c, 3)])
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 3))
    ax.yaxis.get_offset_text().set_color(theme["muted"])
    ax.yaxis.get_offset_text().set_fontsize(7)
    if c > 1:
        legend(ax, theme, loc="upper right")


def _clip_spikes(ax, theme, hists):
    """If the 0 / 255 bins (e.g. salt-and-pepper noise, clipped edges) dwarf the rest,
    limit the y axis to the interior bins and say so on the chart."""
    hists = np.atleast_2d(np.asarray(hists, dtype=np.float64))
    inner = hists[:, 1:255].max() if hists.size else 0
    ends = max(hists[:, 0].max(), hists[:, 255].max()) if hists.size else 0
    if inner > 0 and ends > 2 * inner:
        ax.set_ylim(0, inner * 1.15)
        ax.text(0.5, 0.97, f"0 / 255 bins clipped (up to {int(ends):,} px)",
                transform=ax.transAxes, ha="center", va="top", fontsize=7,
                color=theme["muted"])
    else:
        ax.set_ylim(bottom=0)


def plot_luma_histograms(ax, theme, h_a, h_b, label_a, label_b):
    style_axes(ax, theme, "Luminance histogram comparison", "Intensity", "Pixel count")
    x = np.arange(256)
    ax.plot(x, h_a, color=color_for(theme, 0), lw=1.5, label=label_a)
    ax.plot(x, h_b, color=color_for(theme, 1), lw=1.5, label=label_b)
    ax.set_xlim(0, 255)
    _clip_spikes(ax, theme, [h_a, h_b])
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 3))
    ax.yaxis.get_offset_text().set_color(theme["muted"])
    legend(ax, theme, loc="upper right")
