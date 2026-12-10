"""About page: project, team, technologies and the parallel architecture."""
from __future__ import annotations

import tkinter as tk

import theme as T
from components.widgets import Card, ScrollFrame, autowrap
from utils.report_generator import COURSE, PROJECT_TITLE, TEAM

ARCH_TEXT = (
    "Decomposition: every algorithm is a sequence of passes over image rows. Inside a pass, "
    "row y reads only shared read-only input and writes only its own output row, so rows are "
    "split among OpenMP threads with no locks or atomics; the implicit barrier at the end of "
    "each ‘omp for’ separates passes.\n\n"
    "Sequential vs parallel: threads = 0 runs a plain C++ loop (the baseline, no OpenMP "
    "region); threads ≥ 1 runs ‘#pragma omp for schedule(runtime)’ with "
    "num_threads(N), the schedule kind and chunk set by omp_set_schedule(). Both modes run the "
    "same per-row code, so outputs are bit-for-bit identical (checked on every run).\n\n"
    "Reductions without false sharing: histograms and image comparison keep a private "
    "accumulator per thread and merge once in a critical section; integer accumulation makes "
    "the result independent of the thread count.\n\n"
    "Inherently serial work: Canny's hysteresis edge tracking is a graph traversal executed "
    "sequentially; its time is measured separately and feeds the Amdahl analysis.\n\n"
    "GUI responsiveness: long jobs run on a worker thread; ctypes releases the Python GIL "
    "during each C call; results come back to Tk through a queue polled by the main loop. "
    "Cancellation sets an atomic flag checked once per row by the C++ loops.")


class AboutPage(tk.Frame):
    title = "About"
    subtitle = "Project description, team, technologies and the parallel architecture."

    def __init__(self, parent, app):
        super().__init__(parent, bg=T.BG)
        self.app = app
        sf = ScrollFrame(self)
        sf.pack(fill="both", expand=True)
        col = sf.inner

        c = Card(col, padding=22)
        c.pack(fill="x", padx=(0, 6))
        tk.Label(c.body, text=PROJECT_TITLE, bg=T.SURFACE, fg=T.TEXT,
                 font=(T.FONT_DISPLAY, 17, "bold"), anchor="w").pack(fill="x")
        tk.Label(c.body, text=COURSE, bg=T.SURFACE, fg=T.MUTED, font=(T.FONT, 10),
                 anchor="w").pack(fill="x", pady=(2, 10))
        tk.Label(c.body, bg=T.SURFACE, fg=T.TEXT_2, font=(T.FONT, 10), justify="left",
                 anchor="w", wraplength=T.px(700), name="intro",
                 text="A desktop studio that demonstrates real shared-memory parallelism: a C++17 "
                      "engine implements eight image-processing algorithms twice — as a "
                      "sequential baseline and with OpenMP — and the Python application "
                      "measures, verifies and explains the difference with statistical "
                      "benchmarks, scheduling experiments, Amdahl's-law analysis, image-quality "
                      "metrics, live monitoring and PDF reports.").pack(fill="x")
        autowrap(c.body.nametowidget("intro"))

        team = tk.Frame(col, bg=T.BG)
        team.pack(fill="x", pady=(12, 0), padx=(0, 6))
        for i, (name, roll, role) in enumerate(TEAM):
            t = Card(team, padding=16)
            t.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 10, 0))
            team.grid_columnconfigure(i, weight=1, uniform="team")
            initials = "".join(p[0] for p in name.split())[:2]
            tk.Label(t.body, text=initials, bg=T.ACCENT_SOFT, fg=T.ACCENT, width=3,
                     font=(T.FONT_DISPLAY, 14, "bold"), pady=6).pack(side="left", padx=(0, 12))
            box = tk.Frame(t.body, bg=T.SURFACE)
            box.pack(side="left", fill="x", expand=True)
            tk.Label(box, text=name, bg=T.SURFACE, fg=T.TEXT, font=(T.FONT, 11, "bold"),
                     anchor="w").pack(fill="x")
            tk.Label(box, text=roll, bg=T.SURFACE, fg=T.ACCENT, font=(T.MONO, 9),
                     anchor="w").pack(fill="x")
            tk.Label(box, text=role, bg=T.SURFACE, fg=T.MUTED, font=(T.FONT, 9), anchor="w",
                     wraplength=T.px(260), justify="left").pack(fill="x")

        arch = Card(col, "Architecture", "From a click in the GUI to OpenMP threads.")
        arch.pack(fill="x", pady=(12, 0), padx=(0, 6))
        self.diagram = tk.Canvas(arch.body, bg=T.SURFACE, height=T.px(190), highlightthickness=0)
        self.diagram.pack(fill="x")
        self.diagram.bind("<Configure>", lambda e: self._draw_diagram())
        arch_lbl = tk.Label(arch.body, text=ARCH_TEXT, bg=T.SURFACE, fg=T.TEXT_2, font=(T.FONT, 10),
                 justify="left", anchor="w", wraplength=T.px(700))
        arch_lbl.pack(fill="x", pady=(10, 0))
        autowrap(arch_lbl)

        tech = Card(col, "Technologies")
        tech.pack(fill="x", pady=(12, 12), padx=(0, 6))
        e = app.engine
        rows = [("Engine", f"C++17, {e.compiler}, -O3, OpenMP {e.openmp_version} "
                           f"({'enabled' if e.has_openmp else 'DISABLED'})"),
                ("Bridge", "Python ctypes (GIL released during C calls), NumPy buffers"),
                ("GUI", "Tkinter / ttk with a custom dark theme, Matplotlib charts"),
                ("Imaging I/O", "Pillow (decode / encode only; all algorithms run in C++)"),
                ("Monitoring", "psutil (optional)"),
                ("Reports", "Matplotlib PdfPages (vector PDF) and CSV"),
                ("Tests", "pytest: correctness, equivalence, statistics, reports, GUI smoke"),
                ("Engine build", e.version)]
        for i, (k, v) in enumerate(rows):
            tk.Label(tech.body, text=k.upper(), bg=T.SURFACE, fg=T.MUTED,
                     font=(T.FONT, 8, "bold"), anchor="w").grid(row=i, column=0, sticky="w",
                                                                pady=3)
            tk.Label(tech.body, text=v, bg=T.SURFACE, fg=T.TEXT_2, font=(T.FONT, 10),
                     anchor="w").grid(row=i, column=1, sticky="w", padx=(18, 0), pady=3)

    def _draw_diagram(self):
        c = self.diagram
        c.delete("all")
        w = max(c.winfo_width(), 600)
        boxes = [("Tkinter GUI", "pages, charts,\nworker thread"),
                 ("engine.py", "ctypes bridge,\nvalidation"),
                 ("imgproc.dll / .so", "C++17 algorithms,\nip_run()"),
                 ("OpenMP team", "rows split by\nschedule(runtime)")]
        n = len(boxes)
        gap = T.px(46)
        bw = (w - gap * (n - 1) - 20) / n
        y0, y1 = T.px(14), T.px(104)
        for i, (title, sub) in enumerate(boxes):
            x0 = 10 + i * (bw + gap)
            col = T.ACCENT if i == 3 else T.BORDER
            c.create_rectangle(x0, y0, x0 + bw, y1, fill=T.SURFACE_2, outline=col, width=2)
            c.create_text(x0 + bw / 2, y0 + T.px(26), text=title, fill=T.TEXT,
                          font=(T.FONT, 11, "bold"))
            c.create_text(x0 + bw / 2, y0 + T.px(60), text=sub, fill=T.MUTED, font=(T.FONT, 9),
                          justify="center")
            if i < n - 1:
                ax = x0 + bw
                c.create_line(ax + 6, (y0 + y1) / 2, ax + gap - 6, (y0 + y1) / 2, fill=T.ACCENT,
                              width=2, arrow="last")
        # thread lanes under the OpenMP box
        x0 = 10 + 3 * (bw + gap)
        lanes = 6
        for t in range(lanes):
            lx = x0 + 8 + t * (bw - 16) / lanes
            c.create_rectangle(lx, T.px(122), lx + (bw - 16) / lanes - 4, T.px(170),
                               fill=charts_color(t), outline="")
        c.create_text(x0 + bw / 2, T.px(182), text="each thread computes a block of rows",
                      fill=T.MUTED, font=(T.FONT, 8))
        c.create_text(10, T.px(150), anchor="w", fill=T.MUTED, font=(T.FONT, 9),
                      text="Results (image + timing) flow back the same way ←")


def charts_color(i):
    from utils.charts import DARK
    return DARK["series"][i % len(DARK["series"])]
