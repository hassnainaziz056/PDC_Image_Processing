"""
app.py - Parallel Image Processing Studio (PDC project GUI).

PDC Project - Group: Hasnain Aziz (23K-0905), Kabir Raj (23K-0702), Sabihuddin (23K-0872)

The GUI (Tkinter) handles input, display, analysis and reporting. All image
processing runs in the C++/OpenMP engine (engine/imgproc.cpp) via engine.py.

Run:  python gui/app.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import tkinter as tk
from tkinter import messagebox, ttk

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import matplotlib  # noqa: E402

matplotlib.use("TkAgg")

import engine as eng  # noqa: E402
import theme as T  # noqa: E402
from components.widgets import NavButton  # noqa: E402
from core import benchmark as B  # noqa: E402
from core.state import AppState  # noqa: E402
from core.tasks import TaskRunner, friendly_error  # noqa: E402
from utils.system_info import collect_system_info  # noqa: E402

try:  # optional drag & drop support (pip install tkinterdnd2)
    from tkinterdnd2 import DND_FILES, TkinterDnD  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    DND_FILES = TkinterDnD = None

NAV = [("dashboard", "dashboard", "Dashboard"), ("processing", "image", "Image Processing"),
       ("benchmark", "benchmark", "Performance Benchmark"),
       ("scheduling", "schedule", "Scheduling Analysis"),
       ("quality", "quality", "Image Quality"), ("monitor", "monitor", "Performance Monitor"),
       ("reports", "report", "Experimental Reports"), ("about", "about", "About")]


def load_engine(parent=None):
    """Load the engine; on Windows offer to build it if it is missing."""
    while True:
        try:
            return eng.Engine()
        except eng.EngineNotBuiltError as e:
            msg = str(e)
            bat = os.path.join(eng.ROOT, "build_windows.bat")
            if sys.platform.startswith("win") and os.path.exists(bat):
                if messagebox.askyesno("Engine not built",
                                       msg + "\nBuild it now with build_windows.bat?",
                                       parent=parent):
                    r = subprocess.run(["cmd", "/c", bat, "nopause"], cwd=eng.ROOT,
                                       capture_output=True, text=True)
                    if r.returncode == 0:
                        continue
                    messagebox.showerror("Build failed", (r.stdout + r.stderr)[-2500:],
                                         parent=parent)
                return None
            messagebox.showerror("Engine not built", msg, parent=parent)
            return None


class App(tk.Tk):
    def __init__(self, engine=None):
        super().__init__()
        self.withdraw()
        self.dnd_enabled = False
        if TkinterDnD is not None:
            try:            # load the native tkdnd extension; the app works without it
                TkinterDnD._require(self)
                self.dnd_enabled = True
            except Exception:
                self.dnd_enabled = False
        self.title("Parallel Image Processing Studio — PDC Project (OpenMP)")
        T.apply(self)
        T.configure_matplotlib()
        self.engine = engine or load_engine(self)
        if self.engine is None:
            self.destroy()
            raise SystemExit(1)
        self.state = AppState()
        self.system_info = collect_system_info(self.engine)
        self.runner = TaskRunner(self, self.engine, self.state)
        self.runner.listeners.append(self._job_status)
        self.runner.on_busy = lambda name: self.set_status(
            f"“{name}” not started: another job is running. Wait for it or press "
            "Cancel.", "warn")
        self.report_callback_exception = self._tk_error
        self.protocol("WM_DELETE_WINDOW", self._close)

        # restore the latest saved real experiments (clearly timestamped)
        self.state.scaling = B.load_latest(B.KIND_SCALING)
        self.state.scheduling = B.load_latest(B.KIND_SCHEDULING)

        self._build_shell()
        self.pages = {}
        self.current = None
        from pages.about import AboutPage
        from pages.benchmark import BenchmarkPage
        from pages.dashboard import DashboardPage
        from pages.monitor import MonitorPage
        from pages.processing import ProcessingPage
        from pages.quality import QualityPage
        from pages.reports import ReportsPage
        from pages.scheduling import SchedulingPage
        classes = {"dashboard": DashboardPage, "processing": ProcessingPage,
                   "benchmark": BenchmarkPage, "scheduling": SchedulingPage,
                   "quality": QualityPage, "monitor": MonitorPage, "reports": ReportsPage,
                   "about": AboutPage}
        for key, cls in classes.items():
            page = cls(self.content, self)
            page.grid(row=0, column=0, sticky="nsew")
            self.pages[key] = page
        if self.state.scaling is not None:
            self.pages["benchmark"].show_experiment(self.state.scaling)
            self.state.log(f"Loaded saved benchmark from {self.state.scaling.created}")
        if self.state.scheduling is not None:
            self.pages["scheduling"].show(self.state.scheduling)
        self.state.emit("experiment")
        self.navigate("dashboard")
        self.set_status(f"Ready · {self.engine.version} · {self.engine.compiler}")

        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w, h = min(T.px(1400), sw - 40), min(T.px(880), sh - 80)
        self.geometry(f"{w}x{h}+{max((sw - w) // 2, 0)}+{max((sh - h) // 3, 0)}")
        self.minsize(min(T.px(1100), sw - 40), min(T.px(660), sh - 80))
        self.deiconify()
        if sys.platform.startswith("win") and (w >= sw - 60 or h >= sh - 100):
            self.wm_state("zoomed")    # small / high-DPI screens: use the whole screen

    # ------------------------------------------------------------ shell
    def _build_shell(self):
        side = tk.Frame(self, bg=T.SIDEBAR, width=T.px(224))
        side.pack(side="left", fill="y")
        side.pack_propagate(False)
        logo = tk.Frame(side, bg=T.SIDEBAR)
        logo.pack(fill="x", padx=T.px(16), pady=(T.px(18), T.px(18)))
        tk.Label(logo, text="∥", bg=T.ACCENT, fg="#ffffff", width=2,
                 font=(T.FONT_DISPLAY, 16, "bold")).pack(side="left")
        box = tk.Frame(logo, bg=T.SIDEBAR)
        box.pack(side="left", padx=(10, 0))
        tk.Label(box, text="Parallel Image", bg=T.SIDEBAR, fg=T.TEXT,
                 font=(T.FONT_DISPLAY, 11, "bold"), anchor="w").pack(fill="x")
        tk.Label(box, text="Processing Studio", bg=T.SIDEBAR, fg=T.MUTED, font=(T.FONT, 9),
                 anchor="w").pack(fill="x")
        tk.Label(side, text="WORKSPACE", bg=T.SIDEBAR, fg="#5d6475", font=(T.FONT, 8, "bold"),
                 anchor="w").pack(fill="x", padx=22, pady=(0, 4))
        self.nav = {}
        for key, ic, text in NAV:
            if key == "monitor":
                tk.Label(side, text="ANALYSIS", bg=T.SIDEBAR, fg="#5d6475",
                         font=(T.FONT, 8, "bold"), anchor="w").pack(fill="x", padx=22,
                                                                    pady=(14, 4))
            b = NavButton(side, ic, text, lambda k=key: self.navigate(k))
            b.pack(fill="x", padx=T.px(6), pady=1)
            self.nav[key] = b
        foot = tk.Frame(side, bg=T.SIDEBAR)
        foot.pack(side="bottom", fill="x", padx=18, pady=16)
        ok = self.engine.has_openmp
        tk.Label(foot, text="●", bg=T.SIDEBAR, fg=T.GOOD if ok else T.BAD,
                 font=(T.FONT, 10)).grid(row=0, column=0, sticky="w")
        tk.Label(foot, text=f"Engine ready · OpenMP {self.engine.openmp_version}" if ok
                 else "Engine built WITHOUT OpenMP", bg=T.SIDEBAR, fg=T.TEXT_2,
                 font=(T.FONT, 9)).grid(row=0, column=1, sticky="w", padx=(4, 0))
        self.lbl_cpu = tk.Label(foot, text=f"{self.engine.num_procs} logical processors",
                                bg=T.SIDEBAR, fg=T.MUTED, font=(T.FONT, 8))
        self.lbl_cpu.grid(row=1, column=1, sticky="w", padx=(4, 0))

        main = tk.Frame(self, bg=T.BG)
        main.pack(side="left", fill="both", expand=True)
        head = tk.Frame(main, bg=T.BG)
        head.pack(fill="x", padx=T.px(20), pady=(T.px(14), T.px(10)))
        self.h_title = ttk.Label(head, text="", style="H1.TLabel")
        self.h_title.pack(anchor="w")
        self.h_sub = ttk.Label(head, text="", style="Sub.TLabel")
        self.h_sub.pack(anchor="w", pady=(2, 0))

        status = tk.Frame(main, bg=T.SIDEBAR, height=T.px(28))
        status.pack(side="bottom", fill="x")
        status.pack_propagate(False)
        self.status_dot = tk.Label(status, text="●", bg=T.SIDEBAR, fg=T.MUTED,
                                   font=(T.FONT, 9))
        self.status_dot.pack(side="left", padx=(18, 4))
        self.status = tk.Label(status, text="", bg=T.SIDEBAR, fg=T.TEXT_2, font=(T.FONT, 9),
                               anchor="w")
        self.status.pack(side="left", fill="x", expand=True)
        self.btn_cancel = ttk.Button(status, text="Cancel", style="Small.TButton",
                                     command=self.runner.cancel)
        self.progress = ttk.Progressbar(status, length=T.px(200), mode="determinate", maximum=1.0)
        self.progress.pack(side="right", padx=(8, 18))
        self.job_lbl = tk.Label(status, text="", bg=T.SIDEBAR, fg=T.MUTED, font=(T.FONT, 9))
        self.job_lbl.pack(side="right")

        self.content = tk.Frame(main, bg=T.BG)
        self.content.pack(fill="both", expand=True, padx=T.px(20), pady=(0, T.px(12)))
        self.content.grid_rowconfigure(0, weight=1)
        self.content.grid_columnconfigure(0, weight=1)

    def navigate(self, key):
        if self.current and hasattr(self.pages[self.current], "on_hide"):
            self.pages[self.current].on_hide()
        page = self.pages[key]
        page.tkraise()
        for k, b in self.nav.items():
            b.set_active(k == key)
        self.h_title.config(text=page.title)
        self.h_sub.config(text=page.subtitle)
        self.current = key
        if hasattr(page, "on_show"):
            page.on_show()

    # ------------------------------------------------------------ status
    def set_status(self, text, kind="info"):
        col = {"good": T.GOOD, "warn": T.WARN, "error": T.BAD}.get(kind, T.MUTED)
        self.status_dot.config(fg=col)
        self.status.config(text=text)

    def _job_status(self, job):
        if job is None:
            self.progress.config(value=0)
            self.job_lbl.config(text="")
            self.btn_cancel.pack_forget()
            self.set_status("Ready")      # completion callbacks may replace this message
            return
        if not self.btn_cancel.winfo_ismapped():
            self.btn_cancel.pack(side="right", padx=(8, 0), before=self.progress)
        self.progress.config(value=job.get("progress", 0))
        self.job_lbl.config(text=f"{job['name']} · {job.get('progress', 0) * 100:.0f}%")
        self.status_dot.config(fg=T.ACCENT)
        self.status.config(text=job.get("text", ""))

    def update_footer_cpu(self, cpu):
        self.lbl_cpu.config(text=f"{self.engine.num_procs} logical processors · CPU {cpu:.0f}%")

    # ------------------------------------------------------------ input image
    def set_input(self, arr, name, original=None):
        self.state.image = arr
        self.state.original_image = original
        self.state.image_name = name
        self.state.result = None
        h, w = arr.shape[:2]
        self.set_status(f"Loaded {name} ({w}×{h})", "good")
        self.state.log(f"Input: {name} ({w}×{h})")
        self.state.emit("image")

    def register_drop(self, widget, callback):
        if not self.dnd_enabled:
            return
        try:
            widget.drop_target_register(DND_FILES)

            def on_drop(event):
                from utils.image_utils import drop_paths
                paths = drop_paths(self, event.data)
                if paths:
                    callback(paths[0])
                return event.action

            widget.dnd_bind("<<Drop>>", on_drop)
        except Exception:
            self.dnd_enabled = False

    # ------------------------------------------------------------ errors / exit
    def _tk_error(self, exc, val, tb):
        import traceback
        traceback.print_exception(exc, val, tb)
        msg = friendly_error(val)
        self.state.log(f"Error: {msg}", "error")
        self.set_status(f"Error: {msg}", "error")
        messagebox.showerror("Unexpected error", msg, parent=self)

    def _close(self):
        if self.runner.busy:
            if not messagebox.askyesno("Job running", "A job is still running. Cancel it and "
                                                      "exit?", parent=self):
                return
            self.runner.cancel()
        self.destroy()


def main():
    T.enable_dpi_awareness()
    try:
        app = App()
    except SystemExit:
        return 1
    app.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
