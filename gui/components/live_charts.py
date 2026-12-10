"""
live_charts.py - Lightweight Canvas-based live charts for the performance
monitor. Plain Tk canvas drawing costs far less CPU than redrawing a
matplotlib figure every second, so monitoring barely disturbs benchmarks.
"""
from __future__ import annotations

import tkinter as tk
from collections import deque

import theme as T


class LiveChart(tk.Canvas):
    """Scrolling 0-100 % line chart."""

    def __init__(self, parent, title, color=T.ACCENT, length=120, height=120):
        super().__init__(parent, bg=T.SURFACE, highlightthickness=0, height=T.px(height))
        self.title = title
        self.color = color
        self.values = deque(maxlen=length)
        self.length = length
        self.unavailable = False
        self.bind("<Configure>", lambda e: self.redraw())

    def push(self, v):
        self.values.append(max(0.0, min(100.0, float(v))))

    def redraw(self):
        self.delete("all")
        w, h = max(self.winfo_width(), 50), max(self.winfo_height(), 50)
        l, r, t, b = T.px(34), T.px(8), T.px(22), T.px(16)
        self.create_text(l, 4, anchor="nw", text=self.title, fill=T.TEXT_2,
                         font=(T.FONT, 9, "bold"))
        for pct in (0, 50, 100):
            y = t + (h - t - b) * (1 - pct / 100)
            self.create_line(l, y, w - r, y, fill=T.BORDER)
            self.create_text(l - 6, y, anchor="e", text=f"{pct}%", fill=T.MUTED,
                             font=(T.FONT, 7))
        self.create_text(w - r, h - 2, anchor="se", text=f"last {self.length} s",
                         fill=T.MUTED, font=(T.FONT, 7))
        if self.unavailable:
            self.create_text(w / 2, h / 2, text="Unavailable (psutil not installed)",
                             fill=T.MUTED, font=(T.FONT, 9))
            return
        if len(self.values) < 2:
            self.create_text(w / 2, h / 2, text="Collecting samples…", fill=T.MUTED,
                             font=(T.FONT, 9))
            return
        step = (w - l - r) / (self.length - 1)
        x0 = w - r - step * (len(self.values) - 1)
        pts = []
        for i, v in enumerate(self.values):
            pts += [x0 + i * step, t + (h - t - b) * (1 - v / 100)]
        poly = [x0, h - b] + pts + [pts[-2], h - b]
        self.create_polygon(poly, fill=T.ACCENT_SOFT, outline="")
        self.create_line(pts, fill=self.color, width=2, smooth=False)
        self.create_oval(pts[-2] - 3, pts[-1] - 3, pts[-2] + 3, pts[-1] + 3, fill=self.color,
                         outline=T.SURFACE)
        self.create_text(w - r, 4, anchor="ne", text=f"{self.values[-1]:.1f}%",
                         fill=T.TEXT, font=(T.FONT, 10, "bold"))


class CoreBars(tk.Canvas):
    """One vertical bar per logical processor."""

    def __init__(self, parent, height=120):
        super().__init__(parent, bg=T.SURFACE, highlightthickness=0, height=T.px(height))
        self.values = []
        self.unavailable = False
        self.bind("<Configure>", lambda e: self.redraw())

    def set(self, values):
        self.values = list(values or [])

    def redraw(self):
        self.delete("all")
        w, h = max(self.winfo_width(), 50), max(self.winfo_height(), 50)
        self.create_text(8, 4, anchor="nw", text="Per logical processor", fill=T.TEXT_2,
                         font=(T.FONT, 9, "bold"))
        if self.unavailable or not self.values:
            self.create_text(w / 2, h / 2, fill=T.MUTED, font=(T.FONT, 9),
                             text="Unavailable (psutil not installed)" if self.unavailable
                             else "Collecting samples…")
            return
        n = len(self.values)
        t, b, l, r = T.px(24), T.px(16), T.px(8), T.px(8)
        gap = T.px(4)
        bw = max(4, (w - l - r - gap * (n - 1)) / n)
        for i, v in enumerate(self.values):
            x = l + i * (bw + gap)
            y_full = h - b
            y = t + (h - t - b) * (1 - v / 100)
            self.create_rectangle(x, t, x + bw, y_full, fill=T.SURFACE_2, outline="")
            col = T.BAD if v > 90 else (T.WARN if v > 60 else T.ACCENT)
            self.create_rectangle(x, y, x + bw, y_full, fill=col, outline="")
            self.create_text(x + bw / 2, h - 4, anchor="s", text=str(i), fill=T.MUTED,
                             font=(T.FONT, 7))
