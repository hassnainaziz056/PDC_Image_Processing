"""
widgets.py - Reusable dark-themed building blocks (cards, tiles, tables,
chart panels, image panes, scrollable frames, navigation buttons).
"""
from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

import theme as T

PREVIEW_MAX = 1600


# ---------------------------------------------------------------- containers
class Card(tk.Frame):
    """Bordered surface panel with an optional title row and actions area."""

    def __init__(self, parent, title=None, subtitle=None, padding=14, **kw):
        padding = T.px(padding)
        super().__init__(parent, bg=T.SURFACE, highlightthickness=1,
                         highlightbackground=T.BORDER, highlightcolor=T.BORDER, **kw)
        self.actions = None
        if title:
            head = tk.Frame(self, bg=T.SURFACE)
            head.pack(fill="x", padx=padding, pady=(padding, 0))
            left = tk.Frame(head, bg=T.SURFACE)
            left.pack(side="left", fill="x", expand=True)
            ttk.Label(left, text=title, style="CardTitle.TLabel").pack(anchor="w")
            if subtitle:
                sub = ttk.Label(left, text=subtitle, style="CardMuted.TLabel",
                                wraplength=T.px(560), justify="left")
                sub.pack(anchor="w", fill="x", pady=(1, 0))
                # wrap to the card's real width (cards live in columns of any size)
                left.bind("<Configure>", lambda e, s=sub: s.configure(
                    wraplength=max(e.width - 4, T.px(120))), add="+")
            self.actions = tk.Frame(head, bg=T.SURFACE)
            self.actions.pack(side="right")
        self.body = tk.Frame(self, bg=T.SURFACE)
        self.body.pack(fill="both", expand=True, padx=padding,
                       pady=(T.px(8) if title else padding, padding))


class ScrollFrame(tk.Frame):
    """Vertically scrollable frame; put children in .inner."""

    def __init__(self, parent, bg=T.BG, width=None):
        super().__init__(parent, bg=bg)
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, borderwidth=0,
                                width=width or 300)
        self.vsb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = tk.Frame(self.canvas, bg=bg)
        self._win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=self.vsb.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.vsb.pack(side="right", fill="y")
        self.inner.bind("<Configure>", self._on_inner)
        self.canvas.bind("<Configure>", self._on_canvas)
        self.bind_all_children()

    def _on_inner(self, _e=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        need = self.inner.winfo_reqheight() > self.canvas.winfo_height()
        if need and not self.vsb.winfo_ismapped():
            self.vsb.pack(side="right", fill="y")
        elif not need and self.vsb.winfo_ismapped():
            self.vsb.pack_forget()

    def _on_canvas(self, e):
        self.canvas.itemconfigure(self._win, width=e.width)
        self._on_inner()

    def bind_all_children(self):
        self.canvas.bind("<Enter>", lambda e: self.canvas.bind_all("<MouseWheel>", self._wheel))
        self.canvas.bind("<Leave>", lambda e: self.canvas.unbind_all("<MouseWheel>"))

    def _wheel(self, e):
        if self.inner.winfo_reqheight() > self.canvas.winfo_height():
            self.canvas.yview_scroll(int(-e.delta / 120) * 3, "units")


# ---------------------------------------------------------------- display
class StatTile(tk.Frame):
    """Small metric tile: caption, big value, optional sub-text."""

    def __init__(self, parent, caption, value="—", sub="", icon_name=None, accent=T.ACCENT):
        super().__init__(parent, bg=T.SURFACE, highlightthickness=1, highlightbackground=T.BORDER)
        bar = tk.Frame(self, bg=accent, width=3)
        bar.pack(side="left", fill="y")
        inner = tk.Frame(self, bg=T.SURFACE)
        inner.pack(side="left", fill="both", expand=True, padx=T.px(11), pady=T.px(8))
        top = tk.Frame(inner, bg=T.SURFACE)
        top.pack(fill="x")
        if icon_name:
            tk.Label(top, text=T.icon(icon_name), bg=T.SURFACE, fg=accent,
                     font=(T.ICON_FONT or T.FONT, 10)).pack(side="left", padx=(0, 6))
        ttk.Label(top, text=caption.upper(), style="CardCaps.TLabel").pack(side="left")
        self.value = tk.Label(inner, text=value, bg=T.SURFACE, fg=T.TEXT, anchor="w",
                              font=(T.FONT_DISPLAY, 15, "bold"))
        self.value.pack(fill="x", pady=(T.px(2), 0))
        self.sub = tk.Label(inner, text=sub, bg=T.SURFACE, fg=T.MUTED, anchor="w",
                            font=(T.FONT, 8), justify="left")
        self.sub.pack(fill="x")
        self.sub.bind("<Configure>", lambda e: self.sub.configure(
            wraplength=max(e.width - 2, 60)), add="+")

    def set(self, value, sub=None, color=None):
        self.value.config(text=value, fg=color or T.TEXT)
        if sub is not None:
            self.sub.config(text=sub)


class Badge(tk.Label):
    def __init__(self, parent, text, fg=T.ACCENT, bg=T.ACCENT_SOFT, surface=None):
        super().__init__(parent, text=f"  {text}  ", bg=bg, fg=fg, font=(T.FONT, 8, "bold"),
                         padx=2, pady=2)


class NavButton(tk.Frame):
    """Sidebar navigation entry with icon, hover state and active indicator."""

    def __init__(self, parent, icon_name, text, command):
        super().__init__(parent, bg=T.SIDEBAR, cursor="hand2")
        self.command = command
        self.active = False
        self.ind = tk.Frame(self, bg=T.SIDEBAR, width=3)
        self.ind.pack(side="left", fill="y")
        self.icon = tk.Label(self, text=T.icon(icon_name), bg=T.SIDEBAR, fg=T.MUTED, width=3,
                             font=(T.ICON_FONT or T.FONT, 11))
        self.icon.pack(side="left", padx=(T.px(8), T.px(2)), pady=T.px(6))
        self.label = tk.Label(self, text=text, bg=T.SIDEBAR, fg=T.TEXT_2, anchor="w",
                              font=(T.FONT, 9))
        self.label.pack(side="left", fill="x", expand=True)
        for w in (self, self.icon, self.label):
            w.bind("<Button-1>", lambda e: self.command())
            w.bind("<Enter>", lambda e: self._paint(hover=True))
            w.bind("<Leave>", lambda e: self._paint(hover=False))

    def set_active(self, active):
        self.active = active
        self._paint()

    def _paint(self, hover=False):
        bg = T.SURFACE_2 if self.active else (T.SURFACE if hover else T.SIDEBAR)
        for w in (self, self.icon, self.label):
            w.config(bg=bg)
        self.ind.config(bg=T.ACCENT if self.active else bg)
        self.icon.config(fg=T.ACCENT if self.active else T.MUTED)
        self.label.config(fg=T.TEXT if self.active else T.TEXT_2,
                          font=(T.FONT, 9, "bold" if self.active else "normal"))


class Segmented(tk.Frame):
    """Segmented control (mutually exclusive options) bound to a StringVar."""

    def __init__(self, parent, variable, options, command=None, bg=T.SURFACE):
        super().__init__(parent, bg=T.BORDER, padx=1, pady=1)
        self.var = variable
        self.command = command
        self.buttons = {}
        for value, text in options:
            b = tk.Label(self, text=text, bg=T.SURFACE_2, fg=T.TEXT_2, padx=T.px(8), pady=T.px(4),
                         font=(T.FONT, 9, "bold"), cursor="hand2")
            b.pack(side="left", fill="x", expand=True, padx=(0, 1))
            b.bind("<Button-1>", lambda e, v=value: self._select(v))
            self.buttons[value] = b
        self.var.trace_add("write", lambda *a: self._paint())
        self._paint()

    enabled = True

    def set_enabled(self, on):
        self.enabled = on
        for b in self.buttons.values():
            b.config(cursor="hand2" if on else "arrow")

    def _select(self, v):
        if not self.enabled:
            return
        self.var.set(v)
        if self.command:
            self.command()

    def _paint(self):
        for v, b in self.buttons.items():
            on = self.var.get() == v
            b.config(bg=T.ACCENT if on else T.SURFACE_2, fg="#ffffff" if on else T.TEXT_2)


class Table(tk.Frame):
    """Treeview with scrollbars. columns: [(key, heading, width, anchor)]."""

    def __init__(self, parent, columns, height=10):
        super().__init__(parent, bg=T.SURFACE)
        self.keys = [c[0] for c in columns]
        self.tree = ttk.Treeview(self, columns=self.keys, show="headings", height=height,
                                 selectmode="browse")
        for key, head, width, anchor in columns:
            self.tree.heading(key, text=head)
            self.tree.column(key, width=T.px(width), minwidth=T.px(36), anchor=anchor, stretch=True)
        vsb = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        hsb = ttk.Scrollbar(self, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)
        self.tree.tag_configure("seq", background="#1f2531", foreground=T.TEXT_2)
        self.tree.tag_configure("best", foreground=T.GOOD)
        self.tree.tag_configure("bad", foreground=T.BAD)
        self.tree.tag_configure("odd", background="#1e2129")

    def clear(self):
        self.tree.delete(*self.tree.get_children())

    def add(self, values, tags=()):
        n = len(self.tree.get_children())
        if not tags and n % 2:
            tags = ("odd",)
        return self.tree.insert("", "end", values=values, tags=tags)

    def set_rows(self, rows):
        self.clear()
        for values, tags in rows:
            self.add(values, tags)


class ChartPanel(tk.Frame):
    """Matplotlib figure embedded in a dark panel. draw(fn) where fn(fig, theme)."""

    def __init__(self, parent, figsize=(7, 4.2), bg=T.SURFACE):
        super().__init__(parent, bg=bg)
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure
        from utils import charts
        self._charts = charts
        self.fig = Figure(figsize=figsize, facecolor=charts.DARK["figure"])
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        w = self.canvas.get_tk_widget()
        # Request a small size and let the layout grow it: the figure is then resized to
        # exactly the visible area (a large requested size gets clipped inside notebooks).
        w.configure(bg=bg, highlightthickness=0, width=T.px(320), height=T.px(220))
        w.pack(fill="both", expand=True)
        self._fn = None
        self._relayout_job = None
        # matplotlib resizes the figure with the widget but keeps the old margins, which
        # clips titles / labels; recompute the layout after every resize (debounced).
        w.bind("<Configure>", self._schedule_relayout, add="+")

    def _schedule_relayout(self, _e=None):
        if self._relayout_job is not None:
            self.after_cancel(self._relayout_job)
        self._relayout_job = self.after(60, self._relayout)

    def _relayout(self):
        self._relayout_job = None
        w = self.canvas.get_tk_widget()
        if w.winfo_width() < 50 or w.winfo_height() < 50 or not self.fig.axes:
            return
        try:
            self.fig.tight_layout(pad=1.1)
        except Exception:
            pass
        self.canvas.draw_idle()

    def draw(self, fn):
        self._fn = fn
        self.fig.clear()
        try:
            fn(self.fig, self._charts.DARK)
            self.fig.tight_layout(pad=1.1)
        except Exception as e:  # never leave a half-drawn chart silently
            self.fig.clear()
            self.fig.text(0.5, 0.5, f"Could not draw chart:\n{e}", ha="center", va="center",
                          color=T.BAD, fontsize=9)
        self.canvas.draw_idle()

    def export(self, parent=None, initialfile="chart.png"):
        """Save the current chart in the light (print) theme as PNG / PDF / SVG."""
        if self._fn is None:
            return None
        path = filedialog.asksaveasfilename(
            parent=parent, title="Save chart", defaultextension=".png", initialfile=initialfile,
            filetypes=[("PNG image", "*.png"), ("PDF document", "*.pdf"), ("SVG vector", "*.svg")])
        if not path:
            return None
        save_figure(self._fn, path, self.fig.get_size_inches())
        return path


def save_figure(fn, path, size=(9, 5.4), dpi=160):
    from matplotlib.figure import Figure
    from utils import charts
    fig = Figure(figsize=size, facecolor=charts.LIGHT["figure"])
    fn(fig, charts.LIGHT)
    fig.tight_layout(pad=1.2)
    fig.savefig(path, dpi=dpi, facecolor=fig.get_facecolor())


class ImagePane(tk.Frame):
    """Titled canvas that shows an image scaled to fit."""

    def __init__(self, parent, title, placeholder="No image"):
        super().__init__(parent, bg=T.SURFACE, highlightthickness=1, highlightbackground=T.BORDER)
        head = tk.Frame(self, bg=T.SURFACE)
        head.pack(fill="x", padx=T.px(10), pady=(T.px(8), 0))
        ttk.Label(head, text=title, style="CardTitle.TLabel").pack(side="left")
        self.info = ttk.Label(head, text="", style="CardMuted.TLabel")
        self.info.pack(side="right")
        self.canvas = tk.Canvas(self, bg="#14171d", highlightthickness=0)
        self.canvas.configure(width=T.px(200), height=T.px(150))
        self.canvas.pack(fill="both", expand=True, padx=T.px(10), pady=T.px(10))
        self.canvas.bind("<Configure>", lambda e: self.redraw())
        self.preview = None
        self.photo = None
        self.placeholder = placeholder

    def set_image(self, arr_or_pil, info=""):
        self.preview = make_preview(arr_or_pil) if arr_or_pil is not None else None
        self.info.config(text=info)
        self.redraw()

    def clear(self, placeholder=None):
        self.preview = None
        if placeholder:
            self.placeholder = placeholder
        self.info.config(text="")
        self.redraw()

    def redraw(self):
        c = self.canvas
        c.delete("all")
        w, h = max(c.winfo_width(), 10), max(c.winfo_height(), 10)
        if self.preview is None:
            _checker_hint(c, w, h)
            c.create_text(w // 2, h // 2, text=self.placeholder, fill=T.MUTED,
                          font=(T.FONT, 11), justify="center", width=max(w - 40, 50))
            return
        img = self.preview.copy()
        img.thumbnail((w - 8, h - 8), Image.LANCZOS)
        self.photo = ImageTk.PhotoImage(img)
        c.create_image(w // 2, h // 2, image=self.photo)


def _checker_hint(c, w, h):
    c.create_rectangle(16, 16, w - 16, h - 16, outline=T.BORDER, dash=(4, 4))


def make_preview(arr_or_pil, max_side=PREVIEW_MAX):
    """Down-scaled PIL image for display (full-size data is kept separately)."""
    img = arr_or_pil if isinstance(arr_or_pil, Image.Image) else Image.fromarray(arr_or_pil)
    img = img.copy()
    img.thumbnail((max_side, max_side), Image.LANCZOS)
    return img


# ---------------------------------------------------------------- form helpers
def labeled(parent, text, widget_fn, row, col=0, hint=None, bg=T.SURFACE, pady=(0, 8)):
    """Grid a caption above a widget. Returns the widget."""
    f = tk.Frame(parent, bg=bg)
    f.grid(row=row, column=col, sticky="ew", pady=(pady[0], T.px(pady[1])), padx=(0, T.px(8)))
    ttk.Label(f, text=text, style="CardMuted.TLabel" if bg == T.SURFACE else "Sub.TLabel").pack(
        anchor="w", pady=(0, 3))
    w = widget_fn(f)
    w.pack(fill="x")
    if hint:
        ttk.Label(f, text=hint, style="CardMuted.TLabel", wraplength=T.px(280),
                  justify="left").pack(anchor="w", pady=(2, 0))
    return w


def autowrap(label, pad=8):
    """Make a label wrap at its current width (for text in resizable columns)."""
    label.bind("<Configure>", lambda e: label.configure(wraplength=max(e.width - pad, 80)),
               add="+")
    return label


def error(parent, title, message):
    messagebox.showerror(title, message, parent=parent)


def info(parent, title, message):
    messagebox.showinfo(title, message, parent=parent)


class PageHeader(tk.Frame):
    def __init__(self, parent, title, subtitle):
        super().__init__(parent, bg=T.BG)
        ttk.Label(self, text=title, style="H1.TLabel").pack(anchor="w")
        ttk.Label(self, text=subtitle, style="Sub.TLabel").pack(anchor="w", pady=(2, 0))
        self.right = tk.Frame(self, bg=T.BG)
        self.right.place(relx=1.0, rely=0.5, anchor="e")
