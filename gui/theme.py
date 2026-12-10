"""
theme.py - Dark design system for the Tkinter / ttk interface.

All colours, fonts and ttk styles live here so every page looks consistent.
"""
import sys
import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk

# ---------------------------------------------------------------- palette
BG = "#0f1115"          # app background (deep charcoal)
SIDEBAR = "#12151b"
SURFACE = "#1b1e25"     # cards / panels (same as chart surface)
SURFACE_2 = "#232731"   # inputs, table headers, hover
SURFACE_3 = "#2b303b"   # pressed / active
BORDER = "#2a2f3a"
TEXT = "#e8eaef"
TEXT_2 = "#b6bccb"
MUTED = "#8a91a2"
ACCENT = "#3987e5"
ACCENT_HOVER = "#4f97ee"
ACCENT_PRESSED = "#2f74c8"
ACCENT_SOFT = "#1d2c44"
GOOD = "#34c77b"
WARN = "#e0a526"
BAD = "#ef6461"
GOOD_SOFT = "#173326"
BAD_SOFT = "#3a1d1f"

FONT = "Segoe UI"
FONT_DISPLAY = "Segoe UI"
MONO = "Consolas"
ICON_FONT = None
SCALE = 1.0          # display pixels per 1/96 inch (set in apply)


def px(n):
    """Scale a design-time pixel value (96 DPI) to the current display."""
    return int(round(n * SCALE))

# Segoe Fluent Icons / MDL2 glyphs with plain Unicode fallbacks.
_ICONS = {
    "dashboard": ("", "⌂"), "image": ("", "▣"),
    "benchmark": ("", "⚡"), "schedule": ("", "⏱"),
    "quality": ("", "◐"), "monitor": ("", "♥"),
    "report": ("", "☰"), "about": ("", "ⓘ"),
    "open": ("", "↥"), "save": ("", "⤓"), "play": ("", "▶"),
    "stop": ("", "■"), "chip": ("", "▦"), "check": ("", "✓"),
    "warn": ("", "⚠"), "spark": ("", "✦"), "layers": ("", "≡"),
    "clock": ("", "◷"), "memory": ("", "▤"), "export": ("", "⇥"),
}


def icon(name):
    glyph, fallback = _ICONS.get(name, ("", "•"))
    return glyph if ICON_FONT else fallback


def font(size=10, weight="normal", family=None):
    return (family or FONT, size, weight)


def _pick_fonts(root):
    global FONT, FONT_DISPLAY, MONO, ICON_FONT
    fams = set(tkfont.families(root))
    for f in ("Segoe UI Variable Text", "Segoe UI", "Inter", "Helvetica Neue", "DejaVu Sans"):
        if f in fams:
            FONT = f
            break
    for f in ("Segoe UI Variable Display", "Segoe UI Semibold", FONT):
        if f in fams:
            FONT_DISPLAY = f
            break
    for f in ("Cascadia Mono", "Consolas", "Menlo", "DejaVu Sans Mono"):
        if f in fams:
            MONO = f
            break
    for f in ("Segoe Fluent Icons", "Segoe MDL2 Assets"):
        if f in fams:
            ICON_FONT = f
            break


def enable_dpi_awareness():
    """Crisp text on high-DPI Windows displays (must run before Tk() is created)."""
    if sys.platform.startswith("win"):
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass


def apply(root):
    global SCALE
    _pick_fonts(root)
    try:
        SCALE = max(1.0, root.winfo_fpixels("1i") / 96.0)
    except tk.TclError:
        SCALE = 1.0
    root.configure(bg=BG)
    base = (FONT, 9)
    # Configure the named default fonts (NOT option_add("*Font"), which would set every
    # ttk widget's own -font option and override the fonts defined in the styles).
    for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont",
                 "TkCaptionFont", "TkSmallCaptionFont", "TkIconFont", "TkTooltipFont"):
        try:
            tkfont.nametofont(name, root=root).configure(family=FONT, size=9)
        except tk.TclError:
            pass
    root.option_add("*TCombobox*Listbox.background", SURFACE_2)
    root.option_add("*TCombobox*Listbox.foreground", TEXT)
    root.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
    root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")
    root.option_add("*TCombobox*Listbox.font", base)
    root.option_add("*TCombobox*Listbox.borderWidth", 0)

    s = ttk.Style(root)
    s.theme_use("clam")
    s.configure(".", background=BG, foreground=TEXT, font=base, bordercolor=BORDER,
                darkcolor=SURFACE_2, lightcolor=SURFACE_2, troughcolor=SURFACE_2,
                fieldbackground=SURFACE_2, selectbackground=ACCENT, selectforeground="#ffffff",
                insertcolor=TEXT, focuscolor=ACCENT, arrowcolor=TEXT_2)
    s.configure("TFrame", background=BG)
    s.configure("Card.TFrame", background=SURFACE)

    # labels
    s.configure("TLabel", background=BG, foreground=TEXT)
    s.configure("H1.TLabel", background=BG, foreground=TEXT, font=(FONT_DISPLAY, 17, "bold"))
    s.configure("Sub.TLabel", background=BG, foreground=MUTED, font=(FONT, 10))
    for name, bg in (("Card", SURFACE), ("Side", SIDEBAR)):
        s.configure(f"{name}.TLabel", background=bg, foreground=TEXT)
        s.configure(f"{name}Muted.TLabel", background=bg, foreground=MUTED, font=(FONT, 9))
        s.configure(f"{name}Title.TLabel", background=bg, foreground=TEXT,
                    font=(FONT_DISPLAY, 11, "bold"))
        s.configure(f"{name}Caps.TLabel", background=bg, foreground=MUTED,
                    font=(FONT, 8, "bold"))
    s.configure("CardValue.TLabel", background=SURFACE, foreground=TEXT,
                font=(FONT_DISPLAY, 16, "bold"))
    s.configure("CardMono.TLabel", background=SURFACE, foreground=TEXT_2, font=(MONO, 9))

    # buttons
    s.configure("TButton", background=SURFACE_2, foreground=TEXT, bordercolor=BORDER,
                lightcolor=SURFACE_2, darkcolor=SURFACE_2, padding=(px(10), px(4)), relief="flat",
                font=(FONT, 9, "bold"), focusthickness=0)
    s.map("TButton", background=[("disabled", SURFACE), ("pressed", SURFACE_3),
                                 ("active", SURFACE_3)],
          foreground=[("disabled", "#5d6475")],
          bordercolor=[("focus", ACCENT), ("active", "#3a404d")],
          lightcolor=[("pressed", SURFACE_3), ("active", SURFACE_3)],
          darkcolor=[("pressed", SURFACE_3), ("active", SURFACE_3)])
    s.configure("Accent.TButton", background=ACCENT, foreground="#ffffff", bordercolor=ACCENT,
                lightcolor=ACCENT, darkcolor=ACCENT, padding=(px(14), px(5)))
    s.map("Accent.TButton",
          background=[("disabled", "#263248"), ("pressed", ACCENT_PRESSED),
                      ("active", ACCENT_HOVER)],
          foreground=[("disabled", "#6f7d96")],
          bordercolor=[("disabled", "#263248"), ("active", ACCENT_HOVER)],
          lightcolor=[("disabled", "#263248"), ("pressed", ACCENT_PRESSED),
                      ("active", ACCENT_HOVER)],
          darkcolor=[("disabled", "#263248"), ("pressed", ACCENT_PRESSED),
                     ("active", ACCENT_HOVER)])
    s.configure("Danger.TButton", background=SURFACE_2, foreground=BAD, bordercolor="#5a2a2c",
                lightcolor=SURFACE_2, darkcolor=SURFACE_2)
    s.map("Danger.TButton", background=[("disabled", SURFACE), ("active", BAD_SOFT)],
          foreground=[("disabled", "#5d6475")], bordercolor=[("disabled", BORDER)])
    s.configure("Small.TButton", padding=(px(7), px(2)), font=(FONT, 8, "bold"))

    # inputs
    for w in ("TEntry", "TSpinbox", "TCombobox"):
        s.configure(w, fieldbackground=SURFACE_2, foreground=TEXT, bordercolor=BORDER,
                    lightcolor=SURFACE_2, darkcolor=SURFACE_2, arrowcolor=TEXT_2, padding=px(3),
                    insertcolor=TEXT, background=SURFACE_2)
        s.map(w, bordercolor=[("focus", ACCENT)], lightcolor=[("focus", ACCENT)],
              fieldbackground=[("disabled", SURFACE), ("readonly", SURFACE_2)],
              foreground=[("disabled", "#5d6475")], arrowcolor=[("disabled", "#5d6475")],
              background=[("active", SURFACE_3)])
    s.configure("TSpinbox", arrowsize=11)

    for w in ("TCheckbutton", "TRadiobutton"):
        for prefix, bg in (("", BG), ("Card.", SURFACE)):
            s.configure(prefix + w, background=bg, foreground=TEXT, indicatorbackground=SURFACE_2,
                        indicatorforeground="#ffffff", indicatorcolor=SURFACE_2,
                        upperbordercolor=BORDER, lowerbordercolor=BORDER, padding=(2, 3),
                        focuscolor=bg)
            s.map(prefix + w, background=[("active", bg)],
                  indicatorcolor=[("selected", ACCENT), ("pressed", SURFACE_3)],
                  indicatorbackground=[("selected", ACCENT)],
                  foreground=[("disabled", "#5d6475")])

    # tables
    s.configure("Treeview", background=SURFACE, fieldbackground=SURFACE, foreground=TEXT,
                bordercolor=SURFACE, lightcolor=SURFACE, darkcolor=SURFACE, rowheight=px(24),
                font=(FONT, 9))
    s.map("Treeview", background=[("selected", "#24406a")], foreground=[("selected", "#ffffff")])
    s.configure("Treeview.Heading", background=SURFACE_2, foreground=TEXT_2, relief="flat",
                bordercolor=BORDER, lightcolor=SURFACE_2, darkcolor=SURFACE_2,
                font=(FONT, 8, "bold"), padding=(6, 6))
    s.map("Treeview.Heading", background=[("active", SURFACE_3)])
    s.layout("Treeview", [("Treeview.treearea", {"sticky": "nswe"})])

    # scrollbars / progress / scale
    for orient in ("Vertical", "Horizontal"):
        s.configure(f"{orient}.TScrollbar", troughcolor=SURFACE, background=SURFACE_2,
                    bordercolor=SURFACE, lightcolor=SURFACE_2, darkcolor=SURFACE_2,
                    arrowcolor=MUTED, gripcount=0, arrowsize=12)
        s.map(f"{orient}.TScrollbar", background=[("active", SURFACE_3)])
    s.configure("Horizontal.TProgressbar", troughcolor=SURFACE_2, background=ACCENT,
                bordercolor=SURFACE_2, lightcolor=ACCENT, darkcolor=ACCENT, thickness=px(5))
    s.configure("Good.Horizontal.TProgressbar", troughcolor=SURFACE_2, background=GOOD,
                bordercolor=SURFACE_2, lightcolor=GOOD, darkcolor=GOOD, thickness=px(5))
    s.configure("Horizontal.TScale", troughcolor=SURFACE_2, background=ACCENT,
                bordercolor=SURFACE, lightcolor=ACCENT, darkcolor=ACCENT, sliderlength=16)
    s.configure("Card.Horizontal.TScale", background=ACCENT, troughcolor=SURFACE_2)

    # notebook
    s.configure("TNotebook", background=SURFACE, bordercolor=BORDER, tabmargins=(8, 6, 8, 0),
                lightcolor=SURFACE, darkcolor=SURFACE)
    s.configure("TNotebook.Tab", background=SURFACE, foreground=MUTED, padding=(px(11), px(5)),
                bordercolor=SURFACE, lightcolor=SURFACE, darkcolor=SURFACE,
                font=(FONT, 9, "bold"), focuscolor=SURFACE)
    s.map("TNotebook.Tab", background=[("selected", SURFACE_2), ("active", SURFACE_2)],
          foreground=[("selected", TEXT), ("active", TEXT_2)],
          lightcolor=[("selected", ACCENT)], bordercolor=[("selected", SURFACE_2)])
    s.configure("TSeparator", background=BORDER)
    return s


def configure_matplotlib():
    import matplotlib
    matplotlib.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [FONT, "Segoe UI", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.dpi": 96,
    })


def text_widget(parent, height=6, bg=SURFACE, mono=False):
    """A read-only looking tk.Text styled for the dark theme."""
    t = tk.Text(parent, height=height, bg=bg, fg=TEXT_2, relief="flat", wrap="word",
                insertbackground=TEXT, selectbackground=ACCENT, highlightthickness=0,
                font=(MONO, 9) if mono else (FONT, 9), padx=2, pady=2, borderwidth=0)
    return t
