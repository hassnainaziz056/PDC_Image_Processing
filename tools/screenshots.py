"""
screenshots.py - Drive the real GUI through every page with real jobs and save
screenshots to docs/ (used for the README). Also a useful end-to-end smoke test.

    python tools/screenshots.py [--out docs] [--quick]
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "gui"))

import theme  # noqa: E402

theme.enable_dpi_awareness()
from PIL import ImageGrab  # noqa: E402

import app as appmod  # noqa: E402


def pump(app, seconds=0.3):
    end = time.time() + seconds
    while time.time() < end:
        app.update()
        time.sleep(0.02)


def wait_idle(app, timeout=600):
    end = time.time() + timeout
    while app.runner.busy and time.time() < end:
        pump(app, 0.1)
    pump(app, 0.6)


def _print_window(app):
    """Capture the window's own contents with Win32 PrintWindow (works when the window is
    covered; returns None if unavailable)."""
    if not sys.platform.startswith("win"):
        return None
    try:
        import ctypes
        from ctypes import wintypes
        from PIL import Image
        user32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32
        hwnd = int(app.wm_frame(), 16)
        rect = wintypes.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(rect))
        w, h = rect.right - rect.left, rect.bottom - rect.top
        hdc = user32.GetWindowDC(hwnd)
        mdc = gdi32.CreateCompatibleDC(hdc)
        bmp = gdi32.CreateCompatibleBitmap(hdc, w, h)
        gdi32.SelectObject(mdc, bmp)
        user32.PrintWindow(hwnd, mdc, 2)            # PW_RENDERFULLCONTENT
        bmi = (ctypes.c_byte * 40)()
        ctypes.memmove(bmi, ctypes.byref(ctypes.c_int32(40)), 4)
        hdr = (ctypes.c_int32 * 3)(w, -h, 0)
        ctypes.memmove(ctypes.addressof(bmi) + 4, hdr, 8)
        ctypes.memmove(ctypes.addressof(bmi) + 12, ctypes.byref(ctypes.c_int16(1)), 2)
        ctypes.memmove(ctypes.addressof(bmi) + 14, ctypes.byref(ctypes.c_int16(32)), 2)
        buf = ctypes.create_string_buffer(w * h * 4)
        gdi32.GetDIBits(mdc, bmp, 0, h, buf, bmi, 0)
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(mdc)
        user32.ReleaseDC(hwnd, hdc)
        img = Image.frombuffer("RGBA", (w, h), buf, "raw", "BGRA", 0, 1).convert("RGB")
        # crop the window frame to the client area
        cx, cy = app.winfo_rootx() - rect.left, app.winfo_rooty() - rect.top
        return img.crop((cx, cy, cx + app.winfo_width(), cy + app.winfo_height()))
    except Exception:
        return None


def shot(app, out, name):
    app.update()
    # Capture only this window's own pixels (never other windows or notifications that may
    # overlap it); fall back to a screen grab on other platforms.
    img = _print_window(app)
    if img is None:
        x, y = app.winfo_rootx(), app.winfo_rooty()
        w, h = app.winfo_width(), app.winfo_height()
        img = ImageGrab.grab(bbox=(x, y, x + w, y + h), all_screens=True)
    path = os.path.join(out, f"screenshot_{name}.png")
    if img is None or max(hi for _lo, hi in img.getextrema()) == 0:
        print("SKIPPED (blank capture - is the screen locked?)", path)   # never overwrite
        return
    img.save(path)
    print("saved", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "docs"))
    ap.add_argument("--quick", action="store_true", help="smaller experiments")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    app = appmod.App()
    app.wm_state("zoomed")
    app.lift()
    app.attributes("-topmost", True)
    pump(app, 1.5)

    p = app.pages["processing"]
    app.navigate("processing")
    p.gen_size.set("1000" if a.quick else "2000")
    p.generate()
    wait_idle(app)
    p.algo.set("Canny Edge Detection")
    p._algo_changed()
    p.run()
    wait_idle(app)
    shot(app, a.out, "processing")

    b = app.pages["benchmark"]
    app.navigate("benchmark")
    for k, v in b.algo_vars.items():
        v.set(k in (1, 6))
    for n, v in b.size_vars.items():
        v.set(n in ((512, 1000) if a.quick else (1000, 2000)))
    b.reps.set("3")
    b.run()
    wait_idle(app, 1800)
    b.nb.select(2)
    pump(app, 1)
    shot(app, a.out, "benchmark")
    b.nb.select(6)
    pump(app, 1)
    shot(app, a.out, "amdahl")

    s = app.pages["scheduling"]
    app.navigate("scheduling")
    s.source.set("1000" if a.quick else "2000")
    s.reps.set("3")
    s.run()
    wait_idle(app, 1800)
    shot(app, a.out, "scheduling")

    app.navigate("processing")
    p.noise.set("8")
    p.add_noise()
    p.algo.set("Median Filter")
    p._algo_changed()
    p.run()
    wait_idle(app)
    q = app.pages["quality"]
    p.to_quality()
    wait_idle(app)
    q.viewer.split = 0.5
    q.viewer.render()
    shot(app, a.out, "quality")
    q.nb.select(2)
    pump(app, 1)
    shot(app, a.out, "histograms")

    for key in ("monitor", "reports", "about", "dashboard"):
        app.navigate(key)
        pump(app, 2.5 if key == "monitor" else 1)
        shot(app, a.out, key)
    app.attributes("-topmost", False)
    app.destroy()


if __name__ == "__main__":
    main()
