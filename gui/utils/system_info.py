"""
system_info.py - Real hardware / OS information and live resource sampling.

Nothing here is ever estimated or invented: if a value cannot be read on the
current platform it is reported as None and shown as "Unavailable".
psutil is optional; without it CPU / memory monitoring is unavailable.
"""
from __future__ import annotations

import os
import platform
import subprocess
import sys

try:
    import psutil  # type: ignore
except Exception:  # pragma: no cover - depends on the environment
    psutil = None

HAS_PSUTIL = psutil is not None
UNAVAILABLE = "Unavailable"


def _cpu_name():
    try:
        if sys.platform.startswith("win"):
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            return " ".join(str(name).split())
        if sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                 capture_output=True, text=True, timeout=3)
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout.strip()
        if os.path.exists("/proc/cpuinfo"):
            with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or None


def _os_name():
    if sys.platform.startswith("win"):
        rel, ver, _, _ = platform.win32_ver()
        try:
            build = int(ver.split(".")[-1])
        except (ValueError, IndexError):
            build = 0
        if rel == "10" and build >= 22000:   # Windows 11 still reports release "10"
            rel = "11"
        edition = platform.win32_edition() if hasattr(platform, "win32_edition") else ""
        return f"Windows {rel} {edition} (build {ver})".replace("  ", " ")
    if sys.platform == "darwin":
        return f"macOS {platform.mac_ver()[0]}"
    try:
        info = platform.freedesktop_os_release()
        return info.get("PRETTY_NAME", platform.platform())
    except Exception:
        return platform.platform()


def collect_system_info(engine=None):
    """Snapshot of the machine the experiments run on (dict of plain values)."""
    info = {
        "os": _os_name(),
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "cpu": _cpu_name(),
        "logical_processors": os.cpu_count(),
        "physical_cores": None,
        "cpu_max_mhz": None,
        "ram_total_gb": None,
        "python": platform.python_version(),
        "hostname_hidden": True,   # host name deliberately not recorded
    }
    if HAS_PSUTIL:
        try:
            info["physical_cores"] = psutil.cpu_count(logical=False)
            info["ram_total_gb"] = round(psutil.virtual_memory().total / 2 ** 30, 1)
            freq = psutil.cpu_freq()
            if freq and freq.max:
                info["cpu_max_mhz"] = round(freq.max)
        except Exception:
            pass
    try:
        import numpy
        info["numpy"] = numpy.__version__
    except Exception:
        pass
    if engine is not None:
        info.update({
            "engine_version": engine.version,
            "compiler": engine.compiler,
            "openmp": engine.has_openmp,
            "openmp_version": engine.openmp_version,
            "omp_max_threads": engine.max_threads,
            "omp_num_procs": engine.num_procs,
        })
    return info


def describe(value, suffix=""):
    return UNAVAILABLE if value is None else f"{value}{suffix}"


class ResourceSampler:
    """
    Cheap, non-blocking sampler (psutil.cpu_percent(interval=None) measures
    the time since the previous call). Each call costs well under 1 ms.
    """

    def __init__(self):
        self.available = HAS_PSUTIL
        self._proc = None
        if self.available:
            try:
                self._proc = psutil.Process(os.getpid())
                psutil.cpu_percent(interval=None)
                psutil.cpu_percent(interval=None, percpu=True)
                self._proc.cpu_percent(interval=None)
            except Exception:
                self.available = False

    def sample(self):
        if not self.available:
            return None
        try:
            per_core = psutil.cpu_percent(interval=None, percpu=True)
            vm = psutil.virtual_memory()
            mem = self._proc.memory_info()
            return {
                "cpu_total": sum(per_core) / len(per_core) if per_core else 0.0,
                "cpu_per_core": per_core,
                "mem_percent": vm.percent,
                "mem_used_gb": (vm.total - vm.available) / 2 ** 30,
                "mem_total_gb": vm.total / 2 ** 30,
                "proc_rss_mb": mem.rss / 2 ** 20,
                "proc_cpu": self._proc.cpu_percent(interval=None),
                "proc_threads": self._proc.num_threads(),
            }
        except Exception:
            return None
