# Parallel Image Processing Studio

**Parallel Image Processing and Convolution Filtering Using OpenMP** — PDC semester project
**Hasnain Aziz (23K-0905) · Kabir Raj (23K-0702) · Sabihuddin (23K-0872)**

A desktop application that runs eight image-processing algorithms in a C++17 engine, both as a
**sequential baseline** and **in parallel with OpenMP**, and measures, verifies and explains the
difference: statistical thread-scaling benchmarks, OpenMP scheduling comparisons, Amdahl's-law
analysis, image-quality metrics, live CPU/memory monitoring and academic PDF reports.

![Dashboard](docs/screenshot_dashboard.png)

---

## Contents
1. [Features](#features)
2. [Architecture](#architecture) and [directory structure](#directory-structure)
3. [Installation & build](#installation--build) (Windows)
4. [Running](#running) and [the GUI pages](#the-gui)
5. [Algorithms](#algorithms)
6. [How the parallelisation works](#how-the-parallelisation-works) and [scheduling strategies](#openmp-scheduling-strategies)
7. [Benchmarking methodology](#benchmarking-methodology), [formulas](#formulas) and [Amdahl's law](#amdahls-law)
8. [Image-quality metrics](#image-quality-metrics)
9. [Reports](#reports-and-exports), [CLI benchmark](#command-line-benchmark), [tests](#tests)
10. [Measured results](#measured-results) · [Troubleshooting](#troubleshooting) · [Limitations](#known-limitations)

---

## Features

| Area | What you get |
|---|---|
| **Engine** | 8 algorithms in C++17 + OpenMP: Sobel, Gaussian blur, Sharpen (original three) + Grayscale, Negative, Median, full Canny, Emboss. Gray / RGB / RGBA input, alpha preserved, clamp-to-edge borders, validated parameters, cancellation and live progress. |
| **Correctness** | Sequential and parallel share the same per-row code → **bit-identical output** for every algorithm, thread count, schedule and chunk size (verified on every run and by the test-suite). |
| **Benchmark** | Thread-scaling over any thread list, any image sizes, several algorithms at once; warm-up + repetitions; **min / mean / median / max / std**; speedup & efficiency on a selectable basis; best configuration highlighted; live table & charts; safe Stop. |
| **Scheduling** | static vs dynamic vs guided × chunk sizes for the same image / algorithm / threads, interleaved **round-robin** for fairness; best schedule and % difference. |
| **Amdahl** | Theoretical curve, measured points, **least-squares estimate of P** with R², Karp–Flatt serial fraction, what-if P slider; theoretical values always labelled as such. |
| **Image quality** | MSE, PSNR (per channel and overall), max difference, changed pixels, RGB + luminance histograms, difference heatmap, before/after slider viewer with zoom/pan and pixel inspection, salt-and-pepper **denoising experiment**. |
| **Monitor** | Live CPU (total + per logical processor), system and app memory, OpenMP thread settings, current job/progress — or an explicit *Unavailable* state. |
| **Reports** | Multi-page academic PDF (hardware, methodology, statistics, charts, Amdahl, scheduling, data-derived observations, conclusion) and CSV export; seven chart types exportable as PNG / PDF / SVG. |
| **GUI** | Dark, DPI-aware Tkinter/ttk interface with sidebar navigation, eight pages, background jobs (never freezes), drag-and-drop of images (optional `tkinterdnd2`). |

## Architecture

```
 Tkinter GUI (pages, charts)            Python 3 — gui/
        │  worker thread + queue (GUI never blocks)
        ▼
 engine.py  ── ctypes, validation ──►  build/imgproc.dll | libimgproc.so     C++17 — engine/
                                         ip_run(): sequential loop  (threads = 0)
                                                   OpenMP team      (threads ≥ 1)
                                                     #pragma omp for schedule(runtime)
```

* **All computation is in C++.** Python decodes / encodes image files (Pillow), draws charts
  (Matplotlib) and writes reports. Histograms, image comparison (MSE) and noise generation are
  also C++ (parallel, with per-thread accumulators).
* ctypes **releases the GIL** during each C call, so OpenMP threads run freely and the Tk event
  loop keeps running. Jobs run on a worker thread; results return through a queue polled by the
  Tk main loop (the only thread-safe way to update Tkinter). Cancellation sets an atomic flag the
  C++ row loops check.
* Engine timing uses `std::chrono::steady_clock` inside C++, so Python overhead is not measured.

### Directory structure

```
PDC_Image_Processing/
├── engine/
│   ├── imgproc.h            C API (algorithms, params struct, status codes, job control)
│   ├── imgproc.cpp          sequential + OpenMP implementations
│   └── bench.cpp            command-line benchmark (statistics, schedules, chunks, CSV)
├── gui/
│   ├── app.py               main window: sidebar, routing, status bar, engine loading
│   ├── engine.py            ctypes bridge + algorithm registry + validation
│   ├── theme.py             dark design system (colours, fonts, ttk styles, DPI scaling)
│   ├── components/          widgets.py · compare_viewer.py · live_charts.py
│   ├── core/                benchmark.py (experiment runners & data model) · state.py · tasks.py
│   ├── pages/               dashboard · processing · benchmark · scheduling · quality ·
│   │                        monitor · reports · about
│   └── utils/               metrics.py · charts.py · report_generator.py · system_info.py ·
│                            image_utils.py
├── tests/                   pytest suite (297 tests)
├── tools/screenshots.py     drives the real GUI end-to-end and captures docs/ screenshots
├── results/                 experiments/*.json (saved runs) · CSV exports · sample_results.csv
├── reports/                 generated PDF reports
├── docs/                    screenshots
├── build_windows.bat  run_windows.bat  requirements.txt
```

## Installation & build

Requirements: a C++17 compiler **with OpenMP**, Python **3.9+** with Tkinter, and the packages in
`requirements.txt` (NumPy, Pillow, Matplotlib; optional psutil for monitoring and tkinterdnd2 for
drag-and-drop; pytest for tests).

### Windows 11 (PowerShell + MSYS2 UCRT64)

1. Install [MSYS2](https://www.msys2.org/), open the **MSYS2 UCRT64** shell and install GCC:
   `pacman -S mingw-w64-ucrt-x86_64-gcc`
2. Add `C:\msys64\ucrt64\bin` to your PATH (the build script also finds it automatically).
3. In PowerShell, in the project folder:

```powershell
python -m pip install -r requirements.txt
```

```powershell
.\build_windows.bat
```

The script works from any folder and with paths containing spaces. It builds `build\imgproc.dll`
and `build\bench.exe` with `-O3 -fopenmp -ffp-contract=off` and **static runtime linking**, so the
DLL depends only on Windows system DLLs (no `libgomp-1.dll` / `libstdc++-6.dll` needed at run time).
Use `.\build_windows.bat nopause` in scripts.

## Running

```powershell
.\run_windows.bat
```
(uses the project's `.venv` if it works, installs missing packages and builds the engine on first run), or directly:

```powershell
.venv\Scripts\python gui\app.py
```
If the engine is missing, the app explains how to build it and offers to run
`build_windows.bat` for you.

## The GUI

| Page | Purpose |
|---|---|
| **Dashboard** | Engine/OpenMP status, logical processors, the latest *real* benchmark (with timestamp), quick actions, speedup overview, this session's activity. |
| **Image Processing** | Open (or drag in) an image, generate a synthetic test image, add salt-and-pepper noise; choose an algorithm and its parameters; **Seq vs Parallel / Sequential / Parallel** mode; threads, schedule, chunk, repetitions, warm-up; live progress and Cancel; timing statistics, speedup, efficiency, correctness, Canny's measured serial section; save the output. |
| **Performance Benchmark** | Thread-scaling experiments (see methodology); results table with the best configuration per series; charts: execution time (±std), speedup (+ideal), efficiency, sequential vs best parallel, image size vs time, and the **Amdahl's law** tab. Export CSV, save one or all charts (PNG/PDF/SVG), reload saved runs. |
| **Scheduling Analysis** | static / dynamic / guided × chunk sizes; best schedule, best time and speedup, worst-vs-best spread; time and speedup charts; explanation of each schedule. |
| **Image Quality** | Reference A vs B: MSE, PSNR, max \|Δ\|, changed pixels, per-channel table; before/after slider viewer (wheel = zoom, drag = pan, hover = pixel values); difference heatmap; histograms; one-click *parallel vs sequential* check and *denoising experiment*. |
| **Performance Monitor** | Live CPU total / per logical processor, system memory, app RSS, OpenMP threads, current job and progress (1 sample/s via psutil; *Unavailable* without psutil). |
| **Experimental Reports** | Select experiments (this session or saved), preview the data-derived observations, add optional notes, generate the PDF, export a combined CSV. |
| **About** | Project, team, architecture diagram and technologies. |

| | |
|---|---|
| ![Processing](docs/screenshot_processing.png) | ![Benchmark](docs/screenshot_benchmark.png) |
| ![Amdahl](docs/screenshot_amdahl.png) | ![Scheduling](docs/screenshot_scheduling.png) |
| ![Quality](docs/screenshot_quality.png) | ![Heatmap](docs/screenshot_heatmap.png) |
| ![Monitor](docs/screenshot_monitor.png) | ![Reports](docs/screenshot_reports.png) |

## Algorithms

| # | Algorithm | Parameters | Parallel structure |
|---|---|---|---|
| 0 | **Sobel edge detection** | — | grayscale pass → 3×3 Gx/Gy magnitude pass |
| 1 | **Gaussian blur** | kernel 3–31 (odd), σ (0 = k/6) | full 2-D k×k convolution (k² MACs/sample — the compute-heavy one) |
| 2 | **Sharpening** | — | 3×3 `[0 -1 0; -1 5 -1; 0 -1 0]` |
| 3 | **Grayscale** | — | BT.601 luma `0.299R + 0.587G + 0.114B`, replicated to RGB (memory-bound) |
| 4 | **Negative** | — | `255 − v` (most memory-bound) |
| 5 | **Median filter** | window 3–15 (odd) | per-channel k×k median; 3×3 uses a 19-exchange sorting network, larger windows `nth_element` on a stack buffer |
| 6 | **Canny edge detection** | kernel, σ, low/high thresholds | grayscale → separable Gaussian (2 passes) → Sobel magnitude + quantised direction → non-maximum suppression + double threshold → **hysteresis (sequential)** → output |
| 7 | **Emboss** | strength 0.1–10 | 3×3 `s·[-1 -1 0; -1 0 1; 0 1 1]` + 128 bias |

Borders use clamp-to-edge; alpha is copied unchanged; Sobel/Canny/Grayscale produce gray values
replicated into the colour channels.

**Canny** is the complete pipeline, not a re-labelled Sobel. Hysteresis — growing edges from
strong pixels through 8-connected weak pixels — is a data-dependent graph traversal, kept
sequential on purpose. Its time is measured separately (`serial_seconds`) and is a directly
measured serial fraction for the Amdahl discussion (≈2% of the sequential run here).

## How the parallelisation works

```cpp
#pragma omp parallel num_threads(threads)
{
    #pragma omp for schedule(runtime) nowait   // kind + chunk set via omp_set_schedule()
    for (int y = 0; y < height; ++y)
        process_row(y);        // reads shared read-only input, writes only output row y
}                              // implicit barrier = end of this pass
```

* **Row-wise domain decomposition.** Each output row depends only on read-only input rows, so
  threads need no locks or atomics; multi-pass algorithms (Sobel, Canny) are separated by the
  barrier at the end of each loop.
* **Same code path.** `threads = 0` runs a plain C++ loop (the true sequential baseline);
  `threads ≥ 1` runs the OpenMP loop with exactly that many threads (`omp_set_dynamic(0)`).
* **Reductions without false sharing.** Histogram and comparison keep private per-thread
  accumulators and merge once in a critical section; integer accumulation makes MSE exact and
  independent of the thread count. Progress / cancel counters live on separate cache lines and
  progress is published once per 32 rows.
* **Determinism.** No `-ffast-math`, `-ffp-contract=off`, and per-pixel arithmetic in a fixed
  order, so floating-point results are identical in every configuration.
* **Memory.** Multi-pass scratch buffers come from a reusable, grow-only workspace (no
  per-call allocation or hidden serial `memset`); the convolution has a clamp-free interior fast
  path and accumulates the three colour channels together.

Engine optimisations were measured against the original v1 engine on the same machine and images
(3000×3000 RGB, median of 5) with **bit-identical output**: Gaussian 7×7 6.11 s → 2.34 s (2.6×),
Sharpen 2.28 s → 1.18 s (1.9×), Sobel 219 ms → 166 ms (1.3×) sequential, and similarly in parallel.
The workspace change gave a small, noise-level gain (Canny 2000², 12 threads: 5.56× → 5.79×).

### OpenMP scheduling strategies

* **static** — rows are divided before the loop (equal blocks, or round-robin chunks if a chunk
  is given). Lowest overhead; ideal when rows cost the same *and* cores are equally fast.
* **dynamic** — threads take the next chunk from a shared queue when they finish one. Balances
  uneven work or uneven cores, at the cost of one synchronised dequeue per chunk.
* **guided** — like dynamic, but chunks start large and shrink towards the chunk size.
* **chunk** — rows per work item; `0` uses the OpenMP default.

On hybrid CPUs (performance + efficiency cores, like the i5-1345U the engine was developed on) dynamic/guided can
beat static even for uniform rows, because equal blocks finish at different speeds.

## Benchmarking methodology

1. **Sequential baseline** = threads 0 (no OpenMP). **1 thread** is measured separately — it is an
   OpenMP run with one thread and includes the runtime overhead.
2. **Warm-up** runs (default 1) before timing each configuration: page faults, caches, thread-pool
   creation.
3. **Repetitions** (default 5) timed in C++; all statistics are kept: min, mean, median, max,
   sample standard deviation (n−1) and coefficient of variation.
4. **Speedup / efficiency basis** is selectable (median by default — robust to OS noise).
5. **Verification**: every parallel output is compared with the sequential output (exact).
6. **Fairness (round-robin)**: in both experiments every configuration being compared (all
   thread counts of an algorithm, or all schedules) is warmed up first, then the timed
   repetitions are interleaved round-robin. A laptop's clock drifts by up to 2× over minutes
   (turbo budget, thermal limits, background load); timed back-to-back, a slow phase would land
   on one configuration and distort its speedup, interleaved it affects all of them equally.
   Scheduling: on Stop, all configurations are trimmed to the same completed repetition count.
7. **Stop** cancels the running C++ loop within one row; completed algorithms (thread scaling) and
   rounds (scheduling) are kept and the experiment is marked *stopped early*.

Every completed run is saved to `results/experiments/*.json`; the dashboard and reports show the
latest saved run with its timestamp. Nothing is ever estimated and shown as measured.

### Formulas

* Speedup `S(N) = T_sequential / T_parallel(N)`
* Efficiency `E(N) = S(N) / N`
* Karp–Flatt serial fraction `e(N) = (1/S − 1/N) / (1 − 1/N)`

### Amdahl's law

`S(N) = 1 / ((1 − P) + P / N)` with P the parallelisable fraction. The app estimates P by least
squares on the measured points (`1/S − 1 = P·(1/N − 1)`, a line through the origin), reports R²
and the theoretical limit `1/(1 − P)`, and lets you overlay a what-if P. These curves are
**theoretical** and labelled so; dots are **measured**. Super-linear points (S > N) or parallel
slow-downs are flagged, and a poor R² is explained: memory bandwidth, SMT / hybrid cores and
per-loop overheads are not part of Amdahl's model.

## Image-quality metrics

* `MSE = Σ (A − B)² / (pixels × channels)` (per channel and overall, exact integer sums in C++)
* `PSNR = 10 · log10(255² / MSE)` dB — ∞ for identical images
* Max |A − B|, percentage of changed pixels, per-channel and luminance histograms, |A − B| heatmap
  (reduced for display with block-maximum so no difference is hidden)

PSNR/MSE are meaningful when B is *supposed* to reproduce A — parallel vs sequential output
(expect MSE 0) or a denoised image vs the clean original. For filters that intentionally change
the image (edges, blur, negative) a low PSNR is expected and is **not** a quality score. The
*denoising experiment* adds salt-and-pepper noise to the clean input, removes it with the parallel
median filter and reports PSNR before/after. Images of different sizes are never resized
automatically.

## Reports and exports

* **PDF** (Experimental Reports page): project & team, hardware/OS/CPU/logical processors/RAM,
  compiler & OpenMP version, methodology, configuration, summary and full statistics tables,
  performance charts, Amdahl table (P, R², limit, Karp–Flatt) and curves, limitations, scheduling
  table and charts, observations generated by explicit rules from the numbers, optional author
  notes (separately labelled) and a conclusion. Example: `reports/PDC_Report_sample.pdf`.
* **CSV**: per-measurement statistics, speedups on all bases, efficiency, serial section,
  correctness (`results/sample_experiment_results.csv` is a real export).
* **Charts**: *Save this chart…* or *Save graphs…* (all charts) as PNG, PDF or SVG, rendered in a
  light print theme.

## Command-line benchmark

```powershell
.\build\bench.exe --sizes 2000,4000 --threads 1,2,4,8,12 --filters 1,5,6 --schedules 0,1,2 --chunks 0,16 --reps 5 --warmup 1 --csv results\bench.csv
```
Prints min/median/mean/max/std, speedup, efficiency and the correctness check for every
configuration; `--help` lists the algorithm ids (0 Sobel … 7 Emboss).

## Tests

```powershell
python -m pytest -q tests
```
297 tests: every algorithm × gray/RGB/RGBA × boundary shapes (1×1, 1×N, N×1, 2×2, 3×3, odd sizes)
× threads × schedules × chunks must equal the sequential output; reference implementations for
Sobel, Gaussian, Sharpen, Median, Emboss, Grayscale, Negative; Canny thinness, thresholds and
hysteresis; invalid parameters at both the Python and the C API level; memory-error reporting;
cancellation and progress; histogram/compare/noise; statistics, Amdahl fit, Karp–Flatt, PSNR;
benchmark runners, cancellation, CSV/JSON round-trip, CLI; PDF generation; image I/O; and GUI
smoke tests that start the real application and run jobs through every page.

`python tools/screenshots.py` drives the whole GUI end-to-end and regenerates `docs/`.

## Measured results

11th Gen Intel Core i7-1185G7 (4 cores, 8 logical processors, all cores identical), 16 GB RAM,
Windows 11 Pro on AC power (Balanced plan), GCC 16.2 (MSYS2 UCRT64), OpenMP 5.2. Static
schedule, 7 timed repetitions + 2 warm-up, interleaved round-robin, medians. Saved run:
`results/experiments/thread_scaling_20261127_213743.json` (2026-11-27); PDF:
`reports/PDC_Report_sample.pdf`.

| Image | Algorithm | Sequential | 2 threads | 4 threads | 6 threads | 8 threads (efficiency) | Est. P |
|---|---|---:|---:|---:|---:|---:|---:|
| 2000² | Gaussian 7×7 | 251.8 ms | 1.64× | 2.49× | 3.12× | 3.59× (45%) | 0.810 |
| 2000² | Median 3×3 | 567.1 ms | 1.92× | 3.25× | 4.22× | 4.90× (61%) | 0.920 |
| 2000² | Canny | 107.3 ms | 1.83× | 2.73× | 3.24× | 3.80× (47%) | 0.846 |
| 2000² | Negative | 1.8 ms | 0.87× | 0.93× | 0.87× | 0.90× (11%) | – |
| 4000² | Gaussian 7×7 | 1110.1 ms | 1.81× | 2.66× | 3.17× | 3.20× (40%) | 0.820 |
| 4000² | Median 3×3 | 4138.0 ms | 1.81× | 3.82× | 6.19× | 7.81× (98%)\* | 0.985 |
| 4000² | Canny | 447.8 ms | 1.90× | 2.84× | 3.41× | 3.83× (48%) | 0.862 |
| 4000² | Negative | 8.1 ms | 0.96× | 0.98× | 0.95× | 0.97× (12%) | – |

Compute-bound filters reach 3.2–4.9× on 4 cores (8 hyper-threads); the memory-bound negative
does not speed up at all (one core already saturates memory bandwidth). \*The 4000² median's
sequential runs slowed from 2.8 s to 4.3 s during the run (laptop turbo / power management under
sustained load; parallel runs stayed steady), which inflates that speedup; a short separate
re-measurement gave 2.4 s sequential and 4.1× at 8 threads.

Scheduling, Canny 2000², 8 threads (`scheduling_20261127_214052.json`): all 12 schedule × chunk
combinations lie within 8.5% (static default 27.0 ms, 4.07×, fastest; guided chunk 64 29.3 ms,
slowest). With identical cores and equal-cost rows, static's zero dispatch overhead wins. On a
hybrid P/E-core CPU (the original development laptop, i5-1345U) guided was 44.5% faster than
static, because equal static blocks finish at different speeds. All outputs bit-identical to
sequential. Results depend on hardware, power plan and background load; re-run on your machine.

## Troubleshooting

| Problem | Fix |
|---|---|
| *Engine library not found* | Run `.\build_windows.bat`. The app offers to build it for you. |
| `g++` not found | Install MSYS2 UCRT64 GCC and add `C:\msys64\ucrt64\bin` to PATH. |
| *older version (ip_run is missing)* | An old `imgproc.dll` from v1 is in `build\` — rebuild. |
| DLL load error mentioning libgomp | You linked OpenMP dynamically; rebuild with `build_windows.bat` (static) or put `libgomp-1.dll` next to the DLL. |
| "compiled without OpenMP" in the sidebar | The compiler ignored `-fopenmp` (e.g. Apple clang). Use GCC. |
| Monitor shows *Unavailable* | `python -m pip install psutil` |
| Drag-and-drop does nothing | `python -m pip install tkinterdnd2` (Open image… always works). |
| Blurry text on Windows | The app enables per-monitor DPI awareness; check Windows display scaling settings. |
| Speedup below expectation / noisy | Plug in the laptop, use a high-performance power plan, close background apps, increase repetitions, use larger images. |

## Known limitations

* Canny's hysteresis is intentionally sequential (measured and reported as the serial fraction).
* Progress / cancellation are process-global in the engine: one processing job runs at a time
  (the GUI enforces this; parallelism happens inside the job).
* Gaussian blur uses the full 2-D kernel on purpose (compute-heavy benchmark, unchanged
  semantics from v1); Canny's internal smoothing uses a separable kernel.
* Image files are limited to 400 MP by the Pillow safety limit set in the app and to 65536 px per
  side by the engine; an 8000² Canny run needs ~0.6 GB of scratch memory (9 bytes/pixel) plus the input and output images.
* `results/sample_results.csv` is the original v1 measurement (4-core VM), kept for reference.
