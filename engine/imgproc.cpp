/*
 * imgproc.cpp - Sequential and OpenMP image-processing algorithms.
 *
 * Parallel model (row-wise domain decomposition)
 * ----------------------------------------------
 * Every algorithm is written as one or more passes over the image rows. In a
 * pass, output row y only *reads* shared read-only buffers and *writes* its
 * own row of the destination buffer, so rows can be computed by different
 * threads with no locks, atomics or reductions. Two passes are separated by
 * the implicit barrier at the end of the OpenMP loop.
 *
 *   threads == 0  -> plain sequential loop (the baseline, no OpenMP at all)
 *   threads  > 0  -> "#pragma omp for schedule(runtime)" with exactly that
 *                    many threads; the schedule kind / chunk are set with
 *                    omp_set_schedule() right before the loop.
 *
 * Because the per-row code is identical in both modes, sequential and
 * parallel outputs are bit-for-bit identical (verified by the test-suite).
 *
 * Borders use "clamp to edge": a neighbour outside the image takes the value
 * of the nearest edge pixel. Alpha (4th channel) is copied unchanged.
 *
 * The only inherently sequential stage is Canny's hysteresis edge tracking
 * (a graph traversal along connected edges). Its time is reported separately
 * as `serial_seconds` so it can be used in the Amdahl's-law analysis.
 */
#include "imgproc.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

/* ------------------------------------------------------------------------
 * Job control. The counters live on separate cache lines so the progress
 * counter being updated does not invalidate the (read-mostly) cancel flag
 * in every core's cache (false sharing).
 * ---------------------------------------------------------------------- */
struct alignas(64) CancelFlag { std::atomic<int> v{0}; };
struct alignas(64) Counter    { std::atomic<long long> v{0}; };
CancelFlag g_cancel;
Counter    g_done;
Counter    g_total;

struct Cancelled {};

/* Execution settings shared by all passes of one ip_run() call. */
struct Exec {
    int threads;
    int schedule;
    int chunk;
    int regions;
};

inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

inline uint8_t saturate(float v) {
    if (v <= 0.0f) return 0;
    if (v >= 255.0f) return 255;
    return static_cast<uint8_t>(v + 0.5f);
}

inline double now_seconds() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

/*
 * Reusable scratch workspace for multi-pass algorithms (Sobel, Canny).
 * Allocating fresh buffers on every call costs page faults on first touch on
 * every run; keeping one grow-only buffer avoids that for repeated runs (the
 * benchmark case). Uninitialised on purpose: the first write happens inside
 * the parallel loops instead of in a hidden serial memset. The mutex also
 * serialises concurrent ip_run() calls, which share the progress counters.
 */
struct Workspace {
    std::mutex lock;
    std::unique_ptr<unsigned char[]> buf;
    size_t cap = 0;
    unsigned char *get(size_t bytes) {
        if (bytes > cap) {
            buf.reset();
            buf.reset(new unsigned char[bytes]);   // may throw std::bad_alloc
            cap = bytes;
        }
        return buf.get();
    }
    void release() { buf.reset(); cap = 0; }
};
Workspace g_ws;

inline bool cancelled() { return g_cancel.v.load(std::memory_order_relaxed) != 0; }

/*
 * Run body(y) for every row y in [0, rows).
 * Progress is published in batches of 32 rows per thread to keep atomic
 * traffic negligible. The body itself must never throw.
 */
template <class Body>
void for_each_row(Exec &ex, int rows, Body body) {
    ex.regions++;
    constexpr long long BATCH = 32;
#ifdef _OPENMP
    if (ex.threads > 0) {
        omp_sched_t kind = omp_sched_static;
        if (ex.schedule == IP_SCHED_DYNAMIC) kind = omp_sched_dynamic;
        else if (ex.schedule == IP_SCHED_GUIDED) kind = omp_sched_guided;
        omp_set_schedule(kind, ex.chunk > 0 ? ex.chunk : 0);

        #pragma omp parallel num_threads(ex.threads)
        {
            long long local = 0;
            #pragma omp for schedule(runtime) nowait
            for (int y = 0; y < rows; ++y) {
                if (!cancelled()) body(y);
                if (++local == BATCH) {
                    g_done.v.fetch_add(local, std::memory_order_relaxed);
                    local = 0;
                }
            }
            if (local) g_done.v.fetch_add(local, std::memory_order_relaxed);
        } /* implicit barrier: all rows of this pass are finished */
    } else
#endif
    {
        long long local = 0;
        for (int y = 0; y < rows; ++y) {
            if (!cancelled()) body(y);
            if (++local == BATCH) {
                g_done.v.fetch_add(local, std::memory_order_relaxed);
                local = 0;
            }
        }
        if (local) g_done.v.fetch_add(local, std::memory_order_relaxed);
    }
    if (cancelled()) throw Cancelled{};
}

inline void copy_alpha(const uint8_t *src_row, uint8_t *dst_row, int w, int c) {
    if (c != 4) return;
    for (int x = 0; x < w; ++x) dst_row[x * 4 + 3] = src_row[x * 4 + 3];
}

inline uint8_t luma(const uint8_t *p) {
    return saturate(0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2]);
}

/* ======================================================================
 * Generic k x k convolution (Gaussian, Sharpen, Emboss)
 * NC = number of colour channels filtered together (1 or 3).
 * The accumulation order for each channel is (ky, kx) ascending in both the
 * border and the interior path, so the result does not depend on the path.
 * ==================================================================== */
template <int NC>
void convolve_t(const uint8_t *in, uint8_t *out, int w, int h, int c,
                const float *k, int ks, float bias, Exec &ex) {
    const int r = ks / 2;
    const int x0 = std::min(r, w);              // interior is [x0, x1)
    const int x1 = std::max(w - r, x0);
    const size_t stride = static_cast<size_t>(w) * c;

    for_each_row(ex, h, [&](int y) {
        const uint8_t *rows[IP_KSIZE_MAX];
        for (int ky = 0; ky < ks; ++ky)
            rows[ky] = in + static_cast<size_t>(clampi(y + ky - r, 0, h - 1)) * stride;
        uint8_t *dst = out + static_cast<size_t>(y) * stride;

        auto border_px = [&](int x) {
            float acc[NC] = {};
            for (int ky = 0; ky < ks; ++ky) {
                const uint8_t *src = rows[ky];
                const float *krow = k + ky * ks;
                for (int kx = 0; kx < ks; ++kx) {
                    const uint8_t *p = src + clampi(x + kx - r, 0, w - 1) * c;
                    for (int ch = 0; ch < NC; ++ch) acc[ch] += krow[kx] * p[ch];
                }
            }
            for (int ch = 0; ch < NC; ++ch) dst[x * c + ch] = saturate(acc[ch] + bias);
        };

        for (int x = 0; x < x0; ++x) border_px(x);
        for (int x = x0; x < x1; ++x) {              // no clamping needed here
            float acc[NC] = {};
            for (int ky = 0; ky < ks; ++ky) {
                const uint8_t *p = rows[ky] + (x - r) * c;
                const float *krow = k + ky * ks;
                for (int kx = 0; kx < ks; ++kx, p += c)
                    for (int ch = 0; ch < NC; ++ch) acc[ch] += krow[kx] * p[ch];
            }
            for (int ch = 0; ch < NC; ++ch) dst[x * c + ch] = saturate(acc[ch] + bias);
        }
        for (int x = x1; x < w; ++x) border_px(x);

        copy_alpha(in + static_cast<size_t>(y) * stride, dst, w, c);
    });
}

void convolve(const uint8_t *in, uint8_t *out, int w, int h, int c,
              const std::vector<float> &kernel, int ks, float bias, Exec &ex) {
    if (c == 1) convolve_t<1>(in, out, w, h, c, kernel.data(), ks, bias, ex);
    else        convolve_t<3>(in, out, w, h, c, kernel.data(), ks, bias, ex);
}

std::vector<float> gaussian_kernel_2d(int ks, float sigma) {
    if (sigma <= 0.0f) sigma = ks / 6.0f;
    if (sigma < 0.3f) sigma = 0.3f;
    std::vector<float> k(static_cast<size_t>(ks) * ks);
    const int r = ks / 2;
    double total = 0.0;
    for (int y = -r; y <= r; ++y)
        for (int x = -r; x <= r; ++x) {
            const double v = std::exp(-(x * x + y * y) / (2.0 * sigma * sigma));
            k[(y + r) * ks + (x + r)] = static_cast<float>(v);
            total += v;
        }
    for (float &v : k) v = static_cast<float>(v / total);
    return k;
}

std::vector<float> gaussian_kernel_1d(int ks, float sigma) {
    if (sigma <= 0.0f) sigma = ks / 6.0f;
    if (sigma < 0.3f) sigma = 0.3f;
    std::vector<float> k(ks);
    const int r = ks / 2;
    double total = 0.0;
    for (int i = -r; i <= r; ++i) {
        const double v = std::exp(-(i * i) / (2.0 * sigma * sigma));
        k[i + r] = static_cast<float>(v);
        total += v;
    }
    for (float &v : k) v = static_cast<float>(v / total);
    return k;
}

/* ======================================================================
 * Grayscale helper pass: gray[y*w + x] = luma(in)  (parallel)
 * ==================================================================== */
void to_gray_u8(const uint8_t *in, uint8_t *gray, int w, int h, int c, Exec &ex) {
    for_each_row(ex, h, [&](int y) {
        const uint8_t *src = in + static_cast<size_t>(y) * w * c;
        uint8_t *g = gray + static_cast<size_t>(y) * w;
        if (c == 1) {
            std::memcpy(g, src, w);
        } else {
            for (int x = 0; x < w; ++x) g[x] = luma(src + x * c);
        }
    });
}

/* ======================================================================
 * Sobel edge detection
 * ==================================================================== */
void sobel(const uint8_t *in, uint8_t *out, int w, int h, int c, Exec &ex) {
    const size_t n = static_cast<size_t>(w) * h;
    uint8_t *gray = g_ws.get(n);
    to_gray_u8(in, gray, w, h, c, ex);
    const uint8_t *G = gray;

    for_each_row(ex, h, [&](int y) {
        const uint8_t *r0 = G + static_cast<size_t>(clampi(y - 1, 0, h - 1)) * w;
        const uint8_t *r1 = G + static_cast<size_t>(y) * w;
        const uint8_t *r2 = G + static_cast<size_t>(clampi(y + 1, 0, h - 1)) * w;
        uint8_t *dst = out + static_cast<size_t>(y) * w * c;

        auto emit = [&](int x, int gx, int gy) {
            const uint8_t m = saturate(std::sqrt(static_cast<float>(gx * gx + gy * gy)));
            for (int ch = 0; ch < c; ++ch) dst[x * c + ch] = m;
        };
        auto px = [&](int x, int xl, int xr) {
            const int gx = (r0[xr] + 2 * r1[xr] + r2[xr]) - (r0[xl] + 2 * r1[xl] + r2[xl]);
            const int gy = (r2[xl] + 2 * r2[x] + r2[xr]) - (r0[xl] + 2 * r0[x] + r0[xr]);
            emit(x, gx, gy);
        };
        if (w == 1) { px(0, 0, 0); }
        else {
            px(0, 0, 1);
            for (int x = 1; x < w - 1; ++x) px(x, x - 1, x + 1);
            px(w - 1, w - 2, w - 1);
        }
        copy_alpha(in + static_cast<size_t>(y) * w * c, dst, w, c);
    });
}

/* ======================================================================
 * Grayscale and negative (point operations, memory-bound)
 * ==================================================================== */
void grayscale(const uint8_t *in, uint8_t *out, int w, int h, int c, Exec &ex) {
    for_each_row(ex, h, [&](int y) {
        const uint8_t *src = in + static_cast<size_t>(y) * w * c;
        uint8_t *dst = out + static_cast<size_t>(y) * w * c;
        if (c == 1) { std::memcpy(dst, src, w); return; }
        for (int x = 0; x < w; ++x) {
            const uint8_t g = luma(src + x * c);
            dst[x * c] = dst[x * c + 1] = dst[x * c + 2] = g;
            if (c == 4) dst[x * c + 3] = src[x * c + 3];
        }
    });
}

void negative(const uint8_t *in, uint8_t *out, int w, int h, int c, Exec &ex) {
    for_each_row(ex, h, [&](int y) {
        const uint8_t *src = in + static_cast<size_t>(y) * w * c;
        uint8_t *dst = out + static_cast<size_t>(y) * w * c;
        const int n = w * c;
        if (c == 4) {
            for (int i = 0; i < n; i += 4) {
                dst[i] = 255 - src[i]; dst[i + 1] = 255 - src[i + 1];
                dst[i + 2] = 255 - src[i + 2]; dst[i + 3] = src[i + 3];
            }
        } else {
            for (int i = 0; i < n; ++i) dst[i] = static_cast<uint8_t>(255 - src[i]);
        }
    });
}

/* ======================================================================
 * Median filter
 * ==================================================================== */
#define IP_SORT2(a, b) { if (p[a] > p[b]) { const uint8_t t_ = p[a]; p[a] = p[b]; p[b] = t_; } }
/* Median of 9 values with the classic 19-exchange network (Paeth / Devillard). */
inline uint8_t median9(uint8_t *p) {
    IP_SORT2(1, 2); IP_SORT2(4, 5); IP_SORT2(7, 8); IP_SORT2(0, 1); IP_SORT2(3, 4);
    IP_SORT2(6, 7); IP_SORT2(1, 2); IP_SORT2(4, 5); IP_SORT2(7, 8); IP_SORT2(0, 3);
    IP_SORT2(5, 8); IP_SORT2(4, 7); IP_SORT2(3, 6); IP_SORT2(1, 4); IP_SORT2(2, 5);
    IP_SORT2(4, 7); IP_SORT2(4, 2); IP_SORT2(6, 4); IP_SORT2(4, 2);
    return p[4];
}
#undef IP_SORT2

void median(const uint8_t *in, uint8_t *out, int w, int h, int c, int k, Exec &ex) {
    const int r = k / 2, n = k * k, mid = n / 2;
    const int color = c == 4 ? 3 : c;
    const size_t stride = static_cast<size_t>(w) * c;

    for_each_row(ex, h, [&](int y) {
        const uint8_t *rows[IP_MEDIAN_MAX];
        for (int ky = 0; ky < k; ++ky)
            rows[ky] = in + static_cast<size_t>(clampi(y + ky - r, 0, h - 1)) * stride;
        uint8_t *dst = out + static_cast<size_t>(y) * stride;
        uint8_t win[IP_MEDIAN_MAX * IP_MEDIAN_MAX];   // per-thread scratch (stack)

        for (int x = 0; x < w; ++x) {
            int xs[IP_MEDIAN_MAX];
            for (int kx = 0; kx < k; ++kx) xs[kx] = clampi(x + kx - r, 0, w - 1) * c;
            for (int ch = 0; ch < color; ++ch) {
                int i = 0;
                for (int ky = 0; ky < k; ++ky)
                    for (int kx = 0; kx < k; ++kx) win[i++] = rows[ky][xs[kx] + ch];
                if (k == 3) {
                    dst[x * c + ch] = median9(win);
                } else {
                    std::nth_element(win, win + mid, win + n);
                    dst[x * c + ch] = win[mid];
                }
            }
        }
        copy_alpha(in + static_cast<size_t>(y) * stride, dst, w, c);
    });
}

/* ======================================================================
 * Canny edge detection - full pipeline
 *   1. grayscale (float)                         parallel
 *   2. Gaussian smoothing (separable, 2 passes)  parallel
 *   3. Sobel gradient magnitude + direction      parallel
 *   4. non-maximum suppression + double thresh.  parallel
 *   5. hysteresis edge tracking                  SEQUENTIAL (graph walk)
 *   6. write output                              parallel
 * ==================================================================== */
enum : uint8_t { C_NONE = 0, C_WEAK = 1, C_STRONG = 2, C_EDGE = 3 };

void canny(const uint8_t *in, uint8_t *out, int w, int h, int c,
           const ip_params &p, Exec &ex, double &serial_seconds) {
    const size_t n = static_cast<size_t>(w) * h;
    unsigned char *ws = g_ws.get(n * (2 * sizeof(float) + 1));
    float *a = reinterpret_cast<float *>(ws);                  // gray, later smoothed
    float *b = reinterpret_cast<float *>(ws + n * sizeof(float)); // h-blur, later magnitude
    uint8_t *e = ws + 2 * n * sizeof(float);                   // direction, later class

    // 1. grayscale
    for_each_row(ex, h, [&](int y) {
        const uint8_t *src = in + static_cast<size_t>(y) * w * c;
        float *g = a + static_cast<size_t>(y) * w;
        if (c == 1) for (int x = 0; x < w; ++x) g[x] = src[x];
        else for (int x = 0; x < w; ++x) {
            const uint8_t *q = src + x * c;
            g[x] = 0.299f * q[0] + 0.587f * q[1] + 0.114f * q[2];
        }
    });

    // 2. separable Gaussian smoothing: horizontal a -> b, vertical b -> a
    const std::vector<float> k1 = gaussian_kernel_1d(p.ksize, p.sigma);
    const int ks = p.ksize, r = ks / 2;
    for_each_row(ex, h, [&](int y) {
        const float *src = a + static_cast<size_t>(y) * w;
        float *dst = b + static_cast<size_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            float s = 0.0f;
            for (int i = 0; i < ks; ++i) s += k1[i] * src[clampi(x + i - r, 0, w - 1)];
            dst[x] = s;
        }
    });
    for_each_row(ex, h, [&](int y) {
        float *dst = a + static_cast<size_t>(y) * w;
        for (int x = 0; x < w; ++x) dst[x] = 0.0f;
        for (int i = 0; i < ks; ++i) {           // row-major access, same order per pixel
            const float *src = b + static_cast<size_t>(clampi(y + i - r, 0, h - 1)) * w;
            const float kv = k1[i];
            for (int x = 0; x < w; ++x) dst[x] += kv * src[x];
        }
    });

    // 3. gradient magnitude (b) and quantised direction (e)
    //    0: horizontal gradient, 1: 45 deg (down-right), 2: vertical, 3: 135 deg
    for_each_row(ex, h, [&](int y) {
        const float *r0 = a + static_cast<size_t>(clampi(y - 1, 0, h - 1)) * w;
        const float *r1 = a + static_cast<size_t>(y) * w;
        const float *r2 = a + static_cast<size_t>(clampi(y + 1, 0, h - 1)) * w;
        float *mag = b + static_cast<size_t>(y) * w;
        uint8_t *dir = e + static_cast<size_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            const int xl = x > 0 ? x - 1 : 0, xr = x < w - 1 ? x + 1 : w - 1;
            const float gx = (r0[xr] + 2.0f * r1[xr] + r2[xr]) - (r0[xl] + 2.0f * r1[xl] + r2[xl]);
            const float gy = (r2[xl] + 2.0f * r2[x] + r2[xr]) - (r0[xl] + 2.0f * r0[x] + r0[xr]);
            mag[x] = std::sqrt(gx * gx + gy * gy);
            const float ax = std::fabs(gx), ay = std::fabs(gy);
            uint8_t d;
            if (ay <= 0.41421356f * ax) d = 0;            // < 22.5 deg
            else if (ay >= 2.41421356f * ax) d = 2;       // > 67.5 deg
            else d = (gx * gy > 0.0f) ? 1 : 3;
            dir[x] = d;
        }
    });

    // 4. non-maximum suppression + double threshold (e: direction -> class).
    //    Each pixel reads only its own direction and neighbour magnitudes,
    //    so updating e in place is race-free.
    const float lo = p.low_thresh, hi = p.high_thresh;
    for_each_row(ex, h, [&](int y) {
        const float *m0 = y > 0 ? b + static_cast<size_t>(y - 1) * w : nullptr;
        const float *m1 = b + static_cast<size_t>(y) * w;
        const float *m2 = y < h - 1 ? b + static_cast<size_t>(y + 1) * w : nullptr;
        uint8_t *cls = e + static_cast<size_t>(y) * w;
        auto at = [&](const float *row, int x) -> float {
            return (row && x >= 0 && x < w) ? row[x] : 0.0f;
        };
        for (int x = 0; x < w; ++x) {
            const float m = m1[x];
            float n1, n2;
            switch (cls[x]) {
            case 0:  n1 = at(m1, x - 1); n2 = at(m1, x + 1); break;
            case 2:  n1 = at(m0, x);     n2 = at(m2, x);     break;
            case 1:  n1 = at(m0, x - 1); n2 = at(m2, x + 1); break;
            default: n1 = at(m0, x + 1); n2 = at(m2, x - 1); break;
            }
            uint8_t v = C_NONE;
            if (m > 0.0f && m > n1 && m >= n2) {
                if (m >= hi) v = C_STRONG;
                else if (m >= lo) v = C_WEAK;
            }
            cls[x] = v;
        }
    });

    // 5. hysteresis: weak pixels 8-connected to a strong pixel become edges.
    //    This is a graph traversal whose work depends on the image content; it
    //    is kept sequential and its time is reported as the serial fraction.
    const double ts = now_seconds();
    {
        std::vector<size_t> stack;
        stack.reserve(1024);
        for (size_t i = 0; i < n; ++i) {
            if (e[i] != C_STRONG) continue;
            e[i] = C_EDGE;
            stack.push_back(i);
            while (!stack.empty()) {
                const size_t q = stack.back();
                stack.pop_back();
                const int qy = static_cast<int>(q / w), qx = static_cast<int>(q % w);
                for (int dy = -1; dy <= 1; ++dy) {
                    const int yy = qy + dy;
                    if (yy < 0 || yy >= h) continue;
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int xx = qx + dx;
                        if (xx < 0 || xx >= w) continue;
                        const size_t j = static_cast<size_t>(yy) * w + xx;
                        if (e[j] == C_WEAK) { e[j] = C_EDGE; stack.push_back(j); }
                    }
                }
            }
            if (cancelled()) throw Cancelled{};
        }
    }
    serial_seconds += now_seconds() - ts;

    // 6. output (edges white, everything else black)
    for_each_row(ex, h, [&](int y) {
        const uint8_t *cls = e + static_cast<size_t>(y) * w;
        uint8_t *dst = out + static_cast<size_t>(y) * w * c;
        for (int x = 0; x < w; ++x) {
            const uint8_t v = cls[x] == C_EDGE ? 255 : 0;
            for (int ch = 0; ch < c; ++ch) dst[x * c + ch] = v;
        }
        copy_alpha(in + static_cast<size_t>(y) * w * c, dst, w, c);
    });
}

/* Number of row passes per algorithm (for progress reporting). */
int passes_for(int filter) {
    switch (filter) {
    case IP_FILTER_EDGE:  return 2;
    case IP_FILTER_CANNY: return 6;
    default:              return 1;
    }
}

bool buffers_overlap(const uint8_t *a, const uint8_t *b, size_t n) {
    return (a < b + n) && (b < a + n);
}

bool valid_image(const void *p, int w, int h, int c) {
    return p && w > 0 && h > 0 && w <= IP_MAX_DIM && h <= IP_MAX_DIM &&
           (c == 1 || c == 3 || c == 4);
}

bool valid_exec(int threads, int schedule, int chunk) {
    return threads >= 0 && threads <= IP_MAX_THREADS &&
           schedule >= IP_SCHED_STATIC && schedule <= IP_SCHED_GUIDED && chunk >= 0;
}

/* Small helper to run an analysis loop sequentially or with OpenMP. */
inline void set_threads_policy() {
#ifdef _OPENMP
    omp_set_dynamic(0);      // honour num_threads exactly
#endif
}

/* SplitMix64 - tiny, high quality PRNG used for per-row noise streams. */
inline uint64_t splitmix64(uint64_t &s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

} // namespace

/* ====================================================================== */
extern "C" {

void ip_default_params(ip_params *p) {
    if (!p) return;
    p->ksize = 7;
    p->sigma = 0.0f;
    p->median_size = 3;
    p->low_thresh = 40.0f;
    p->high_thresh = 100.0f;
    p->strength = 1.0f;
}

int ip_validate_params(int filter, const ip_params *p) {
    if (filter < 0 || filter >= IP_FILTER_COUNT || !p) return IP_ERR_ARGS;
    auto ksize_ok = [&] {
        return p->ksize >= IP_KSIZE_MIN && p->ksize <= IP_KSIZE_MAX && p->ksize % 2 == 1 &&
               std::isfinite(p->sigma) && p->sigma <= 100.0f;
    };
    switch (filter) {
    case IP_FILTER_GAUSS:
        return ksize_ok() ? IP_OK : IP_ERR_ARGS;
    case IP_FILTER_MEDIAN:
        return (p->median_size >= IP_MEDIAN_MIN && p->median_size <= IP_MEDIAN_MAX &&
                p->median_size % 2 == 1) ? IP_OK : IP_ERR_ARGS;
    case IP_FILTER_CANNY:
        if (!ksize_ok()) return IP_ERR_ARGS;
        if (!std::isfinite(p->low_thresh) || !std::isfinite(p->high_thresh)) return IP_ERR_ARGS;
        if (p->low_thresh < 0.0f || p->high_thresh > IP_CANNY_MAX || p->low_thresh > p->high_thresh)
            return IP_ERR_ARGS;
        return IP_OK;
    case IP_FILTER_EMBOSS:
        return (std::isfinite(p->strength) && p->strength >= IP_STRENGTH_MIN &&
                p->strength <= IP_STRENGTH_MAX) ? IP_OK : IP_ERR_ARGS;
    default:
        return IP_OK;
    }
}

int ip_run(const uint8_t *in, uint8_t *out, int width, int height, int channels,
           int filter, const ip_params *params, int threads, int schedule, int chunk,
           ip_result *result) {
    if (!valid_image(in, width, height, channels) || !out) return IP_ERR_ARGS;
    const size_t bytes = static_cast<size_t>(width) * height * channels;
    if (buffers_overlap(in, out, bytes)) return IP_ERR_ARGS;
    if (!valid_exec(threads, schedule, chunk)) return IP_ERR_ARGS;

    ip_params p;
    if (params) p = *params; else ip_default_params(&p);
    if (ip_validate_params(filter, &p) != IP_OK) return IP_ERR_ARGS;

    std::lock_guard<std::mutex> guard(g_ws.lock);
    if (threads > 0) set_threads_policy();
    Exec ex{threads, schedule, chunk, 0};
    g_done.v.store(0);
    g_total.v.store(static_cast<long long>(passes_for(filter)) * height);
    if (cancelled()) return IP_ERR_CANCELLED;

    double serial = 0.0, total = 0.0;
    try {
        const double t0 = now_seconds();
        switch (filter) {
        case IP_FILTER_EDGE:
            sobel(in, out, width, height, channels, ex);
            break;
        case IP_FILTER_GAUSS:
            convolve(in, out, width, height, channels,
                     gaussian_kernel_2d(p.ksize, p.sigma), p.ksize, 0.0f, ex);
            break;
        case IP_FILTER_SHARPEN: {
            static const std::vector<float> k = {0, -1, 0, -1, 5, -1, 0, -1, 0};
            convolve(in, out, width, height, channels, k, 3, 0.0f, ex);
            break;
        }
        case IP_FILTER_GRAYSCALE:
            grayscale(in, out, width, height, channels, ex);
            break;
        case IP_FILTER_NEGATIVE:
            negative(in, out, width, height, channels, ex);
            break;
        case IP_FILTER_MEDIAN:
            median(in, out, width, height, channels, p.median_size, ex);
            break;
        case IP_FILTER_CANNY:
            canny(in, out, width, height, channels, p, ex, serial);
            break;
        case IP_FILTER_EMBOSS: {
            const float s = p.strength;
            const std::vector<float> k = {-s, -s, 0, -s, 0, s, 0, s, s};
            convolve(in, out, width, height, channels, k, 3, 128.0f, ex);
            break;
        }
        default:
            return IP_ERR_ARGS;
        }
        total = now_seconds() - t0;
    } catch (const std::bad_alloc &) {
        return IP_ERR_MEMORY;
    } catch (const Cancelled &) {
        return IP_ERR_CANCELLED;
    } catch (...) {
        return IP_ERR_INTERNAL;
    }
    g_done.v.store(g_total.v.load());
    if (result) {
        result->total_seconds = total;
        result->serial_seconds = serial;
        result->parallel_regions = ex.regions;
    }
    return IP_OK;
}

double ip_apply_filter(const uint8_t *in, uint8_t *out, int width, int height,
                       int channels, int filter, int ksize, float sigma,
                       int threads, int schedule, int chunk) {
    ip_params p;
    ip_default_params(&p);
    p.ksize = ksize;
    p.sigma = sigma;
    if (filter != IP_FILTER_GAUSS && filter != IP_FILTER_CANNY) p.ksize = 7;  // ignored
    ip_result r{};
    const int rc = ip_run(in, out, width, height, channels, filter, &p, threads, schedule,
                          chunk, &r);
    return rc == IP_OK ? r.total_seconds : static_cast<double>(rc);
}

/* ---------------------------------------------------------------------- */
int ip_histogram(const uint8_t *img, int w, int h, int c, int threads, uint64_t *hist) {
    if (!valid_image(img, w, h, c) || !hist || threads < 0 || threads > IP_MAX_THREADS)
        return IP_ERR_ARGS;
    std::memset(hist, 0, sizeof(uint64_t) * 256 * c);
    const size_t stride = static_cast<size_t>(w) * c;
#ifdef _OPENMP
    if (threads > 0) {
        set_threads_policy();
        #pragma omp parallel num_threads(threads)
        {
            // Private histogram per thread: no atomics, no false sharing.
            uint64_t local[4 * 256] = {};
            #pragma omp for schedule(static)
            for (int y = 0; y < h; ++y) {
                const uint8_t *row = img + static_cast<size_t>(y) * stride;
                for (int x = 0; x < w; ++x)
                    for (int ch = 0; ch < c; ++ch) local[ch * 256 + row[x * c + ch]]++;
            }
            #pragma omp critical(ip_hist_merge)
            for (int i = 0; i < 256 * c; ++i) hist[i] += local[i];
        }
        return IP_OK;
    }
#endif
    for (int y = 0; y < h; ++y) {
        const uint8_t *row = img + static_cast<size_t>(y) * stride;
        for (int x = 0; x < w; ++x)
            for (int ch = 0; ch < c; ++ch) hist[ch * 256 + row[x * c + ch]]++;
    }
    return IP_OK;
}

int ip_compare(const uint8_t *a, const uint8_t *b, int w, int h, int c, int threads,
               uint64_t *sse, int *max_diff, uint64_t *changed, uint8_t *diff_map) {
    if (!valid_image(a, w, h, c) || !b || !sse || !max_diff || !changed ||
        threads < 0 || threads > IP_MAX_THREADS)
        return IP_ERR_ARGS;
    const size_t stride = static_cast<size_t>(w) * c;
    uint64_t g_sse[4] = {0, 0, 0, 0};
    uint64_t g_changed = 0;
    int g_max = 0;

    auto row_work = [&](int y, uint64_t *l_sse, uint64_t &l_changed, int &l_max) {
        const uint8_t *ra = a + static_cast<size_t>(y) * stride;
        const uint8_t *rb = b + static_cast<size_t>(y) * stride;
        uint8_t *dm = diff_map ? diff_map + static_cast<size_t>(y) * w : nullptr;
        for (int x = 0; x < w; ++x) {
            int pmax = 0;
            for (int ch = 0; ch < c; ++ch) {
                const int d = static_cast<int>(ra[x * c + ch]) - rb[x * c + ch];
                l_sse[ch] += static_cast<uint64_t>(d * d);
                const int ad = d < 0 ? -d : d;
                if (ad > pmax) pmax = ad;
            }
            if (pmax) ++l_changed;
            if (pmax > l_max) l_max = pmax;
            if (dm) dm[x] = static_cast<uint8_t>(pmax);
        }
    };

#ifdef _OPENMP
    if (threads > 0) {
        set_threads_policy();
        #pragma omp parallel num_threads(threads)
        {
            uint64_t l_sse[4] = {0, 0, 0, 0};
            uint64_t l_changed = 0;
            int l_max = 0;
            #pragma omp for schedule(static)
            for (int y = 0; y < h; ++y) row_work(y, l_sse, l_changed, l_max);
            #pragma omp critical(ip_cmp_merge)
            {
                for (int ch = 0; ch < 4; ++ch) g_sse[ch] += l_sse[ch];
                g_changed += l_changed;
                if (l_max > g_max) g_max = l_max;
            }
        }
    } else
#endif
    {
        for (int y = 0; y < h; ++y) row_work(y, g_sse, g_changed, g_max);
    }
    for (int ch = 0; ch < c; ++ch) sse[ch] = g_sse[ch];
    *max_diff = g_max;
    *changed = g_changed;
    return IP_OK;
}

int ip_add_salt_pepper(const uint8_t *in, uint8_t *out, int w, int h, int c,
                       float amount, uint32_t seed, int threads) {
    if (!valid_image(in, w, h, c) || !out || !std::isfinite(amount) || amount < 0.0f ||
        amount > 1.0f || threads < 0 || threads > IP_MAX_THREADS)
        return IP_ERR_ARGS;
    const size_t stride = static_cast<size_t>(w) * c;
    if (buffers_overlap(in, out, stride * h)) return IP_ERR_ARGS;
    const int color = c == 4 ? 3 : c;
    const double amt = amount;

    auto row_work = [&](int y) {
        // Each row has its own random stream -> identical for any thread count.
        uint64_t s = (static_cast<uint64_t>(seed) << 32) ^ (static_cast<uint64_t>(y) * 0xD1B54A32D192ED03ull);
        const uint8_t *src = in + static_cast<size_t>(y) * stride;
        uint8_t *dst = out + static_cast<size_t>(y) * stride;
        std::memcpy(dst, src, stride);
        for (int x = 0; x < w; ++x) {
            const uint64_t r = splitmix64(s);
            const double u = static_cast<double>(r >> 11) * (1.0 / 9007199254740992.0);
            if (u < amt) {
                const uint8_t v = (r & 1) ? 255 : 0;
                for (int ch = 0; ch < color; ++ch) dst[x * c + ch] = v;
            }
        }
    };
#ifdef _OPENMP
    if (threads > 0) {
        set_threads_policy();
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (int y = 0; y < h; ++y) row_work(y);
        return IP_OK;
    }
#endif
    for (int y = 0; y < h; ++y) row_work(y);
    return IP_OK;
}

/* ---------------------------------------------------------------------- */
void ip_release_workspace(void) {
    std::lock_guard<std::mutex> guard(g_ws.lock);
    g_ws.release();
}

void ip_request_cancel(void) { g_cancel.v.store(1); }
void ip_clear_cancel(void) { g_cancel.v.store(0); }

double ip_progress(void) {
    const long long total = g_total.v.load(std::memory_order_relaxed);
    if (total <= 0) return 0.0;
    const double f = static_cast<double>(g_done.v.load(std::memory_order_relaxed)) / total;
    return f > 1.0 ? 1.0 : f;
}

int ip_max_threads(void) {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

int ip_num_procs(void) {
#ifdef _OPENMP
    return omp_get_num_procs();
#else
    return 1;
#endif
}

int ip_has_openmp(void) {
#ifdef _OPENMP
    return 1;
#else
    return 0;
#endif
}

int ip_openmp_version(void) {
#ifdef _OPENMP
    return _OPENMP;
#else
    return 0;
#endif
}

int ip_filter_count(void) { return IP_FILTER_COUNT; }

const char *ip_filter_name(int filter) {
    static const char *names[IP_FILTER_COUNT] = {
        "Sobel Edge Detection", "Gaussian Blur", "Sharpening", "Grayscale",
        "Negative", "Median Filter", "Canny Edge Detection", "Emboss"};
    return (filter >= 0 && filter < IP_FILTER_COUNT) ? names[filter] : "Unknown";
}

const char *ip_error_string(int code) {
    switch (code) {
    case IP_OK:            return "OK";
    case IP_ERR_ARGS:      return "Invalid argument or parameter";
    case IP_ERR_MEMORY:    return "Out of memory";
    case IP_ERR_CANCELLED: return "Cancelled";
    case IP_ERR_INTERNAL:  return "Internal engine error";
    default:               return "Unknown error";
    }
}

const char *ip_version(void) {
#ifdef _OPENMP
    return "imgproc 2.0 (OpenMP enabled)";
#else
    return "imgproc 2.0 (WARNING: compiled without OpenMP)";
#endif
}

const char *ip_compiler(void) {
#if defined(__clang__)
    return "Clang " __clang_version__;
#elif defined(__GNUC__)
    return "GCC " __VERSION__;
#elif defined(_MSC_VER)
    return "MSVC";
#else
    return "unknown compiler";
#endif
}

} // extern "C"
