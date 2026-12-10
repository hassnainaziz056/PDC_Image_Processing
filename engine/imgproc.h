/*
 * imgproc.h - Parallel image processing engine (C/C++ + OpenMP)
 *
 * PDC Project: Parallel Image Processing and Convolution Filtering Using OpenMP
 * Group: Hasnain Aziz (23K-0905), Kabir Raj (23K-0702), Sabihuddin (23K-0872)
 *
 * The engine works on raw interleaved 8-bit images (gray = 1 channel,
 * RGB = 3 channels, RGBA = 4 channels; alpha is always passed through).
 * The same per-row code is used for the sequential baseline and the OpenMP
 * version, so the outputs are bit-for-bit identical and only the work
 * distribution differs.
 *
 * Concurrency note: progress and cancellation are process-global, so the
 * engine is meant to run one processing job at a time (which is how the GUI
 * and the CLI benchmark use it). The OpenMP parallelism happens *inside* a job.
 */
#ifndef IMGPROC_H
#define IMGPROC_H

#include <stdint.h>

#ifdef _WIN32
#define IP_API __declspec(dllexport)
#else
#define IP_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Algorithms ------------------------------------------------------- */
enum {
    IP_FILTER_EDGE      = 0, /* Sobel edge detection (on grayscale)          */
    IP_FILTER_GAUSS     = 1, /* Gaussian blur, full 2-D k x k kernel         */
    IP_FILTER_SHARPEN   = 2, /* 3x3 sharpening kernel                        */
    IP_FILTER_GRAYSCALE = 3, /* ITU-R BT.601 luma, replicated to channels    */
    IP_FILTER_NEGATIVE  = 4, /* 255 - value                                  */
    IP_FILTER_MEDIAN    = 5, /* k x k median (salt-and-pepper removal)       */
    IP_FILTER_CANNY     = 6, /* full Canny pipeline                          */
    IP_FILTER_EMBOSS    = 7, /* 3x3 emboss kernel + 128 bias                 */
    IP_FILTER_COUNT     = 8
};

/* ---- OpenMP loop schedules -------------------------------------------- */
enum {
    IP_SCHED_STATIC  = 0,
    IP_SCHED_DYNAMIC = 1,
    IP_SCHED_GUIDED  = 2
};

/* ---- Status codes ----------------------------------------------------- */
#define IP_OK             0
#define IP_ERR_ARGS      -1   /* invalid argument / parameter             */
#define IP_ERR_MEMORY    -2   /* allocation failed                        */
#define IP_ERR_CANCELLED -3   /* ip_request_cancel() was called           */
#define IP_ERR_INTERNAL  -4   /* unexpected internal error                */

/* ---- Parameter limits (also enforced by ip_validate_params) ----------- */
#define IP_KSIZE_MIN        3
#define IP_KSIZE_MAX       31
#define IP_MEDIAN_MIN       3
#define IP_MEDIAN_MAX      15
#define IP_CANNY_MAX     2000.0f
#define IP_STRENGTH_MIN     0.1f
#define IP_STRENGTH_MAX    10.0f
#define IP_MAX_THREADS   1024
#define IP_MAX_DIM      65536

/* Algorithm parameters. Fields not used by an algorithm are ignored. */
typedef struct ip_params {
    int   ksize;        /* Gaussian / Canny smoothing kernel (odd, 3..31)   */
    float sigma;        /* Gaussian sigma, <= 0 means auto (= ksize / 6)    */
    int   median_size;  /* median window (odd, 3..15)                       */
    float low_thresh;   /* Canny low threshold  (gradient magnitude units)  */
    float high_thresh;  /* Canny high threshold (gradient magnitude units)  */
    float strength;     /* emboss strength (0.1..10, 1 = standard)          */
} ip_params;

/* Extra measurements returned by ip_run (optional). */
typedef struct ip_result {
    double total_seconds;    /* wall-clock time of the whole call            */
    double serial_seconds;   /* time in inherently sequential sections       */
    int    parallel_regions; /* number of parallel row loops executed        */
} ip_result;

/* Fill *p with the default parameters. */
IP_API void ip_default_params(ip_params *p);

/* Validate parameters for a filter. Returns IP_OK or IP_ERR_ARGS. */
IP_API int ip_validate_params(int filter, const ip_params *p);

/*
 * Run an algorithm.
 *   in, out   : buffers of size width*height*channels (must not overlap)
 *   channels  : 1, 3 or 4
 *   params    : may be NULL (defaults are used)
 *   threads   : 0  -> pure sequential baseline (no OpenMP region at all)
 *               >0 -> OpenMP parallel with exactly this many threads
 *   schedule  : IP_SCHED_*  (only used when threads > 0)
 *   chunk     : schedule chunk size in rows (0 = OpenMP default)
 *   result    : optional, receives timing details
 * Returns IP_OK or a negative status code.
 */
IP_API int ip_run(const uint8_t *in, uint8_t *out,
                  int width, int height, int channels,
                  int filter, const ip_params *params,
                  int threads, int schedule, int chunk,
                  ip_result *result);

/*
 * Legacy API (kept for compatibility with version 1.x).
 * Returns the processing time in seconds, or a negative status code.
 */
IP_API double ip_apply_filter(const uint8_t *in, uint8_t *out,
                              int width, int height, int channels,
                              int filter, int ksize, float sigma,
                              int threads, int schedule, int chunk);

/* ---- Analysis helpers (also parallel) --------------------------------- */

/* Per-channel 256-bin histogram. hist must hold channels*256 values. */
IP_API int ip_histogram(const uint8_t *img, int width, int height, int channels,
                        int threads, uint64_t *hist);

/*
 * Compare two images of identical shape.
 *   sse        : channels values, sum of squared differences per channel
 *   max_diff   : largest absolute difference over all samples
 *   changed    : number of pixels where any channel differs
 *   diff_map   : optional width*height buffer, max |a-b| over channels
 * Integer accumulation makes the result exact and thread-count independent.
 */
IP_API int ip_compare(const uint8_t *a, const uint8_t *b,
                      int width, int height, int channels, int threads,
                      uint64_t *sse, int *max_diff, uint64_t *changed,
                      uint8_t *diff_map);

/*
 * Salt-and-pepper noise (for denoising experiments). amount in [0, 1] is the
 * fraction of pixels replaced by black or white. Deterministic for a given
 * seed regardless of thread count (per-row random streams).
 */
IP_API int ip_add_salt_pepper(const uint8_t *in, uint8_t *out,
                              int width, int height, int channels,
                              float amount, uint32_t seed, int threads);

/* ---- Job control ------------------------------------------------------ */
IP_API void   ip_request_cancel(void);  /* ask the running job to stop       */
IP_API void   ip_clear_cancel(void);    /* re-arm before starting a new job  */
IP_API double ip_progress(void);        /* 0..1 progress of the current job  */
IP_API void   ip_release_workspace(void); /* free cached scratch memory      */

/* ---- Information ------------------------------------------------------ */
IP_API int         ip_max_threads(void);   /* OpenMP default thread count   */
IP_API int         ip_num_procs(void);     /* logical processors (OpenMP)   */
IP_API int         ip_has_openmp(void);    /* 1 if compiled with OpenMP     */
IP_API int         ip_openmp_version(void);/* _OPENMP date, e.g. 201511     */
IP_API int         ip_filter_count(void);
IP_API const char *ip_filter_name(int filter);
IP_API const char *ip_error_string(int code);
IP_API const char *ip_version(void);
IP_API const char *ip_compiler(void);

#ifdef __cplusplus
}
#endif

#endif /* IMGPROC_H */
