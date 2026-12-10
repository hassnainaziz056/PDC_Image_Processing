/*
 * bench.cpp - Command-line performance benchmark (no GUI needed).
 *
 * For each image size and algorithm it
 *   1. measures the pure sequential baseline (threads = 0, no OpenMP),
 *   2. measures every OpenMP thread count x schedule x chunk combination,
 *   3. checks that each parallel output is identical to the sequential one,
 * and prints / saves min, mean, median, max and standard deviation of the
 * repetitions together with speedup and efficiency (based on the median).
 *
 * Every configuration gets untimed warm-up runs first (page faults, caches,
 * OpenMP thread-pool start-up). Note that "threads=1" is a one-thread OpenMP
 * run, which is NOT the same as the sequential baseline ("seq").
 *
 * Example:
 *   build/bench --sizes 2000,4000 --threads 1,2,4,8,12 --reps 5 --csv results/bench.csv
 */
#include "imgproc.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

std::vector<int> parse_list(const char *s) {
    std::vector<int> v;
    std::string cur;
    for (const char *p = s;; ++p) {
        if (*p == ',' || *p == '\0') {
            if (!cur.empty()) v.push_back(std::atoi(cur.c_str()));
            cur.clear();
            if (*p == '\0') break;
        } else if (*p != ' ') {
            cur += *p;
        }
    }
    return v;
}

void make_image(std::vector<uint8_t> &img, int n) {
    img.resize(static_cast<size_t>(n) * n * 3);
    unsigned seed = 12345;
    for (int y = 0; y < n; ++y)
        for (int x = 0; x < n; ++x) {
            seed = seed * 1103515245u + 12345u;
            const int noise = (seed >> 16) % 32;
            const bool check = ((x / 64) + (y / 64)) % 2;
            uint8_t *p = &img[(static_cast<size_t>(y) * n + x) * 3];
            p[0] = static_cast<uint8_t>((x * 255 / n + noise) % 256);
            p[1] = static_cast<uint8_t>((y * 255 / n + noise) % 256);
            p[2] = static_cast<uint8_t>(check ? 200 : 40);
        }
}

struct Stats {
    double min = 0, mean = 0, median = 0, max = 0, stdev = 0;
};

Stats stats_of(std::vector<double> v) {
    Stats s;
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    s.min = v.front();
    s.max = v.back();
    s.median = n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    double sum = 0;
    for (double t : v) sum += t;
    s.mean = sum / n;
    double ss = 0;
    for (double t : v) ss += (t - s.mean) * (t - s.mean);
    s.stdev = n > 1 ? std::sqrt(ss / (n - 1)) : 0.0;   // sample standard deviation
    return s;
}

struct Config {
    int warmup = 1;
    int reps = 5;
    ip_params params;
};

Stats measure(const Config &cfg, const std::vector<uint8_t> &in, std::vector<uint8_t> &out,
              int n, int filter, int threads, int sched, int chunk) {
    ip_result r{};
    for (int i = 0; i < cfg.warmup; ++i) {
        const int rc = ip_run(in.data(), out.data(), n, n, 3, filter, &cfg.params, threads,
                              sched, chunk, &r);
        if (rc != IP_OK) {
            std::fprintf(stderr, "engine error: %s\n", ip_error_string(rc));
            std::exit(1);
        }
    }
    std::vector<double> times;
    for (int i = 0; i < cfg.reps; ++i) {
        const int rc = ip_run(in.data(), out.data(), n, n, 3, filter, &cfg.params, threads,
                              sched, chunk, &r);
        if (rc != IP_OK) {
            std::fprintf(stderr, "engine error: %s\n", ip_error_string(rc));
            std::exit(1);
        }
        times.push_back(r.total_seconds);
    }
    return stats_of(times);
}

const char *sched_name(int s) {
    return s == IP_SCHED_DYNAMIC ? "dynamic" : (s == IP_SCHED_GUIDED ? "guided" : "static");
}

void usage(const char *prog) {
    std::printf(
        "Usage: %s [options]\n"
        "  --sizes 1000,2000      square image sizes (N x N, RGB)\n"
        "  --threads 1,2,4,8      OpenMP thread counts\n"
        "  --filters 0,1,2        algorithm ids (see below), default 0,1,2\n"
        "  --schedules 0,1,2      0=static 1=dynamic 2=guided (default 0)\n"
        "  --chunks 0,16          chunk sizes in rows, 0 = OpenMP default (default 0)\n"
        "  --reps 5               timed repetitions per configuration\n"
        "  --warmup 1             untimed warm-up runs per configuration\n"
        "  --ksize 7              Gaussian / Canny kernel size\n"
        "  --median 3             median window size\n"
        "  --csv out.csv          write the results as CSV\n"
        "Algorithms:\n", prog);
    for (int i = 0; i < ip_filter_count(); ++i) std::printf("  %d = %s\n", i, ip_filter_name(i));
}

} // namespace

int main(int argc, char **argv) {
    std::vector<int> sizes = {1000, 2000, 4000};
    std::vector<int> threads = {1, 2, 4, 8, 16};
    std::vector<int> filters = {IP_FILTER_EDGE, IP_FILTER_GAUSS, IP_FILTER_SHARPEN};
    std::vector<int> schedules = {IP_SCHED_STATIC};
    std::vector<int> chunks = {0};
    Config cfg;
    ip_default_params(&cfg.params);
    const char *csv = nullptr;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const bool has = i + 1 < argc;
        if (a == "--sizes" && has) sizes = parse_list(argv[++i]);
        else if (a == "--threads" && has) threads = parse_list(argv[++i]);
        else if (a == "--filters" && has) filters = parse_list(argv[++i]);
        else if ((a == "--schedules" || a == "--schedule") && has) schedules = parse_list(argv[++i]);
        else if (a == "--chunks" && has) chunks = parse_list(argv[++i]);
        else if (a == "--reps" && has) cfg.reps = std::atoi(argv[++i]);
        else if (a == "--warmup" && has) cfg.warmup = std::atoi(argv[++i]);
        else if (a == "--ksize" && has) cfg.params.ksize = std::atoi(argv[++i]);
        else if (a == "--median" && has) cfg.params.median_size = std::atoi(argv[++i]);
        else if (a == "--csv" && has) csv = argv[++i];
        else { usage(argv[0]); return a == "--help" || a == "-h" ? 0 : 1; }
    }
    if (cfg.reps < 1) cfg.reps = 1;
    if (cfg.warmup < 0) cfg.warmup = 0;
    for (int f : filters)
        if (ip_validate_params(f, &cfg.params) != IP_OK) {
            std::fprintf(stderr, "Invalid parameters for algorithm %d (%s)\n", f, ip_filter_name(f));
            return 1;
        }

    std::printf("%s | %s | logical processors: %d | OpenMP max threads: %d\n",
                ip_version(), ip_compiler(), ip_num_procs(), ip_max_threads());
    std::printf("warm-up runs: %d | timed repetitions: %d | speedup/efficiency use the median\n\n",
                cfg.warmup, cfg.reps);
    std::printf("%-6s %-22s %-7s %-8s %5s %9s %9s %9s %9s %8s %8s %7s %5s\n", "Size", "Algorithm",
                "Threads", "Schedule", "Chunk", "Min(s)", "Median(s)", "Mean(s)", "Max(s)",
                "Std(ms)", "Speedup", "Eff", "Match");

    FILE *f = csv ? std::fopen(csv, "w") : nullptr;
    if (csv && !f) { std::fprintf(stderr, "cannot open %s\n", csv); return 1; }
    if (f)
        std::fprintf(f, "size,algorithm,mode,threads,schedule,chunk,reps,min_s,mean_s,median_s,"
                        "max_s,std_s,speedup,efficiency,match\n");

    std::vector<uint8_t> img, seq_out, par_out;
    for (int n : sizes) {
        if (n <= 0 || n > IP_MAX_DIM) continue;
        make_image(img, n);
        seq_out.assign(img.size(), 0);
        par_out.assign(img.size(), 0);
        for (int flt : filters) {
            if (flt < 0 || flt >= ip_filter_count()) continue;
            const char *name = ip_filter_name(flt);
            const Stats s = measure(cfg, img, seq_out, n, flt, 0, 0, 0);
            std::printf("%-6d %-22s %-7s %-8s %5s %9.4f %9.4f %9.4f %9.4f %8.2f %8.2f %7s %5s\n",
                        n, name, "seq", "-", "-", s.min, s.median, s.mean, s.max, s.stdev * 1e3,
                        1.0, "-", "-");
            if (f)
                std::fprintf(f, "%d,%s,sequential,0,,,%d,%.6f,%.6f,%.6f,%.6f,%.6f,1.0,,\n", n, name,
                             cfg.reps, s.min, s.mean, s.median, s.max, s.stdev);
            for (int sc : schedules)
                for (int ch : chunks)
                    for (int t : threads) {
                        if (t <= 0 || sc < 0 || sc > 2 || ch < 0) continue;
                        const Stats p = measure(cfg, img, par_out, n, flt, t, sc, ch);
                        const bool match =
                            std::memcmp(seq_out.data(), par_out.data(), img.size()) == 0;
                        const double sp = s.median / p.median, eff = sp / t;
                        std::printf("%-6d %-22s %-7d %-8s %5d %9.4f %9.4f %9.4f %9.4f %8.2f %8.2f "
                                    "%6.1f%% %5s\n",
                                    n, name, t, sched_name(sc), ch, p.min, p.median, p.mean, p.max,
                                    p.stdev * 1e3, sp, eff * 100, match ? "yes" : "NO");
                        if (f)
                            std::fprintf(f, "%d,%s,parallel,%d,%s,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,"
                                            "%.4f,%.4f,%d\n",
                                         n, name, t, sched_name(sc), ch, cfg.reps, p.min, p.mean,
                                         p.median, p.max, p.stdev, sp, eff, match ? 1 : 0);
                    }
            std::printf("\n");
        }
    }
    if (f) { std::fclose(f); std::printf("Saved %s\n", csv); }
    return 0;
}
