#include "engine.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
namespace {
thread_local std::string last_error;
struct Engine {
    Geometry geo;
    int threads;
    void *device = nullptr;
    std::vector<Z> moments;
    ~Engine() {
#ifdef WITH_CUDA
        if (device)
            gpu_close(device);
#endif
    }
};
void evaluate_cpu(Engine &engine, const Model *models, int count, double *out) {
    const auto &g = engine.geo;
    const int gn = g.groups * g.nodes;
    auto &phi = engine.moments;
#pragma omp parallel for num_threads(engine.threads) schedule(static)
    for (int i = 0; i < count * gn; ++i) {
        int node = i % gn, group = node / g.nodes;
        phi[i] = controlled_moment(models[i / gn], g.u[node], g.time[group], g.exposure[group],
                                   g.control[node]);
    }
#pragma omp parallel for num_threads(engine.threads) schedule(static)
    for (int i = 0; i < count * g.quotes; ++i) {
        int q = i % g.quotes;
        const Z *v = phi.data() + (i / g.quotes) * gn + g.group[q] * g.nodes;
        const double *r = g.re + q * g.nodes, *s = g.im + q * g.nodes;
        double price_correction = 0;
#pragma omp simd reduction(+ : price_correction)
        for (int j = 0; j < g.nodes; ++j)
            price_correction += v[j].x * r[j] + v[j].y * s[j];
        out[i] = g.base[q] - price_correction;
    }
}
} // namespace
API const char *hr_error() { return last_error.c_str(); }
API int hr_devices(char *out, int n) {
#ifdef WITH_CUDA
    return gpu_count(out, n);
#else
    std::snprintf(out, n, "build CPU sans CUDA");
    return 0;
#endif
}
API void *hr_open(int gpu, int threads, int groups, int quotes, int nodes, int capacity,
                  const double *time, const double *exposure, const double *u,
                  const double *control, const double *re, const double *im, const double *base,
                  const int *group) {
    try {
        if (groups < 1 || quotes < 1 || nodes < 1 || capacity < 1 || threads < 1 ||
            1LL * groups * nodes * capacity > 2000000000LL || 1LL * quotes * nodes > 2000000000LL ||
            1LL * capacity * quotes > 2000000000LL)
            throw std::runtime_error("dimensions invalides");
        auto e = std::make_unique<Engine>();
        e->geo = {groups, quotes, nodes, capacity, time, exposure, u, control, re, im, base, group};
        e->threads = threads;
        if (gpu) {
#ifdef WITH_CUDA
            e->device = gpu_open(e->geo);
#else
            throw std::runtime_error("compiler avec HR_CUDA=ON pour utiliser le GPU");
#endif
        } else
            e->moments.resize(size_t(capacity) * groups * nodes);
        return e.release();
    } catch (const std::exception &x) {
        last_error = x.what();
        return nullptr;
    }
}
API int hr_eval(void *ctx, const Model *p, int count, double *out) {
    try {
        auto &e = *static_cast<Engine *>(ctx);
        if (count < 1 || count > e.geo.capacity)
            throw std::runtime_error("lot de taille invalide");
#ifdef WITH_CUDA
        if (e.device)
            gpu_eval(e.device, p, count, out);
        else
#endif
            evaluate_cpu(e, p, count, out);
        return 0;
    } catch (const std::exception &x) {
        last_error = x.what();
        return -1;
    }
}
API void hr_close(void *ctx) { delete static_cast<Engine *>(ctx); }
