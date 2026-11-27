#include "engine.hpp"
#include <cstdio>
#include <cuda_runtime.h>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
void check(cudaError_t status, const char *operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + " : " + cudaGetErrorString(status));
}
template <class T> struct Buffer {
    T *p = nullptr;
    ~Buffer() {
        if (p)
            cudaFree(p);
    }
    void allocate(size_t n, const T *source = nullptr) {
        check(cudaMalloc(reinterpret_cast<void **>(&p), sizeof(T) * n), "cudaMalloc");
        if (source)
            check(cudaMemcpy(p, source, sizeof(T) * n, cudaMemcpyHostToDevice), "upload geometry");
    }
};
struct Device {
    Geometry g{};
    Buffer<double> time, exposure, u, control, re, im, base, out;
    Buffer<int> group;
    Buffer<Model> model;
    Buffer<Z> moments;
};
__global__ void transform(Geometry g, const Model *models, int count, Z *moments) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int gn = g.groups * g.nodes;
    if (i >= count * gn)
        return;
    int j = i % gn, group = j / g.nodes;
    moments[i] =
        controlled_moment(models[i / gn], g.u[j], g.time[group], g.exposure[group], g.control[j]);
}
__global__ void integrate(Geometry g, const Z *moments, double *out) {
    const int q = blockIdx.x % g.quotes, candidate = blockIdx.x / g.quotes;
    const Z *v = moments + (candidate * g.groups + g.group[q]) * g.nodes;
    const double *r = g.re + q * g.nodes, *s = g.im + q * g.nodes;
    double price_correction = 0;
    for (int j = threadIdx.x; j < g.nodes; j += blockDim.x)
        price_correction += r[j] * v[j].x + s[j] * v[j].y;
    for (int d = 16; d > 0; d /= 2)
        price_correction += __shfl_down_sync(0xffffffffu, price_correction, d);
    __shared__ double warps[4]; // block size is 128
    if ((threadIdx.x & 31) == 0)
        warps[threadIdx.x / 32] = price_correction;
    __syncthreads();
    if (threadIdx.x < 32) {
        double sum = threadIdx.x < 4 ? warps[threadIdx.x] : 0.0;
        for (int d = 16; d > 0; d /= 2)
            sum += __shfl_down_sync(0xffffffffu, sum, d);
        if (threadIdx.x == 0)
            out[blockIdx.x] = g.base[q] - sum;
    }
}
} // namespace
int gpu_count(char *name, int length) {
    int n = 0;
    auto status = cudaGetDeviceCount(&n);
    if (status != cudaSuccess || n == 0) {
        std::snprintf(name, length, "%s",
                      status == cudaSuccess ? "aucun GPU CUDA" : cudaGetErrorString(status));
        return 0;
    }
    int id = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&id) != cudaSuccess || cudaGetDeviceProperties(&prop, id) != cudaSuccess) {
        std::snprintf(name, length, "lecture des propriétés CUDA impossible");
        return 0;
    }
    std::snprintf(name, length, "%s (sm_%d%d)", prop.name, prop.major, prop.minor);
    return n;
}
void *gpu_open(const Geometry &h) {
    auto d = std::make_unique<Device>();
    size_t gn = size_t(h.groups) * h.nodes, qn = size_t(h.quotes) * h.nodes;
    d->time.allocate(h.groups, h.time);
    d->exposure.allocate(h.groups, h.exposure);
    d->u.allocate(gn, h.u);
    d->control.allocate(gn, h.control);
    d->re.allocate(qn, h.re);
    d->im.allocate(qn, h.im);
    d->base.allocate(h.quotes, h.base);
    d->group.allocate(h.quotes, h.group);
    d->model.allocate(h.capacity);
    d->moments.allocate(h.capacity * gn);
    d->out.allocate(size_t(h.capacity) * h.quotes);
    d->g = {h.groups, h.quotes,     h.nodes, h.capacity, d->time.p, d->exposure.p,
            d->u.p,   d->control.p, d->re.p, d->im.p,    d->base.p, d->group.p};
    return d.release();
}
void gpu_eval(void *ctx, const Model *models, int count, double *out) {
    auto &d = *static_cast<Device *>(ctx);
    check(cudaMemcpy(d.model.p, models, count * sizeof(Model), cudaMemcpyHostToDevice),
          "upload candidates");
    int n = count * d.g.groups * d.g.nodes;
    transform<<<(n + 127) / 128, 128>>>(d.g, d.model.p, count, d.moments.p);
    check(cudaGetLastError(), "transform kernel");
    integrate<<<count * d.g.quotes, 128>>>(d.g, d.moments.p, d.out.p);
    check(cudaGetLastError(), "integrate kernel");
    check(cudaMemcpy(out, d.out.p, size_t(count) * d.g.quotes * sizeof(double),
                     cudaMemcpyDeviceToHost),
          "download prices");
}
void gpu_close(void *ctx) noexcept { delete static_cast<Device *>(ctx); }
