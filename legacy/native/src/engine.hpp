#pragma once
#include "model.hpp"
#include <cstddef>
#include <vector>

struct Geometry {
    int groups, quotes, nodes, capacity;
    const double *time, *exposure, *u, *control, *re, *im, *base;
    const int *group;
};
#ifdef WITH_CUDA
void *gpu_open(const Geometry &g);
void gpu_eval(void *device, const Model *models, int count, double *out);
void gpu_close(void *device) noexcept;
int gpu_count(char *name, int length);
#endif
