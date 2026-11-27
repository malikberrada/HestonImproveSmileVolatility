// Original FP64 model from src/model.hpp. NVRTC provides device math builtins.
#define FN __device__ inline
struct Z {
    double x, y;
    FN Z(double real = 0.0, double imag = 0.0) : x(real), y(imag) {}
};
FN Z operator+(Z a, Z b) { return {a.x + b.x, a.y + b.y}; }
FN Z operator-(Z a, Z b) { return {a.x - b.x, a.y - b.y}; }
FN Z operator*(Z a, Z b) { return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x}; }
FN Z operator/(Z a, Z b) {
    double den = b.x * b.x + b.y * b.y;
    return {(a.x * b.x + a.y * b.y) / den, (a.y * b.x - a.x * b.y) / den};
}
FN Z zexp(Z a) {
    double e = exp(a.x);
    return {e * cos(a.y), e * sin(a.y)};
}
FN Z zsqrt(Z a) {
    if (a.x == 0.0 && a.y == 0.0)
        return {};
    double h = sqrt(0.5 * (hypot(a.x, a.y) + fabs(a.x)));
    return a.x >= 0 ? Z(h, a.y / (2 * h)) : Z(fabs(a.y) / (2 * h), copysign(h, a.y));
}
FN Z zlog1p(Z a) { return {0.5 * log1p(2 * a.x + a.x * a.x + a.y * a.y), atan2(a.y, 1 + a.x)}; }
FN Z one_minus_exp_neg(Z a) {
    double s = sin(0.5 * a.y), e = exp(-a.x);
    return {-expm1(-a.x) + 2 * e * s * s, e * sin(a.y)};
}
struct Factor {
    double v, theta, kappa, xi, rho;
};
struct Model {
    Factor slow, fast;
    double c, y, g, ell, eta, event_var;
    // Compute once per candidate on the host.
    double c_gamma, g_power, power_difference;
};
static_assert(sizeof(Model) == 19 * sizeof(double), "Model ABI");

FN Z affine(Factor f, Z z, Z source, double time) {
    if (f.v == 0.0 && f.theta == 0.0)
        return {};
    if (f.xi == 0.0) {
        double integral = f.theta * time + (f.v - f.theta) * (-expm1(-f.kappa * time)) / f.kappa;
        return integral * source;
    }
    double xi2 = f.xi * f.xi;
    Z b = f.kappa - (f.rho * f.xi) * z;
    Z d = zsqrt(b * b - (2 * xi2) * source);
    Z r = (2.0 * source) / (b + d);
    Z h = one_minus_exp_neg(d * time);
    Z m = (0.5 * xi2) * r / d;
    Z w = m * h;
    Z B = (source / d) * h / (1.0 + w);
    Z A = (f.kappa * f.theta) * (r * time - (2.0 / xi2) * zlog1p(w));
    return A + f.v * B;
}
FN Z log_moment(const Model &p, Z z, double time, double exposure) {
    Z a = 0.5 * z * (z - 1.0);
    Z fast_source = a;
    if (p.ell != 0.0) {
        // Compensated negative exponential log-jump, with conditional rate ell*V_fast.
        fast_source = a + p.ell * (z * (z - 1.0) / ((p.eta + 1.0) * (p.eta + z)));
    }
    Z value = affine(p.slow, z, a, time) + affine(p.fast, z, fast_source, time);
    if (p.c != 0.0) {
        Z gz = p.g + z;
        double modulus = exp(p.y * log(hypot(gz.x, gz.y)));
        double phase = p.y * atan2(gz.y, gz.x);
        Z power(modulus * cos(phase), modulus * sin(phase));
        value = value + (time * p.c_gamma) * (power - p.g_power - z * p.power_difference);
    }
    return value + (p.event_var * exposure) * a;
}
FN Z controlled_moment(const Model &p, double u, double t, double event, double control) {
    return zexp(log_moment(p, Z(0.5, u), t, event)) - control;
}

extern "C" __global__ void transform(const Model *models, const double *time,
                                     const double *exposure, const double *u,
                                     const double *control, int groups, int nodes,
                                     int count, Z *moments) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int gn = groups * nodes;
    if (i >= count * gn)
        return;
    int node = i % gn, group = node / nodes;
    moments[i] = controlled_moment(models[i / gn], u[node], time[group],
                                   exposure[group], control[node]);
}

// One 128-thread block per (candidate, contract), as in src/engine.cu.
extern "C" __global__ void integrate(const Z *moments, const double *re,
                                     const double *im, const double *base,
                                     const int *group, int groups, int nodes,
                                     int quotes, double *out) {
    int q = blockIdx.x % quotes, candidate = blockIdx.x / quotes;
    const Z *v = moments + (candidate * groups + group[q]) * nodes;
    const double *r = re + q * nodes, *s = im + q * nodes;
    double price_correction = 0;
    for (int j = threadIdx.x; j < nodes; j += blockDim.x)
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
            out[blockIdx.x] = base[q] - sum;
    }
}
