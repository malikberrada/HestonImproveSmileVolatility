"""NumPy reference backend, with a bounded pool for batches of candidates."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np


def _affine(factor, z, source, time):
    v, theta, kappa, xi, rho = factor
    if v == 0.0 and theta == 0.0:
        return 0.0
    if xi == 0.0:
        integral = theta * time + (v - theta) * (-np.expm1(-kappa * time)) / kappa
        return integral * source
    xi2 = xi * xi
    b = kappa - rho * xi * z
    d = np.sqrt(b * b - (2 * xi2) * source)
    r = 2 * source / (b + d)
    h = -np.expm1(-d * time)
    w = (0.5 * xi2) * r / d * h
    # Keep precision for small |w| before dividing log(1 + w) by xi^2.
    logw = 0.5 * np.log1p(2 * w.real + w.real**2 + w.imag**2)
    logw = logw + 1j * np.arctan2(w.imag, 1 + w.real)
    B = (source / d) * h / (1 + w)
    A = kappa * theta * (r * time - (2 / xi2) * logw)
    return A + v * B


class CpuPanel:
    def __init__(self, geometry, threads):
        self.z = 0.5 + 1j * geometry.u
        self.source = 0.5 * self.z * (self.z - 1)
        self.time = geometry.time[:, None]
        self.event = geometry.exposure[:, None] * self.source
        self.control = geometry.control
        self.base = geometry.base
        self.weights = []
        for g in range(len(geometry.time)):
            rows = np.flatnonzero(geometry.group == g)
            self.weights.append((rows, geometry.re[rows], geometry.im[rows]))
        self.pool = ThreadPoolExecutor(max_workers=threads) if threads > 1 else None

    def _one(self, p):
        z, a = self.z, self.source
        fast = a
        if p[13] != 0.0:
            fast = a + p[13] * (z * (z - 1) / ((p[14] + 1) * (p[14] + z)))
        value = _affine(p[:5], z, a, self.time) + _affine(p[5:10], z, fast, self.time)
        if p[10] != 0.0:
            gz = p[12] + z
            modulus = np.exp(p[11] * np.log(np.hypot(gz.real, gz.imag)))
            phase = p[11] * np.arctan2(gz.imag, gz.real)
            power = modulus * (np.cos(phase) + 1j * np.sin(phase))
            value = value + (self.time * p[16]) * (power - p[17] - z * p[18])
        moment = np.exp(value + p[15] * self.event) - self.control
        prices = self.base.copy()
        for g, (rows, re, im) in enumerate(self.weights):
            phi = moment[g]
            prices[rows] -= re @ np.ascontiguousarray(phi.real) + im @ np.ascontiguousarray(phi.imag)
        return prices

    def evaluate(self, params, out):
        if self.pool is not None and len(params) > 1:
            results = self.pool.map(self._one, params)
        else:
            results = map(self._one, params)
        for i, result in enumerate(results):
            out[i] = result

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()
