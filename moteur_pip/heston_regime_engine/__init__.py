"""Price European options under Heston-regime dynamics using double-precision Fourier inversion."""

import math
from threading import Lock

import numpy as np
from scipy.special import gamma, ndtr, roots_legendre

from .cpu import CpuPanel


class Engine:
    """Load the requested pricing backend. A CUDA engine also supports CPU comparisons."""

    def __init__(self, backend="cpu", arch=None):
        self.gpu = None
        if backend == "cuda":
            from .gpu import CudaEngine
            self.gpu = CudaEngine(arch)
        elif backend != "cpu":
            raise ValueError(f"backend inconnu : {backend}")

    def devices(self):
        if self.gpu is None:
            return 0, "NumPy (CPU)"
        return self.gpu.count, self.gpu.description


NAMES = (
    "v_s",
    "theta_s",
    "kappa_s",
    "xi_s",
    "rho_s",
    "v_f",
    "theta_f",
    "kappa_f",
    "xi_f",
    "rho_f",
    "C",
    "Y",
    "G",
    "ell",
    "eta",
    "event_sd",
)
BASE = np.array(
    [
        0.045,
        0.05,
        1.4,
        0.40,
        -0.50,
        0.018,
        0.018,
        16.0,
        0.8,
        -0.75,
        0.009,
        1.50,
        18.0,
        18.0,
        20.0,
        0.008,
    ]
)


def encode(phys):
    p = np.atleast_2d(np.asarray(phys, dtype=np.float64))
    if p.ndim != 2 or p.shape[1] != 16 or not np.isfinite(p).all():
        raise ValueError("paramètres invalides")
    if (
        np.any(p[:, [0, 1, 3, 5, 6, 8, 10, 13, 15]] < 0)
        or np.any(p[:, [2, 7, 12, 14]] <= 0)
        or np.any(abs(p[:, [4, 9]]) > 1)
        or np.any((p[:, 11] <= 1) | (p[:, 11] >= 2))
    ):
        raise ValueError("paramètres hors du domaine du modèle")
    out = np.empty((len(p), 19))
    out[:, :16] = p
    out[:, 15] = p[:, 15] ** 2
    out[:, 16] = p[:, 10] * gamma(-p[:, 11])
    out[:, 17] = p[:, 12] ** p[:, 11]
    out[:, 18] = out[:, 17] * np.expm1(p[:, 11] * np.log1p(1 / p[:, 12]))
    return out


def black(k, t, sigma, call):
    w = sigma * np.sqrt(t)
    d1 = -k / w + w / 2
    d2 = d1 - w
    return np.where(call, ndtr(d1) - np.exp(k) * ndtr(d2), np.exp(k) * ndtr(-d2) - ndtr(-d1))


class Pricer:
    def __init__(self, native, backend, threads, panel, order=24, dense=False, capacity=48):
        if not len(panel) or capacity < 1 or threads < 1:
            raise ValueError("panel vide ou dimensions invalides")
        if backend not in ("cpu", "cuda") or (backend == "cuda" and native.gpu is None):
            raise ValueError(f"moteur indisponible pour {backend}")
        self._lock = Lock()
        self.capacity = capacity
        self.panel = panel
        group_keys = sorted({(r["T"], r["exposure"]) for r in panel})
        self.time, self.exposure = np.array(group_keys, dtype=float).T.copy()
        lookup = {v: i for i, v in enumerate(group_keys)}
        self.group = np.asarray([lookup[r["T"], r["exposure"]] for r in panel], dtype=np.int32)
        x, w = roots_legendre(order)
        bands = np.array([0, 0.25, 1, 3, 7, 15, 31, 63, 127, 255.0])
        if dense:
            bands = np.sort(np.r_[bands, (bands[:-1] + bands[1:]) / 2, 383.0, 511.0])
        width = np.diff(bands) / 2
        scaled = ((bands[:-1] + width)[:, None] + width[:, None] * x).ravel()
        raw_weights = (width[:, None] * w).ravel()
        root_t = np.sqrt(self.time[:, None])
        self.u = scaled[None, :] / root_t
        self.control = np.exp(-0.5 * 0.25**2 * self.time[:, None] * (self.u**2 + 0.25))
        quad = raw_weights[None, :] / (math.pi * root_t * (self.u**2 + 0.25))
        k = np.array([r["k"] for r in panel])
        D_F = np.array([r["D"] * r["F"] for r in panel])
        phase = k[:, None] * self.u[self.group]
        scale = (D_F * np.exp(0.5 * k))[:, None] * quad[self.group]
        self.re = scale * np.cos(phase)
        self.im = scale * np.sin(phase)
        self.base = D_F * black(
            k, self.time[self.group], 0.25, np.array([r["cp"] == "C" for r in panel])
        )
        groups, nodes = self.u.shape
        if max(groups * nodes * capacity, len(panel) * nodes, len(panel) * capacity) > 2_000_000_000:
            raise ValueError("dimensions invalides")
        if backend == "cuda":
            self._panel_engine = native.gpu.open_panel(self)
        else:
            self._panel_engine = CpuPanel(self, threads)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        with self._lock:
            if self._panel_engine is not None:
                self._panel_engine.close()
                self._panel_engine = None

    def price(self, phys):
        with self._lock:
            if self._panel_engine is None:
                raise RuntimeError("moteur déjà fermé")
            params = encode(phys)
            prices = np.empty((len(params), len(self.panel)), dtype=np.float64)
            for start in range(0, len(params), self.capacity):
                batch = slice(start, start + self.capacity)
                self._panel_engine.evaluate(params[batch], prices[batch])
            if not np.isfinite(prices).all():
                raise FloatingPointError("prix non fini")
            return prices
