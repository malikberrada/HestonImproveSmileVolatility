"""CuPy manages device memory, runtime compilation and both CUDA launches."""

from importlib.resources import files

import numpy as np


class CudaEngine:
    def __init__(self, arch=None):
        try:
            import cupy as cp
        except (ImportError, OSError) as exc:
            raise RuntimeError(
                "Chargement de CuPy impossible. Relancer Lancer.py avec --backend cuda. "
                f"Détail : {exc}"
            ) from exc
        self.cp = cp
        try:
            self.count = cp.cuda.runtime.getDeviceCount()
            if not self.count:
                raise RuntimeError("aucun périphérique NVIDIA visible")
            self.device = cp.cuda.Device()
            capability = int(self.device.compute_capability)
            name = cp.cuda.runtime.getDeviceProperties(self.device.id)["name"]
            if isinstance(name, bytes):
                name = name.decode(errors="replace")
            self.description = f"{name} (sm_{capability}) | CuPy {cp.__version__}"
            if arch is not None and arch > capability:
                raise ValueError(f"--arch {arch} dépasse la capacité de la carte sm_{capability}")
            source = files(__package__).joinpath("kernels.cu").read_text(encoding="utf-8")
            with self.device:
                module = cp.RawModule(code=source, backend="nvrtc", options=("--std=c++17",))
                self.transform = module.get_function("transform")
                self.integrate = module.get_function("integrate")
        except Exception as exc:
            raise RuntimeError(f"Initialisation CUDA / NVRTC impossible : {exc}") from exc

    def open_panel(self, geometry):
        with self.device:
            return GpuPanel(self, geometry)


class GpuPanel:
    def __init__(self, engine, geometry):
        self.engine = engine
        cp = engine.cp
        self.groups, self.nodes = geometry.u.shape
        self.quotes = len(geometry.base)
        cap = geometry.capacity
        self.time = cp.asarray(geometry.time)
        self.exposure = cp.asarray(geometry.exposure)
        self.u = cp.asarray(geometry.u)
        self.control = cp.asarray(geometry.control)
        self.re = cp.asarray(geometry.re)
        self.im = cp.asarray(geometry.im)
        self.base = cp.asarray(geometry.base)
        self.group = cp.asarray(geometry.group)
        self.params = cp.empty((cap, 19), dtype=cp.float64)
        self.moments = cp.empty((cap, self.groups, self.nodes), dtype=cp.complex128)
        self.prices = cp.empty((cap, self.quotes), dtype=cp.float64)
        # Geometry can be consumed in a different calling thread/stream later.
        cp.cuda.get_current_stream().synchronize()

    def evaluate(self, params, out):
        count = len(params)
        width = 128  # integrate() reduces exactly four warps.
        size = count * self.groups * self.nodes
        groups, nodes = np.int32(self.groups), np.int32(self.nodes)
        with self.engine.device:
            self.params[:count].set(params)
            self.engine.transform(
                ((size + width - 1) // width,), (width,),
                (self.params, self.time, self.exposure, self.u, self.control,
                 groups, nodes, np.int32(count), self.moments),
            )
            self.engine.integrate(
                (count * self.quotes,), (width,),
                (self.moments, self.re, self.im, self.base, self.group,
                 groups, nodes, np.int32(self.quotes), self.prices),
            )
            self.prices[:count].get(out=out, blocking=True)

    def close(self):
        # Pricer drops this object and its CuPy arrays together. CuPy owns the pool.
        pass
