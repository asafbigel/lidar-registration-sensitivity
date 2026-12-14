"""Portable binding to PCL 1.14 NDT. The optimiser is supplied by PCL."""

import ctypes as ct
import os, time, weakref
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from .geometry import validate_transform, transform_points


class PCLNDT:
    def __init__(self, source, target, cfg):
        start = time.perf_counter()
        vals = (cfg.ndt_resolution_m, cfg.ndt_step_size, cfg.ndt_epsilon)
        if (
            not all(np.isfinite(vals))
            or min(vals) <= 0
            or vals[2] / 2 > vals[1]
            or not 1 <= cfg.max_iterations <= 200
        ):
            raise ValueError("Invalid NDT settings")
        default = Path(__file__).resolve().parents[2] / "native/ndt/build/libregistration_ndt.so"
        path = Path(os.environ.get("LIDAR_NDT_LIBRARY", default))
        if not path.is_file():
            raise RuntimeError("Build study/native/ndt or set LIDAR_NDT_LIBRARY")
        lib = self.lib = ct.CDLL(str(path.resolve()))
        f = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
        d = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        lib.version.restype = lib.failure.restype = ct.c_char_p
        if not lib.version().decode().startswith("1.14."):
            raise RuntimeError("Requires PCL 1.14.x")
        lib.prepare.argtypes = [f, ct.c_int, f, ct.c_int] + [ct.c_double] * 3
        lib.prepare.restype = ct.c_void_p
        lib.release.argtypes = [ct.c_void_p]
        lib.release.restype = None
        lib.solve.argtypes = [ct.c_void_p, f, ct.c_int, f, d, d]
        lib.solve.restype = ct.c_int
        s, t = [np.ascontiguousarray(x, np.float32) for x in [source, target]]
        if any(
            x.ndim != 2 or x.shape[1] != 3 or len(x) < 6 or not np.isfinite(x).all() for x in [s, t]
        ):
            raise ValueError("Expected finite XYZ clouds")
        self.ptr = lib.prepare(s, len(s), t, len(t), *vals)
        if not self.ptr:
            raise RuntimeError(lib.failure().decode())
        self.cleanup = weakref.finalize(self, lib.release, self.ptr)
        self.budget = cfg.max_iterations
        self.params = dict(
            resolution_m=vals[0],
            step_size=vals[1],
            epsilon=vals[2],
            max_iterations=self.budget,
            pcl=lib.version().decode(),
        )
        self.setup = time.perf_counter() - start
        self.source = np.asarray(source, float)
        self.tree = cKDTree(target)

    def align(self, initial):
        from .registration import Result

        validate_transform(initial)
        guess = np.ascontiguousarray(initial, np.float32)
        final = np.empty((4, 4), np.float32)
        info = np.empty(4)
        H = np.empty((6, 6))
        if self.lib.solve(self.ptr, guess, self.budget, final, info, H):
            raise RuntimeError(self.lib.failure().decode())
        if not np.isfinite(info).all():
            raise FloatingPointError("Nonfinite NDT diagnostics")
        elapsed, it, flag, score = info
        # Apply the measured float increment to the original double pose, as in the earlier studies.
        X = np.array(initial, float, copy=True)
        X[:3, 3] += final[:3, 3].astype(float) - guess[:3, 3]
        X[:3, :3] = (
            Rotation.from_matrix(
                final[:3, :3].astype(float) @ guess[:3, :3].astype(float).T
            ).as_matrix()
            @ X[:3, :3]
        )
        validate_transform(X)
        status = (
            "missing_support"
            if score <= 0
            else "iteration_limit"
            if it >= self.budget
            else "converged"
            if flag
            else "failed"
        )
        count = int((self.tree.query(transform_points(self.source, X))[0] <= 1.0).sum())
        cond = float(np.linalg.cond(H)) if np.isfinite(H).all() else np.inf
        return Result(
            X,
            float(elapsed),
            status == "converged",
            count,
            int(it),
            cond if np.isfinite(cond) else None,
            self.setup,
            dict(
                self.params,
                status=status,
                pcl_stop=bool(flag),
                score=float(score),
                raw_pose=final.tolist(),
                inlier_definition="source NN within 1 m",
            ),
        )
