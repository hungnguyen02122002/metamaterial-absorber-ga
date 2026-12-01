"""Temporal coupled-mode surrogate; only for testing the pipeline without COMSOL."""

from __future__ import annotations

import math

import numpy as np

from ..genes import Design
from ..geometry import Shapes

_N_SPACER = (1.70, 1.42, 3.42)  # Al2O3, SiO2, Si


class MockEvaluator:
    def __call__(
        self, d: Design, shapes: Shapes, lam_um: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_d = _N_SPACER[d["mat"]]
        n_g = n_d * math.sqrt(1 + 25.0 / d["t_d"])
        w = 2 * np.pi / lam_um
        w_mean = float(w.mean())
        s_gam = float(d.get("gam_scale", 1.0))  # extension: loss scale used by `verify`
        A = np.zeros_like(lam_um)

        def lor(lr: float, gr: float, ga: float) -> np.ndarray:
            w0 = 2 * np.pi / lr
            return 4 * gr * ga / ((w - w0) ** 2 + (gr + ga) ** 2)

        polys = shapes.polygons
        D_o = 2 * math.sqrt(polys[0].convex_hull.area / np.pi) * 1e-3
        A += lor(2.05 * n_g * D_o, 0.004 * d["t_d"] / 50 * w_mean, 0.02 * s_gam * w_mean)
        if len(polys) > 1:
            D_i = 2 * math.sqrt(polys[1].area / np.pi) * 1e-3
            A += lor(2.05 * n_g * D_i, 0.005 * d["t_d"] / 50 * w_mean, 0.025 * s_gam * w_mean)
        A += 0.8 * lor(d["P"] * 1e-3 * 1.003, 0.004 * w_mean, 0.004 * s_gam * w_mean)
        A = np.clip(A, 0, 1)
        return lam_um, A, A
