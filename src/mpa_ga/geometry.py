"""Nature-inspired geometry: Gielis superformula (corolla + pistil) and fabrication checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from .config import GeometryConfig
from .genes import Design


@dataclass
class Shapes:
    """Top-metal pattern of one unit cell (lengths in nm)."""

    polygons: list[BaseGeometry]
    feasible: bool
    info: dict[str, Any] = field(default_factory=dict)


def superformula(
    theta: np.ndarray, m: float, n1: float, n2: float, n3: float, a: float = 1.0, b: float = 1.0
) -> np.ndarray:
    """Gielis superformula, Eq. (13)."""
    t = m * theta / 4.0
    return (np.abs(np.cos(t) / a) ** n2 + np.abs(np.sin(t) / b) ** n3) ** (-1.0 / n1)


def sf_polygon(R: float, m: int, n1: float, n2: float, n_theta: int) -> BaseGeometry:
    """Polygon of a Gielis shape normalised so that its max radius equals ``R``."""
    th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    r = superformula(th, m, n1, n2, n2)
    r = R * r / r.max()
    return Polygon(np.c_[r * np.cos(th), r * np.sin(th)]).buffer(0)


def build_shapes(d: Design, geo: GeometryConfig) -> Shapes:
    """Build corolla (+ pistil) and evaluate constraints (14)-(16)."""
    info: dict[str, Any] = {}
    S_o = sf_polygon(d["R_o"], d["m_o"], d["n1_o"], d["n2_o"], geo.n_theta)
    hole = S_o.buffer(-d["w_r"], join_style=1)  # morphological erosion E_wr(S_o)
    corolla = S_o.difference(hole) if not hole.is_empty else S_o
    polygons: list[BaseGeometry] = [corolla]

    # Eq. (14): gap to neighbouring cells (C4 symmetry -> x extent equals y extent)
    gap = d["P"] - 2 * max(abs(S_o.bounds[0]), abs(S_o.bounds[2]))
    info["gap_cell"] = float(gap)
    ok = gap >= geo.g_min
    if not ok:
        info["why"] = "cell gap"

    # Eq. (15): pistil inside the hole with a minimum gap
    if d["R_i"] >= geo.R_i_min:
        if hole.is_empty:
            ok = False
            info["why"] = "pistil without hole"
        else:
            S_i = sf_polygon(d["R_i"], d["m_i"], d["n1_i"], d["n2_i"], geo.n_theta)
            info["gap_in"] = float(S_i.distance(corolla))
            if not (info["gap_in"] >= geo.g_min and S_i.within(hole)):
                ok = False
                info.setdefault("why", "pistil gap")
            polygons.append(S_i)

    # Eq. (16): fabrication check via morphological opening with radius w_min/2
    top = polygons[0] if len(polygons) == 1 else polygons[0].union(polygons[1])
    opened = top.buffer(-geo.w_min / 2).buffer(geo.w_min / 2)
    info["open_ratio"] = float(opened.area / top.area) if top.area > 0 else 0.0
    if info["open_ratio"] < geo.open_ratio_min:
        ok = False
        info.setdefault("why", "min feature width")
    info["fill"] = float(top.area / d["P"] ** 2)
    return Shapes(polygons=polygons, feasible=bool(ok), info=info)
