"""COMSOL evaluator driven through MPh (one COMSOL session per process)."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from shapely.geometry.base import BaseGeometry

from ..genes import Design
from ..geometry import Shapes
from ..spectrum import C0

log = logging.getLogger(__name__)


class ComsolEvaluator:
    """Loads the finished template once and re-evaluates it for each individual.

    Tags used here must match Table 2 of the paper: ``comp1``, ``geom1``, ``wp1``,
    ``std1``/``freq``, dataset ``Study 1//Solution 1``, operator ``intop_metal``.
    """

    def __init__(
        self,
        template: str | Path,
        cores: int = 1,
        wp_tag: str = "wp1",
        study: str = "Study 1",
        dataset: str = "Study 1//Solution 1",
    ) -> None:
        import mph

        template = Path(template)
        if not template.is_file():
            raise FileNotFoundError(f"COMSOL template not found: {template.resolve()}")
        self.client = mph.start(cores=cores)
        self.model = self.client.load(str(template))
        self.wp_tag = wp_tag
        self.study = study
        self.ds = dataset
        log.info("COMSOL %s loaded %s", self.client.version, template)

    def _set_top_layer(self, polygons: list[BaseGeometry]) -> None:
        """Replace all features in work plane ``wp1`` by the given shapely polygons."""
        import jpype

        wp = self.model.java.component("comp1").geom("geom1").feature(self.wp_tag).geom()
        for tag in list(wp.feature().tags()):
            wp.feature().remove(tag)

        def poly(tag: str, ring) -> str:
            xy = np.asarray(ring.coords)[:-1]  # drop closing vertex
            f = wp.create(tag, "Polygon")
            f.set("source", "table")
            f.set("table", jpype.JArray(jpype.JDouble, 2)(xy.tolist()))
            return tag

        objs: list[str] = []
        # fix: flatten MultiPolygons (e.g. a star whose erosion splits into pieces)
        parts = [g for p in polygons for g in getattr(p, "geoms", [p])]
        for k, p in enumerate(parts):
            ext = poly(f"pe{k}", p.exterior)
            holes = [poly(f"ph{k}_{h}", r) for h, r in enumerate(p.interiors)]
            if holes:
                dif = wp.create(f"dif{k}", "Difference")
                dif.selection("input").set([ext])
                dif.selection("input2").set(holes)
                objs.append(f"dif{k}")
            else:
                objs.append(ext)
        if len(objs) > 1:
            uni = wp.create("uni", "Union")
            uni.selection("input").set(objs)
            uni.set("intbnd", jpype.JBoolean(False))

    def __call__(
        self, d: Design, shapes: Shapes, lam_um: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m = self.model
        for k in ("P", "t_d", "t_m"):
            m.parameter(k, f"{d[k]:.3f}[nm]")
        m.parameter("mat_id", str(d["mat"]))
        m.parameter("gam_scale", f"{float(d.get('gam_scale', 1.0)):.4g}")
        self._set_top_layer(shapes.polygons)
        freqs = C0 / (lam_um * 1e-6)
        m.java.study("std1").feature("freq").set(
            "plist", " ".join(f"{f:.8e}" for f in np.sort(freqs))
        )
        try:
            m.build()
            m.mesh()
            m.solve(self.study)
            f = np.atleast_1d(m.evaluate("freq", "Hz", dataset=self.ds))
            A_Q = np.atleast_1d(m.evaluate("intop_metal(ewfd.Qh)/P_in", dataset=self.ds))
            R = np.atleast_1d(m.evaluate("ewfd.Rtotal", dataset=self.ds))
        finally:
            m.clear()  # drop solution and mesh so memory does not grow per individual
        lam = C0 / f * 1e6
        order = np.argsort(lam)
        return lam[order], np.real(A_Q[order]), np.real(1 - R[order])
