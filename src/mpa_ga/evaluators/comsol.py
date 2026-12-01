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


_UNIT_SCALE = {"m": 1e-9, "um": 1e-6, "nm": 1.0}


class ComsolEvaluator:
    """Loads the finished template once and re-evaluates it for each individual.

    Auto-detects template conventions (parameter names ``t_d``/``td``, ``t_m``/``tm``,
    geometry unit ``nm``/``m``, cell origin center vs corner, physics tag ``ewfd``/``emw``,
    and ``intop_metal`` availability) so it works with both the paper's Table 2 template
    and custom user ``.mph`` files.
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

        # --- auto-detect template conventions ----------------------------------
        params = set(self.model.parameters())
        self.par_map = {
            "P": "P",
            "t_d": "td" if "td" in params and "t_d" not in params else "t_d",
            "t_m": "tm" if "tm" in params and "t_m" not in params else "t_m",
        }
        self.has_mat_id = "mat_id" in params
        self.has_gam_scale = "gam_scale" in params

        comp = self.model.java.component("comp1")
        geom = comp.geom("geom1")
        unit = str(geom.lengthUnit())
        if unit not in _UNIT_SCALE:
            raise ValueError(f"Unsupported geom1 lengthUnit {unit!r}; expected nm, um or m")
        self.xy_scale = _UNIT_SCALE[unit]
        gtags = set(str(t) for t in geom.feature().tags())
        self.corner_cell = (
            "blk1" in gtags and str(geom.feature("blk1").getString("base")) == "corner"
        )

        ptags = set(str(t) for t in comp.physics().tags())
        self.phys = "ewfd" if "ewfd" in ptags else "emw"
        ctags = set(str(t) for t in comp.cpl().tags())
        self.expr_R = f"{self.phys}.Rtotal"
        self.expr_AQ = (
            f"intop_metal({self.phys}.Qh)/P_in"
            if "intop_metal" in ctags and "P_in" in params
            else f"1-{self.expr_R}"
        )

        std = self.model.java.study("std1")
        stags = set(str(t) for t in std.feature().tags())
        if "param" in stags:
            std.feature("param").active(False)  # sweep is handled via freq plist
        std.feature("freq").set("punit", "Hz")

        log.info(
            "COMSOL %s loaded %s (phys=%s, unit=%s, corner=%s, AQ=%s)",
            self.client.version,
            template,
            self.phys,
            unit,
            self.corner_cell,
            self.expr_AQ,
        )

    def _set_top_layer(self, polygons: list[BaseGeometry], offset_nm: float) -> None:
        """Replace all features in work plane ``wp1`` by the given shapely polygons."""
        import jpype

        wp = self.model.java.component("comp1").geom("geom1").feature(self.wp_tag).geom()
        for tag in list(wp.feature().tags()):
            wp.feature().remove(tag)

        def poly(tag: str, ring) -> str:
            xy = (np.asarray(ring.coords)[:-1] + offset_nm) * self.xy_scale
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
        for k, pname in self.par_map.items():
            m.parameter(pname, f"{d[k]:.3f}[nm]")
        if self.has_mat_id:
            m.parameter("mat_id", str(d["mat"]))
        if self.has_gam_scale:
            m.parameter("gam_scale", f"{float(d.get('gam_scale', 1.0)):.4g}")
        offset_nm = d["P"] / 2.0 if self.corner_cell else 0.0
        self._set_top_layer(shapes.polygons, offset_nm)
        freqs = C0 / (lam_um * 1e-6)
        m.java.study("std1").feature("freq").set(
            "plist", " ".join(f"{f:.8e}" for f in np.sort(freqs))
        )
        try:
            m.build()
            m.mesh()
            m.solve(self.study)
            f = np.atleast_1d(m.evaluate("freq", "Hz", dataset=self.ds))
            A_Q = np.atleast_1d(m.evaluate(self.expr_AQ, dataset=self.ds))
            R = np.atleast_1d(m.evaluate(self.expr_R, dataset=self.ds))
        finally:
            m.clear()  # drop solution and mesh so memory does not grow per individual
        lam = C0 / f * 1e6
        order = np.argsort(lam)
        return lam[order], np.real(A_Q[order]), np.real(1 - R[order])
