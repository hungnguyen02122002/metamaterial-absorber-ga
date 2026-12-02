"""Bộ đánh giá COMSOL điều khiển qua thư viện MPh (mỗi tiến trình giữ một phiên COMSOL riêng)."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
from shapely.geometry.base import BaseGeometry

from ..genes import Design
from ..geometry import Shapes
from ..spectrum import C0

log = logging.getLogger(__name__)

# Hệ số quy đổi toạ độ đa giác từ nm sang đơn vị chiều dài hiện tại của geom1
_UNIT_SCALE = {"m": 1e-9, "um": 1e-6, "nm": 1.0}


class ComsolEvaluator:
    """Nạp file mẫu COMSOL một lần khi khởi tạo và giải lại cho từng cá thể.

    Tự động nhận diện quy ước của file ``.mph`` (tên tham số ``t_d``/``td``, ``t_m``/``tm``,
    đơn vị hình học ``nm``/``m``, gốc ô đơn vị ở tâm hay góc, tag vật lý ``ewfd``/``emw`` và
    toán tử ``intop_metal``) để chạy tương thích cả mẫu Bảng 2 lẫn file ``.mph`` tuỳ biến.
    """

    def __init__(
        self,
        template: str | Path,
        cores: int = 1,
        freq_batch: int = 16,
        wp_tag: str = "wp1",
        study: str = "Study 1",
        dataset: str = "Study 1//Solution 1",
    ) -> None:
        # Nhập mph muộn bên trong __init__ để chế độ --mock không cần cài COMSOL/Java
        import mph

        template = Path(template)
        if not template.is_file():
            raise FileNotFoundError(f"COMSOL template not found: {template.resolve()}")
        # mph.start(): khởi chạy tiến trình COMSOL server cục bộ và kết nối JVM (JPype)
        self.client = mph.start(cores=cores)
        # self.client.load(): nạp file .mph vào bộ nhớ COMSOL
        self.model = self.client.load(str(template))
        self.freq_batch = freq_batch
        self.wp_tag = wp_tag
        self.study = study
        self.ds = dataset

        # --- Tự động nhận diện quy ước của file .mph --------------------------
        # self.model.parameters(): lấy danh sách tên toàn bộ tham số toàn cục trong model
        params = set(self.model.parameters())
        self.par_map: dict[str, str] = {}
        for gene_k, candidates in (
            ("P", ("P", "L1")),
            ("t_d", ("t_d", "td")),
            ("t_m", ("t_m", "tm", "H6")),
        ):
            match = next((c for c in candidates if c in params), None)
            if match is not None:
                self.par_map[gene_k] = match
        self.has_mat_id = "mat_id" in params
        self.has_gam_scale = "gam_scale" in params

        # Truy cập API Java gốc của COMSOL qua model.java
        comp = self.model.java.component("comp1")
        geom = comp.geom("geom1")
        # Lấy đơn vị chiều dài của geom1 ("m", "um" hoặc "nm")
        unit = str(geom.lengthUnit())
        if unit not in _UNIT_SCALE:
            raise ValueError(f"Unsupported geom1 lengthUnit {unit!r}; expected nm, um or m")
        self.xy_scale = _UNIT_SCALE[unit]
        # Kiểm tra nếu có khối blk1 đặt theo góc (base="corner") thì tâm ô nằm ở (P/2, P/2)
        gtags = {str(t) for t in geom.feature().tags()}
        self.corner_cell = (
            "blk1" in gtags and str(geom.feature("blk1").getString("base")) == "corner"
        )

        # Nhận diện tag vật lý: ewfd (Wave Optics) hoặc emw (RF Module)
        ptags = {str(t) for t in comp.physics().tags()}
        self.phys = "ewfd" if "ewfd" in ptags else "emw"
        # Mẫu chuẩn Bảng 2 dùng intop_metal + Rtotal; mẫu 1-cổng tuỳ biến dùng |S11|^2
        ctags = {str(t) for t in comp.cpl().tags()}
        if "intop_metal" in ctags and "P_in" in params:
            self.expr_R = f"{self.phys}.Rtotal"
            self.expr_AQ = f"intop_metal({self.phys}.Qh)/P_in"
        else:
            self.expr_R = f"abs({self.phys}.S11)^2"
            self.expr_AQ = f"1-{self.expr_R}"

        # Kiểm tra nút study std1: tắt Parametric Sweep nếu có để tránh quét chồng chéo
        std = self.model.java.study("std1")
        stags = {str(t) for t in std.feature().tags()}
        if "param" in stags:
            std.feature("param").active(False)
        # Đặt đơn vị tần số của bước Frequency Domain về Hz cho khớp với plist
        std.feature("freq").set("punit", "Hz")

        log.info(
            "COMSOL %s loaded %s (phys=%s, pars=%s, unit=%s, corner=%s, AQ=%s)",
            self.client.version,
            template,
            self.phys,
            self.par_map,
            unit,
            self.corner_cell,
            self.expr_AQ,
        )

    def _set_top_layer(self, polygons: list[BaseGeometry], offset_nm: float) -> None:
        """Xoá hình cũ trong mặt phẳng làm việc ``wp1`` và vẽ lại các đa giác Shapely mới."""
        import jpype

        wp = self.model.java.component("comp1").geom("geom1").feature(self.wp_tag).geom()
        # Xoá toàn bộ feature 2D hiện có trong wp1 trước khi dựng lại
        for tag in list(wp.feature().tags()):
            wp.feature().remove(tag)

        def poly(tag: str, ring) -> str:
            """Tạo một nút Polygon trong wp1 từ đường viền ``ring`` của Shapely."""
            # Bỏ đỉnh cuối (trùng đỉnh đầu), dịch tâm (nếu corner) và đổi sang đơn vị của geom1
            xy = (np.asarray(ring.coords)[:-1] + offset_nm) * self.xy_scale
            f = wp.create(tag, "Polygon")
            f.set("source", "table")
            # jpype.JArray(jpype.JDouble, 2): ép mảng 2D Python thành double[][] của Java
            f.set("table", jpype.JArray(jpype.JDouble, 2)(xy.tolist()))
            return tag

        objs: list[str] = []
        # Tách MultiPolygon thành các Polygon đơn (phòng trường hợp co hình thái làm đứt mảnh)
        parts = [g for p in polygons for g in getattr(p, "geoms", [p])]
        for k, p in enumerate(parts):
            ext = poly(f"pe{k}", p.exterior)
            holes = [poly(f"ph{k}_{h}", r) for h, r in enumerate(p.interiors)]
            if holes:
                # Nếu đa giác có lỗ bên trong (tràng hoa) -> dùng phép hiệu Difference
                dif = wp.create(f"dif{k}", "Difference")
                dif.selection("input").set([ext])
                dif.selection("input2").set(holes)
                objs.append(f"dif{k}")
            else:
                objs.append(ext)
        if len(objs) > 1:
            # Nếu có nhiều phần rời nhau (tràng hoa + nhuỵ) -> gộp bằng Union, bỏ biên trong
            uni = wp.create("uni", "Union")
            uni.selection("input").set(objs)
            # jpype.JBoolean(False): tránh lỗi trùng nạp (ambiguous overload) với int trong JPype
            uni.set("intbnd", jpype.JBoolean(False))

    def __call__(
        self, d: Design, shapes: Shapes, lam_um: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cập nhật tham số & hình học, chạy mô phỏng COMSOL và trích xuất phổ A_Q, 1-R."""
        m = self.model
        # Ghi các tham số hình học toàn cục (P, t_d/td, t_m/tm)
        for k, pname in self.par_map.items():
            m.parameter(pname, f"{d[k]:.3f}[nm]")
        if self.has_mat_id:
            m.parameter("mat_id", str(d["mat"]))
        if self.has_gam_scale:
            m.parameter("gam_scale", f"{float(d.get('gam_scale', 1.0)):.4g}")
        # Nếu ô đơn vị đặt theo góc thì dịch đa giác sang tâm (P/2, P/2)
        offset_nm = d["P"] / 2.0 if self.corner_cell else 0.0
        self._set_top_layer(shapes.polygons, offset_nm)
        # Quy đổi lưới bước sóng [µm] sang tần số [Hz] và sắp xếp tăng dần
        freqs = np.sort(C0 / (lam_um * 1e-6))
        freq_node = m.java.study("std1").feature("freq")
        # Chia danh sách tần số thành các lô nhỏ để in tiến độ % mà vẫn giữ nguyên 1 lưới
        step = len(freqs) if self.freq_batch <= 0 else self.freq_batch
        batches = [freqs[i : i + step] for i in range(0, len(freqs), step)]
        f_parts, aq_parts, r_parts = [], [], []
        done = 0
        try:
            # Dựng hình học và chia lưới 1 lần duy nhất cho toàn bộ các lô tần số
            log.info("COMSOL: build() + mesh() (P=%.1f nm, %d freqs)...", d["P"], len(freqs))
            m.build()
            m.mesh()
            for batch in batches:
                t_b = time.perf_counter()
                freq_node.set("plist", " ".join(f"{val:.8e}" for val in batch))
                m.solve(self.study)
                # np.atleast_1d(): đảm bảo kết quả luôn là mảng 1D ngay cả khi chỉ có 1 tần số
                f_parts.append(np.atleast_1d(m.evaluate("freq", "Hz", dataset=self.ds)))
                aq_parts.append(np.atleast_1d(m.evaluate(self.expr_AQ, dataset=self.ds)))
                r_parts.append(np.atleast_1d(m.evaluate(self.expr_R, dataset=self.ds)))
                done += len(batch)
                log.info(
                    "COMSOL: solved %d/%d freqs (%.0f%%) in %.1fs",
                    done,
                    len(freqs),
                    100.0 * done / len(freqs),
                    time.perf_counter() - t_b,
                )
        finally:
            # m.clear(): xoá lưới và nghiệm sau mỗi cá thể để RAM không tăng theo số thế hệ
            m.clear()
        # Ghép kết quả các lô, quy đổi tần số về bước sóng [µm] và sắp xếp tăng dần
        f = np.concatenate(f_parts)
        A_Q = np.concatenate(aq_parts)
        R = np.concatenate(r_parts)
        lam = C0 / f * 1e6
        order = np.argsort(lam)
        return lam[order], np.real(A_Q[order]), np.real(1 - R[order])
