"""Hình học lấy cảm hứng từ tự nhiên: siêu công thức Gielis (tràng hoa + nhuỵ) và kiểm tra EBL."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

# shapely.geometry.Polygon: tạo và thao tác đa giác 2D (co, giãn, hợp, hiệu, khoảng cách)
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from .config import GeometryConfig
from .genes import Design


@dataclass
class Shapes:
    """Chứa danh sách đa giác kim loại mặt trên của một ô đơn vị (đơn vị chiều dài: nm)."""

    polygons: list[BaseGeometry]
    # True nếu thoả mãn toàn bộ ràng buộc chế tạo (14)-(16)
    feasible: bool
    # Thông tin phụ: gap_cell, gap_in, open_ratio, tỉ lệ phủ fill, lý do lỗi (why)
    info: dict[str, Any] = field(default_factory=dict)


def superformula(
    theta: np.ndarray, m: float, n1: float, n2: float, n3: float, a: float = 1.0, b: float = 1.0
) -> np.ndarray:
    """Siêu công thức Gielis trong toạ độ cực r(θ), công thức (13)."""
    t = m * theta / 4.0
    # Tính (|cos(t)/a|^n2 + |sin(t)/b|^n3)^(-1/n1) trên toàn mảng góc theta
    return (np.abs(np.cos(t) / a) ** n2 + np.abs(np.sin(t) / b) ** n3) ** (-1.0 / n1)


def sf_polygon(R: float, m: int, n1: float, n2: float, n_theta: int) -> BaseGeometry:
    """Tạo đa giác Gielis đã chuẩn hoá sao cho bán kính cực đại bằng đúng ``R``."""
    # np.linspace(..., endpoint=False): chia đều n_theta góc trong [0, 2π)
    th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    r = superformula(th, m, n1, n2, n2)
    # Chuẩn hoá bán kính cực đại về R
    r = R * r / r.max()
    # np.c_[x, y]: ghép 2 vector x, y thành mảng toạ độ (n_theta, 2)
    # Polygon(...).buffer(0): tạo đa giác Shapely và sửa tự động nếu có tự cắt nhẹ
    return Polygon(np.c_[r * np.cos(th), r * np.sin(th)]).buffer(0)


def build_shapes(d: Design, geo: GeometryConfig) -> Shapes:
    """Dựng tràng hoa (+ nhuỵ) và kiểm tra 3 ràng buộc chế tạo (14)–(16)."""
    info: dict[str, Any] = {}
    # Dựng biên ngoài tràng hoa S_o
    S_o = sf_polygon(d["R_o"], d["m_o"], d["n1_o"], d["n2_o"], geo.n_theta)
    # Phép co hình thái (erosion) một khoảng w_r; join_style=1 (round) giữ góc bo tự nhiên
    hole = S_o.buffer(-d["w_r"], join_style=1)
    # Nếu lỗ khác rỗng -> khoét lỗ khỏi S_o để được vành tràng hoa; ngược lại giữ đặc (Topology A)
    corolla = S_o.difference(hole) if not hole.is_empty else S_o
    polygons: list[BaseGeometry] = [corolla]

    # Công thức (14): khoảng hở giữa hai ô đơn vị lân cận >= g_min (100 nm)
    # S_o.bounds trả về (minx, miny, maxx, maxy); do đối xứng C4 nên xét theo trục x
    gap = d["P"] - 2 * max(abs(S_o.bounds[0]), abs(S_o.bounds[2]))
    info["gap_cell"] = float(gap)
    ok = gap >= geo.g_min
    if not ok:
        info["why"] = "cell gap"

    # Công thức (15): nếu có nhuỵ (R_i >= 50 nm), nhuỵ phải nằm trong lỗ và cách tràng hoa >= g_min
    if d["R_i"] >= geo.R_i_min:
        if hole.is_empty:
            ok = False
            info["why"] = "pistil without hole"
        else:
            S_i = sf_polygon(d["R_i"], d["m_i"], d["n1_i"], d["n2_i"], geo.n_theta)
            # .distance(): khoảng cách Euclid ngắn nhất giữa nhuỵ S_i và tràng hoa
            info["gap_in"] = float(S_i.distance(corolla))
            # .within(hole): kiểm tra S_i nằm hoàn toàn bên trong phần lỗ
            if not (info["gap_in"] >= geo.g_min and S_i.within(hole)):
                ok = False
                info.setdefault("why", "pistil gap")
            polygons.append(S_i)

    # Công thức (16): kiểm tra bề rộng chi tiết tối thiểu >= w_min bằng phép mở hình thái
    # .union(): gộp tràng hoa và nhuỵ thành một hình tổng hợp T
    top = polygons[0] if len(polygons) == 1 else polygons[0].union(polygons[1])
    # Phép mở O_{w_min/2}(T) = co vào w_min/2 rồi giãn ra w_min/2 để xoá chi tiết mảnh < w_min
    opened = top.buffer(-geo.w_min / 2).buffer(geo.w_min / 2)
    info["open_ratio"] = float(opened.area / top.area) if top.area > 0 else 0.0
    if info["open_ratio"] < geo.open_ratio_min:
        ok = False
        info.setdefault("why", "min feature width")
    # Tỉ lệ diện tích kim loại phủ trên ô đơn vị (fill factor)
    info["fill"] = float(top.area / d["P"] ** 2)
    return Shapes(polygons=polygons, feasible=bool(ok), info=info)
