"""Mô hình thay thế dựa trên lý thuyết mode ghép (CMT); chỉ dùng để kiểm thử đường ống."""

from __future__ import annotations

import math

import numpy as np

from ..genes import Design
from ..geometry import Shapes

# Chiết suất gần đúng của 3 vật liệu lớp đệm: (Al2O3, SiO2, Si)
_N_SPACER = (1.70, 1.42, 3.42)


class MockEvaluator:
    """Bộ đánh giá giả lập bằng tổng các đỉnh Lorentzian theo lý thuyết mode ghép (9)."""

    def __call__(
        self, d: Design, shapes: Shapes, lam_um: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Lấy chiết suất lớp đệm theo gen mat (0, 1, 2)
        n_d = _N_SPACER[d["mat"]]
        # Chiết suất hiệu dụng plasmon khe n_gsp tăng khi lớp đệm t_d mỏng
        n_g = n_d * math.sqrt(1 + 25.0 / d["t_d"])
        # Chuyển bước sóng [µm] sang tần số không gian góc w = 2π/λ
        w = 2 * np.pi / lam_um
        w_mean = float(w.mean())
        # Hệ số nhân tổn hao s_gamma (mặc định 1.0, tăng trong [1, 3] khi chạy verify)
        s_gam = float(d.get("gam_scale", 1.0))
        A = np.zeros_like(lam_um)

        def lor(lr: float, gr: float, ga: float) -> np.ndarray:
            """Tính phổ hấp thụ Lorentzian công thức (9) với cộng hưởng tại bước sóng lr."""
            w0 = 2 * np.pi / lr
            return 4 * gr * ga / ((w - w0) ** 2 + (gr + ga) ** 2)

        polys = shapes.polygons
        # Đường kính hiệu dụng của bao lồi tràng hoa (đổi từ nm sang µm bằng * 1e-3)
        D_o = 2 * math.sqrt(polys[0].convex_hull.area / np.pi) * 1e-3
        # Cộng hưởng mode MP chính của tràng hoa
        A += lor(2.05 * n_g * D_o, 0.004 * d["t_d"] / 50 * w_mean, 0.02 * s_gam * w_mean)
        if len(polys) > 1:
            # Nếu có nhuỵ: cộng thêm cộng hưởng MP thứ hai của nhuỵ
            D_i = 2 * math.sqrt(polys[1].area / np.pi) * 1e-3
            A += lor(2.05 * n_g * D_i, 0.005 * d["t_d"] / 50 * w_mean, 0.025 * s_gam * w_mean)
        # Cộng hưởng SPP mạng bậc (1, 0) nằm gần chu kỳ P
        A += 0.8 * lor(d["P"] * 1e-3 * 1.003, 0.004 * w_mean, 0.004 * s_gam * w_mean)
        # np.clip(..., 0, 1): giới hạn độ hấp thụ vật lý trong đoạn [0, 1]
        A = np.clip(A, 0, 1)
        return lam_um, A, A
