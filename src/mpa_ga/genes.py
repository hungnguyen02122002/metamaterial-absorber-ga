"""Định nghĩa nhiễm sắc thể 13 gen (Bảng 3), giải mã/mã hoá, sửa chữa Lamarck và khởi tạo."""

from __future__ import annotations

from typing import Any

import numpy as np

from .config import GeometryConfig

# Danh sách 13 gen: (tên, cận dưới, cận trên, loại 'r' số thực / 'i' chỉ số nguyên)
GENES: list[tuple[str, float, float, str]] = [
    ("P", 1000.0, 2200.0, "r"),  # Chu kỳ ô đơn vị [nm] (P <= 2200 để tránh nhiễu xạ tại 2.2 um)
    ("t_d", 20.0, 300.0, "r"),  # Bề dày lớp đệm điện môi [nm] (điều khiển ghép tới hạn)
    ("t_m", 50.0, 120.0, "r"),  # Bề dày kim loại cộng hưởng phía trên [nm]
    ("R_o", 300.0, 1050.0, "r"),  # Bán kính cực đại tràng hoa [nm]
    ("m_o", 0.0, 3.0, "i"),  # Chỉ số bậc đối xứng tràng hoa -> (0, 4, 8, 12)
    ("n1_o", 0.5, 6.0, "r"),  # Tham số Gielis n1 của tràng hoa (độ nhọn cánh)
    ("n2_o", 0.5, 12.0, "r"),  # Tham số Gielis n2=n3 của tràng hoa (độ phồng cánh)
    ("w_r", 100.0, 1050.0, "r"),  # Bề rộng dải tràng hoa [nm] (lớn -> cấu trúc đặc)
    ("R_i", 0.0, 600.0, "r"),  # Bán kính cực đại nhuỵ [nm] (< R_i_min -> không có nhuỵ)
    ("m_i", 0.0, 2.0, "i"),  # Chỉ số bậc đối xứng nhuỵ -> (0, 4, 8)
    ("n1_i", 0.5, 6.0, "r"),  # Tham số Gielis n1 của nhuỵ
    ("n2_i", 0.5, 12.0, "r"),  # Tham số Gielis n2=n3 của nhuỵ
    ("mat", 0.0, 2.0, "i"),  # Vật liệu lớp đệm: 0 = Al2O3, 1 = SiO2, 2 = Si
]
# Danh sách tên 13 gen theo đúng thứ tự cột trong nhiễm sắc thể
NAMES: list[str] = [g[0] for g in GENES]
# Mảng NumPy chứa cận dưới (LO) và cận trên (HI) của cả 13 gen
LO = np.array([g[1] for g in GENES])
HI = np.array([g[2] for g in GENES])
# Mặt nạ boolean đánh dấu vị trí các gen nguyên/phân loại
INT = np.array([g[3] == "i" for g in GENES])
N_GENES = len(GENES)
# Bảng ánh xạ chỉ số nguyên -> bậc đối xứng quay thực tế (đảm bảo đối xứng C4v)
M_O: tuple[int, ...] = (0, 4, 8, 12)
M_I: tuple[int, ...] = (0, 4, 8)
MATERIALS: tuple[str, ...] = ("Al2O3", "SiO2", "Si")

Design = dict[str, Any]


def idx(name: str) -> int:
    """Trả về vị trí chỉ số (0..12) của gen ``name`` trong vector nhiễm sắc thể."""
    return NAMES.index(name)


def decode(x: np.ndarray) -> Design:
    """Chuyển vector nhiễm sắc thể ``x`` thành dict tham số vật lý để mô phỏng."""
    # zip(..., strict=True): ghép đôi tên và giá trị, báo lỗi ngay nếu lệch độ dài
    d: Design = {k: float(v) for k, v in zip(NAMES, x, strict=True)}
    for k in ("m_o", "m_i", "mat"):
        # round() rồi int() để chuyển giá trị thực sang chỉ số nguyên gần nhất
        d[k] = int(round(d[k]))
    # Tra bảng bậc đối xứng thực tế từ chỉ số nguyên
    d["m_o"], d["m_i"] = M_O[d["m_o"]], M_I[d["m_i"]]
    return d


def encode(d: Design) -> np.ndarray:
    """Hàm ngược của :func:`decode` (dùng khi nạp lại thiết kế đã lưu từ JSON)."""
    x = np.array([float(d[k]) for k in NAMES])
    x[idx("m_o")] = M_O.index(int(d["m_o"]))
    x[idx("m_i")] = M_I.index(int(d["m_i"]))
    return x


def repair(x: np.ndarray, geo: GeometryConfig) -> np.ndarray:
    """Sửa chữa Lamarck: cắt về miền [LO, HI], làm tròn gen nguyên, ép giới hạn hình học."""
    # np.clip(): cắt mọi phần tử của mảng về đoạn [LO, HI]
    x = np.clip(np.asarray(x, float), LO, HI)
    # np.round(): làm tròn các gen nguyên tại vị trí mặt nạ INT
    x[INT] = np.round(x[INT])
    P, R_o, R_i = x[idx("P")], x[idx("R_o")], x[idx("R_i")]
    # Đảm bảo tràng hoa không vượt quá (P - g_min)/2 để giữ khe hở giữa các ô lân cận
    x[idx("R_o")] = min(R_o, (P - geo.g_min) / 2)
    # Nếu bán kính nhuỵ nhỏ hơn ngưỡng 50 nm -> đặt về 0 (loại bỏ nhuỵ)
    if R_i < geo.R_i_min:
        x[idx("R_i")] = 0.0
    return x


def latin_hypercube(rng: np.random.Generator, n: int) -> np.ndarray:
    """Lấy mẫu siêu khối Latin (LHS) gồm ``n`` cá thể trải đều trên từng trục gen."""
    if n <= 0:
        return np.empty((0, N_GENES))
    # np.tile(np.arange(n), (N_GENES, 1)): lặp dãy 0..n-1 cho 13 hàng (mỗi hàng 1 gen)
    # rng.permuted(..., axis=1): hoán vị ngẫu nhiên từng hàng để mỗi gen chia đều n tầng
    strata = rng.permuted(np.tile(np.arange(n), (N_GENES, 1)), axis=1).T
    # rng.random(): lấy lệch ngẫu nhiên trong [0, 1) bên trong mỗi tầng
    u = (strata + rng.random((n, N_GENES))) / n
    # Quy đổi từ [0, 1] sang miền thực [LO, HI]
    return LO + u * (HI - LO)


def literature_seeds() -> list[np.ndarray]:
    """4 cá thể hạt giống quy đổi từ các công bố MPA hai dải gần đây (Bảng 1, Hình 3).

    Lưu ý: hạt giống S1 dùng n1 = n2 = 10 (miếng vuông) theo tài liệu; hàm ``repair``
    sẽ cắt n1 về cận trên 6 (vẫn tạo hình vuông bo góc).
    """
    seeds = [  # P, t_d, t_m, R_o, m_o, n1_o, n2_o, w_r, R_i, m_i, n1_i, n2_i, mat
        [2150, 60, 80, 660, 1, 10, 10, 1050, 0, 0, 2, 2, 0],  # S1: miếng vuông + SPP mạng
        [1600, 80, 80, 520, 0, 2, 2, 1050, 0, 0, 2, 2, 0],  # S2: đĩa tròn MIM
        [1800, 70, 80, 800, 1, 0.6, 0.8, 1050, 0, 0, 2, 2, 0],  # S3: sao 4 cánh (chữ thập)
        [2000, 60, 80, 900, 2, 2, 4, 250, 270, 0, 2, 2, 0],  # S4: tràng hoa + nhuỵ
    ]
    return [np.array(s, float) for s in seeds]
