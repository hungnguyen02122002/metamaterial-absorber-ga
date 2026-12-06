"""Định nghĩa nhiễm sắc thể 13 gen (Bảng 3), giải mã/mã hoá, sửa chữa Lamarck và khởi tạo."""

from __future__ import annotations

from typing import Any

import numpy as np

from .config import GenesConfig, GeometryConfig

# Danh sách tên và loại 13 gen cố định theo cấu trúc hình học Gielis ('r' thực, 'i' nguyên)
_GENE_SCHEMA: list[tuple[str, str]] = [
    ("P", "r"),  # Chu kỳ ô đơn vị [nm]
    ("t_d", "r"),  # Bề dày lớp đệm điện môi [nm]
    ("t_m", "r"),  # Bề dày kim loại cộng hưởng phía trên [nm]
    ("R_o", "r"),  # Bán kính cực đại tràng hoa [nm]
    ("m_o", "i"),  # Chỉ số bậc đối xứng tràng hoa -> m_o_values
    ("n1_o", "r"),  # Tham số Gielis n1 của tràng hoa (độ nhọn cánh)
    ("n2_o", "r"),  # Tham số Gielis n2=n3 của tràng hoa (độ phồng cánh)
    ("w_r", "r"),  # Bề rộng dải tràng hoa [nm] (lớn -> cấu trúc đặc)
    ("R_i", "r"),  # Bán kính cực đại nhuỵ [nm] (< R_i_min -> không có nhuỵ)
    ("m_i", "i"),  # Chỉ số bậc đối xứng nhuỵ -> m_i_values
    ("n1_i", "r"),  # Tham số Gielis n1 của nhuỵ
    ("n2_i", "r"),  # Tham số Gielis n2=n3 của nhuỵ
    ("mat", "i"),  # Vật liệu lớp đệm -> materials
]
# Danh sách tên 13 gen theo đúng thứ tự cột trong nhiễm sắc thể
NAMES: list[str] = [g[0] for g in _GENE_SCHEMA]
# Mặt nạ boolean đánh dấu vị trí các gen nguyên/phân loại
INT = np.array([g[1] == "i" for g in _GENE_SCHEMA])
N_GENES = len(_GENE_SCHEMA)

Design = dict[str, Any]


def gene_bounds(gc: GenesConfig | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Trả về cặp mảng ``(LO, HI)`` từ ``GenesConfig`` (không hardcode cận tìm kiếm)."""
    gc = gc or GenesConfig()
    bounds: dict[str, tuple[float, float]] = {
        "P": gc.P,
        "t_d": gc.t_d,
        "t_m": gc.t_m,
        "R_o": gc.R_o,
        "m_o": (0.0, float(len(gc.m_o_values) - 1)),
        "n1_o": gc.n1_o,
        "n2_o": gc.n2_o,
        "w_r": gc.w_r,
        "R_i": gc.R_i,
        "m_i": (0.0, float(len(gc.m_i_values) - 1)),
        "n1_i": gc.n1_i,
        "n2_i": gc.n2_i,
        "mat": (0.0, float(len(gc.materials) - 1)),
    }
    lo = np.array([bounds[name][0] for name in NAMES], float)
    hi = np.array([bounds[name][1] for name in NAMES], float)
    return lo, hi


# Giá trị mặc định ở cấp module (giữ tương thích ngược cho mã ngoài/test)
_DEFAULT_GC = GenesConfig()
LO, HI = gene_bounds(_DEFAULT_GC)
M_O: tuple[int, ...] = _DEFAULT_GC.m_o_values
M_I: tuple[int, ...] = _DEFAULT_GC.m_i_values
MATERIALS: tuple[str, ...] = _DEFAULT_GC.materials


def idx(name: str) -> int:
    """Trả về vị trí chỉ số (0..12) của gen ``name`` trong vector nhiễm sắc thể."""
    return NAMES.index(name)


def decode(x: np.ndarray, gc: GenesConfig | None = None) -> Design:
    """Chuyển vector nhiễm sắc thể ``x`` thành dict tham số vật lý để mô phỏng."""
    gc = gc or _DEFAULT_GC
    # zip(..., strict=True): ghép đôi tên và giá trị, báo lỗi ngay nếu lệch độ dài
    d: Design = {k: float(v) for k, v in zip(NAMES, x, strict=True)}
    for k in ("m_o", "m_i", "mat"):
        # round() rồi int() để chuyển giá trị thực sang chỉ số nguyên gần nhất
        d[k] = int(round(d[k]))
    # Tra bảng bậc đối xứng thực tế từ chỉ số nguyên trong GenesConfig
    d["m_o"] = gc.m_o_values[d["m_o"]]
    d["m_i"] = gc.m_i_values[d["m_i"]]
    return d


def encode(d: Design, gc: GenesConfig | None = None) -> np.ndarray:
    """Hàm ngược của :func:`decode` (dùng khi nạp lại thiết kế đã lưu từ JSON)."""
    gc = gc or _DEFAULT_GC
    x = np.array([float(d[k]) for k in NAMES])
    x[idx("m_o")] = gc.m_o_values.index(int(d["m_o"]))
    x[idx("m_i")] = gc.m_i_values.index(int(d["m_i"]))
    return x


def repair(x: np.ndarray, geo: GeometryConfig, gc: GenesConfig | None = None) -> np.ndarray:
    """Sửa chữa Lamarck: cắt về miền [LO, HI], làm tròn gen nguyên, ép giới hạn hình học."""
    lo, hi = gene_bounds(gc) if gc is not None else (LO, HI)
    # np.clip(): cắt mọi phần tử của mảng về đoạn [lo, hi]
    x = np.clip(np.asarray(x, float), lo, hi)
    # np.round(): làm tròn các gen nguyên tại vị trí mặt nạ INT
    x[INT] = np.round(x[INT])
    P, R_o, R_i = x[idx("P")], x[idx("R_o")], x[idx("R_i")]
    # Đảm bảo tràng hoa không vượt quá (P - g_min)/2 để giữ khe hở giữa các ô lân cận
    x[idx("R_o")] = min(R_o, (P - geo.g_min) / 2)
    # Nếu bán kính nhuỵ nhỏ hơn ngưỡng R_i_min -> đặt về 0 (loại bỏ nhuỵ)
    if R_i < geo.R_i_min:
        x[idx("R_i")] = 0.0
    return x


def latin_hypercube(rng: np.random.Generator, n: int, gc: GenesConfig | None = None) -> np.ndarray:
    """Lấy mẫu siêu khối Latin (LHS) gồm ``n`` cá thể trải đều trên từng trục gen."""
    if n <= 0:
        return np.empty((0, N_GENES))
    lo, hi = gene_bounds(gc) if gc is not None else (LO, HI)
    # np.tile(np.arange(n), (N_GENES, 1)): lặp dãy 0..n-1 cho 13 hàng (mỗi hàng 1 gen)
    # rng.permuted(..., axis=1): hoán vị ngẫu nhiên từng hàng để mỗi gen chia đều n tầng
    strata = rng.permuted(np.tile(np.arange(n), (N_GENES, 1)), axis=1).T
    # rng.random(): lấy lệch ngẫu nhiên trong [0, 1) bên trong mỗi tầng
    u = (strata + rng.random((n, N_GENES))) / n
    # Quy đổi từ [0, 1] sang miền thực [lo, hi]
    return lo + u * (hi - lo)


def literature_seeds(gc: GenesConfig | None = None) -> list[np.ndarray]:
    """Trả về danh sách cá thể hạt giống khởi tạo thế hệ 0 từ ``GenesConfig.seeds``."""
    gc = gc or _DEFAULT_GC
    return [np.array(s, float) for s in gc.seeds]
