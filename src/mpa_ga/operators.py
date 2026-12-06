"""Các toán tử di truyền cho GA mã hoá thực (Mục 7.1)."""

from __future__ import annotations

import numpy as np

from .genes import HI, LO


def tournament(rng: np.random.Generator, fit: np.ndarray, k: int) -> int:
    """Chọn lọc giải đấu: bốc ngẫu nhiên ``k`` cá thể (không hoàn lại) và lấy cá thể tốt nhất."""
    # rng.choice(..., replace=False): chọn k chỉ số khác nhau ngẫu nhiên
    cand = rng.choice(len(fit), k, replace=False)
    # np.argmax(): lấy vị trí cá thể tốt nhất trong k ứng viên
    return int(cand[np.argmax(fit[cand])])


def sbx(
    rng: np.random.Generator, p1: np.ndarray, p2: np.ndarray, eta: float
) -> tuple[np.ndarray, np.ndarray]:
    """Lai ghép nhị phân mô phỏng (SBX), công thức (20), kèm trao đổi gen đồng đều."""
    # Sinh vector số ngẫu nhiên u ~ U(0, 1) độc lập cho từng gen
    u = rng.random(len(p1))
    # np.where(): tính hệ số giãn nở beta theo công thức (20) dựa vào điều kiện u <= 0.5
    beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta + 1)), (1 / (2 * (1 - u))) ** (1 / (eta + 1)))
    # Tạo 2 cá thể con c1, c2 đối xứng quanh cha mẹ p1, p2
    c1 = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2)
    c2 = 0.5 * ((1 - beta) * p1 + (1 + beta) * p2)
    # Hoán đổi từng gen giữa c1 và c2 với xác suất 0.5 để tăng đa dạng tổ hợp
    swap = rng.random(len(p1)) < 0.5
    c1[swap], c2[swap] = c2[swap].copy(), c1[swap].copy()
    return c1, c2


def poly_mutation(
    rng: np.random.Generator,
    x: np.ndarray,
    eta: float,
    pm: float,
    lo: np.ndarray | None = None,
    hi: np.ndarray | None = None,
) -> np.ndarray:
    """Đột biến đa thức, công thức (21), tác động lên từng gen với xác suất ``pm``."""
    lo_arr = LO if lo is None else lo
    hi_arr = HI if hi is None else hi
    # Tạo bản sao x để không làm thay đổi cá thể gốc
    y = x.copy()
    # np.where(rng.random(len(x)) < pm)[0]: lấy chỉ số các gen được chọn để đột biến
    for j in np.where(rng.random(len(x)) < pm)[0]:
        u = rng.random()
        if u < 0.5:
            delta = (2 * u) ** (1 / (eta + 1)) - 1
        else:
            delta = 1 - (2 * (1 - u)) ** (1 / (eta + 1))
        # Dịch chuyển giá trị gen theo biên độ (hi - lo) của đúng gen đó
        y[j] += delta * (hi_arr[j] - lo_arr[j])
    return y
