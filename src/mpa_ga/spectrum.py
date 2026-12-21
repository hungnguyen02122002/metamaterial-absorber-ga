"""Lưới bước sóng, trích xuất đặc trưng phổ (17), hàm thích nghi (18)–(19) và ngưỡng Bảng 4."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import TargetConfig, ThresholdConfig

# Tốc độ ánh sáng trong chân không c0 [m/s]
C0 = 299_792_458.0


def wavelength_grid(tc: TargetConfig) -> np.ndarray:
    """Sinh lưới bước sóng không đều [µm] hoàn toàn theo tham số trong ``TargetConfig``."""
    segs = []
    for lt in tc.targets:
        # Vùng siêu mịn quanh đỉnh và vùng trung bình quanh sườn
        segs.append(
            np.arange(lt * (1 - tc.fine_rel), lt * (1 + tc.fine_rel), lt * tc.fine_step_rel)
        )
        segs.append(np.arange(lt * (1 - tc.mid_rel), lt * (1 + tc.mid_rel), lt * tc.mid_step_rel))
    # Nền toàn dải [lam_min, lam_max] với bước lam_step
    segs.append(np.arange(tc.lam_min, tc.lam_max + 1e-9, tc.lam_step))
    # Nối các đoạn, làm tròn 4 chữ số thập phân, bỏ trùng và sắp tăng
    lam = np.unique(np.round(np.concatenate(segs), 4))
    if tc.clip_grid:
        # Cắt gọn mọi điểm lưới nằm trong [lam_min, lam_max] và đảm bảo giữ các mục tiêu hợp lệ
        lam = lam[(lam >= tc.lam_min - 1e-9) & (lam <= tc.lam_max + 1e-9)]
    if tc.grid_stride > 1:
        # Khi test nhanh (grid_stride > 1): lấy thưa nhưng luôn giữ lại đúng các bước sóng mục tiêu
        keep = [lt for lt in tc.targets if not tc.clip_grid or tc.lam_min <= lt <= tc.lam_max]
        lam = np.unique(np.concatenate([lam[:: tc.grid_stride], np.asarray(keep, float)]))
    return lam


def band_metrics(lam: np.ndarray, A: np.ndarray, lt: float, win_rel: float) -> dict[str, float]:
    """Trích xuất vị trí đỉnh, A(λ_k), FWHM và Q trong cửa sổ W_k theo công thức (17)."""
    if not (np.all(np.isfinite(lam)) and np.all(np.isfinite(A))):
        raise ValueError("non-finite spectrum values (NaN/inf)")
    # Lọc các điểm nằm trong cửa sổ tìm kiếm W_k = [lt*(1 - win_rel), lt*(1 + win_rel)]
    sel = (lam >= lt * (1 - win_rel)) & (lam <= lt * (1 + win_rel))
    l, a = lam[sel], A[sel]
    # np.interp(): nội suy tuyến tính để lấy độ hấp thụ tại đúng bước sóng mục tiêu lt
    a_t = float(np.interp(lt, lam, A))
    if l.size < 2:
        # Bảo vệ khi cửa sổ không đủ điểm: gán độ rộng tối đa (2 * win_rel * lt)
        fw = 2 * win_rel * lt
        return dict(A_t=a_t, A_pk=a_t, l_pk=lt, fwhm=fw, Q=lt / fw, detune=0.0)
    # np.argmax(): tìm chỉ số của cực đại đỉnh hấp thụ trong cửa sổ
    i = int(np.argmax(a))
    a_pk, l_pk = float(a[i]), float(l[i])
    if a_pk <= 0.0:
        # Phổ âm hoặc bằng 0 trong toàn cửa sổ -> phạt FWHM tối đa, tránh chia 0 / sai dấu
        fw = 2 * win_rel * lt
        return dict(
            A_t=a_t, A_pk=a_pk, l_pk=l_pk, fwhm=fw, Q=l_pk / fw, detune=float(abs(l_pk - lt))
        )
    # Mức nửa cực đại để tính độ rộng phổ FWHM
    half = a_pk / 2.0

    def cross(j_range: range) -> float | None:
        """Tìm giao điểm với đường A = half bằng nội suy tuyến tính từ đỉnh đi về hai phía."""
        for j in j_range:
            if a[j] < half:
                k = j + 1 if j_range.step == -1 else j - 1
                denom = a[k] - a[j]
                if denom == 0.0:
                    continue
                return float(l[j] + (half - a[j]) * (l[k] - l[j]) / denom)
        return None

    # Tìm điểm cắt nửa cực đại bên trái (lo) và bên phải (hi) của đỉnh
    lo = cross(range(i, -1, -1))
    hi = cross(range(i, len(a)))
    # Nếu không tìm thấy điểm nửa cực đại trong cửa sổ -> phạt bằng FWHM = 0.16 * λ_k
    fwhm = (hi - lo) if (lo is not None and hi is not None and hi > lo) else 2 * win_rel * lt
    fwhm = max(float(fwhm), 1e-9)
    return dict(
        A_t=a_t,
        A_pk=a_pk,
        l_pk=l_pk,
        fwhm=fwhm,
        Q=float(l_pk / fwhm),
        detune=float(abs(l_pk - lt)),
    )


def off_band_mask(lam: np.ndarray, tc: TargetConfig) -> np.ndarray:
    """Trả về mặt nạ boolean xác định vùng ngoài dải Ω_off theo công thức (19)."""
    # np.ones_like(..., bool): tạo mảng toàn True cùng kích thước với lam
    off = np.ones_like(lam, bool)
    for lt, Qr in zip(tc.targets, tc.Q_ref, strict=True):
        # Loại bỏ vùng lân cận ±off_band_q_mult*λ_k/Q_ref quanh mỗi bước sóng mục tiêu
        off &= np.abs(lam - lt) > tc.off_band_q_mult * lt / Qr
    return off


@dataclass
class FitnessResult:
    """Kết quả tính hàm thích nghi gồm tổng điểm F, chỉ số các dải và hấp thụ ngoài dải."""

    F: float
    mets: list[dict[str, float]]
    A_off: float


def fitness(lam: np.ndarray, A: np.ndarray, tc: TargetConfig) -> FitnessResult:
    """Tính F(x) = (∏ f_k)^(1/N) - α * mean(A_off) với f_k = A_k * (1 - exp(-Q_k / Q_ref,k))."""
    if not tc.targets:
        raise ValueError("target.targets must contain at least one target wavelength")
    mets, f = [], []
    for lt, Qr in zip(tc.targets, tc.Q_ref, strict=True):
        m = band_metrics(lam, A, lt, tc.win_rel)
        mets.append(m)
        # Thừa số 1 - exp(-Q/Q_ref) bão hoà dần, tránh GA hy sinh A để ép Q quá cao
        f.append(m["A_t"] * (1 - math.exp(-m["Q"] / Qr)))
    off = off_band_mask(lam, tc)
    A_off = float(A[off].mean()) if off.any() else 0.0
    # Trung bình nhân N dải (khi N=1 trở về đúng f_0; khi N=2 là sqrt(f1 * f2))
    geom_mean = math.prod(max(fk, 0.0) for fk in f) ** (1.0 / len(f))
    F = geom_mean - tc.alpha_off * A_off
    return FitnessResult(F=F, mets=mets, A_off=A_off)


def meets_thresholds(
    result: dict[str, Any], tc: TargetConfig, th: ThresholdConfig
) -> tuple[bool, list[str]]:
    """Kiểm tra các tiêu chí cột 'Ngưỡng' của Bảng 4 tính được từ phổ một cá thể.

    Trả về ``(đạt_hay_không, danh_sách_tiêu_chí_chưa_đạt)``. Độ bền góc tới và dung sai
    chế tạo được kiểm tra riêng ở lệnh ``mpa-ga verify``.
    """
    if not result.get("ok"):
        return False, ["infeasible or failed"]
    failed: list[str] = []
    for k, (lt, m) in enumerate(zip(tc.targets, result["mets"], strict=True), start=1):
        if m["A_t"] < th.A_min:
            failed.append(f"A(lambda{k})={m['A_t']:.3f} < {th.A_min}")
        if m["detune"] / lt > th.detune_rel_max:
            failed.append(f"detune{k}={m['detune'] / lt:.2%} > {th.detune_rel_max:.0%}")
        if m["Q"] < th.Q_min:
            failed.append(f"Q{k}={m['Q']:.1f} < {th.Q_min}")
    if result["A_off"] > th.A_off_max:
        failed.append(f"A_off={result['A_off']:.3f} > {th.A_off_max}")
    if th.check_balance and result.get("balance", 0.0) > th.balance_max:
        failed.append(f"balance={result['balance']:.3f} > {th.balance_max}")
    return not failed, failed
