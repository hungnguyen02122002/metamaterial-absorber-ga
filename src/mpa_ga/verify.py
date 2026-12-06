"""Kiểm chứng sau tối ưu (Mục 9, Bảng 6).

Tự động thực hiện:
  * Khớp hàm CMT công thức (9) quanh mỗi đỉnh -> rút ra gamma_r, gamma_a, Q;
  * Mô phỏng Monte Carlo dung sai chế tạo (±10 nm cho R_o, w_r, R_i; ±5 % cho t_d;
    s_gamma trong [1, 3]).
Hội tụ lưới, quét góc/phân cực và bản đồ trường cần thêm bước trong COMSOL GUI
và được liệt kê vào báo cáo dưới dạng các bước kiểm tra thủ công.
"""

from __future__ import annotations

import json
import logging
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

# scipy.optimize.curve_fit: khớp bình phương tối thiểu phi tuyến đường Lorentzian CMT
from scipy.optimize import curve_fit

from .cache import is_failed_result
from .config import Config
from .evaluation import init_worker, worker_evaluate
from .genes import gene_bounds, idx
from .io import _default
from .spectrum import band_metrics, meets_thresholds

log = logging.getLogger(__name__)

# Danh sách các bước kiểm chứng thủ công trong COMSOL GUI theo Bảng 6
MANUAL_CHECKS = [
    "Mesh convergence: halve hmax twice; delta lambda_pk < 2 nm, delta A < 0.005",
    "Energy balance: compare A_Q with 1 - R for lambda > P (balance in result)",
    "Angle/polarisation: theta = 0-60 deg, TE and TM; A(lambda_k, theta <= 30 deg) >= 0.80",
    "Field maps |H| and Qh at both peaks: MP (field in spacer) or SPP (field at air surface)",
]


def _cmt(w: np.ndarray, w0: float, gr: float, ga: float) -> np.ndarray:
    """Biểu thức phổ hấp thụ lý thuyết mode ghép (CMT) công thức (9)."""
    return 4 * gr * ga / ((w - w0) ** 2 + (gr + ga) ** 2)


def cmt_fit(lam: np.ndarray, A: np.ndarray, lt: float, win_rel: float) -> dict[str, Any]:
    """Khớp công thức (9) theo tần số góc (đơn vị 2π/µm) trong cửa sổ quanh ``lt``.

    Công thức (9) đối xứng theo gamma_r <-> gamma_a nên chỉ từ phổ biên độ không phân biệt
    được ghép thiếu hay ghép quá; tỉ số trả về là min/max (<= 1).
    """
    sel = (lam >= lt * (1 - win_rel)) & (lam <= lt * (1 + win_rel))
    # Chuyển bước sóng sang tần số không gian góc w = 2π/λ
    w, a = 2 * np.pi / lam[sel], A[sel]
    m = band_metrics(lam, A, lt, win_rel)
    w0 = 2 * np.pi / m["l_pk"]
    # Ước lượng điểm khởi đầu p0 cho curve_fit từ đỉnh A_pk và Q đo được
    g_tot = 0.5 * w0 / max(m["Q"], 1e-3)  # FWHM theo omega = 2 * (gr + ga)
    a_max = min(max(m["A_pk"], 1e-3), 0.999)
    rho = (1 - math.sqrt(1 - a_max)) / (1 + math.sqrt(1 - a_max))
    p0 = [w0, g_tot * rho / (1 + rho), g_tot / (1 + rho)]
    try:
        # curve_fit(): tối ưu tìm (w0f, gr, ga) trong miền ràng buộc bounds
        (w0f, gr, ga), _ = curve_fit(
            _cmt,
            w,
            a,
            p0=p0,
            bounds=([w.min(), 1e-6, 1e-6], [w.max(), np.inf, np.inf]),
            maxfev=20000,
        )
    except (RuntimeError, ValueError) as e:
        return dict(ok=False, error=str(e))
    ratio = min(gr, ga) / max(gr, ga)
    return dict(
        ok=True,
        lam0=float(2 * np.pi / w0f),
        gamma_1=float(gr),
        gamma_2=float(ga),
        ratio=float(ratio),
        Q=float(w0f / (2 * (gr + ga))),
        A_max=float(4 * gr * ga / (gr + ga) ** 2),
    )


def _perturb(rng: np.random.Generator, x: np.ndarray, cfg: Config) -> np.ndarray:
    """Tạo một mẫu nhiễu chế tạo ngẫu nhiên quanh thiết kế danh định ``x``."""
    v = cfg.verify
    xp = x.copy()
    # Cộng nhiễu đều ±tol_nm (±10 nm) cho bán kính tràng hoa, bề rộng và bán kính nhuỵ
    for name in ("R_o", "w_r", "R_i"):
        if name == "R_i" and x[idx(name)] == 0.0:
            continue  # giữ nguyên 0 nếu thiết kế không có nhuỵ
        xp[idx(name)] += rng.uniform(-v.tol_nm, v.tol_nm)
    # Nhân nhiễu tương đối ±td_rel (±5 %) cho bề dày lớp đệm t_d
    xp[idx("t_d")] *= 1 + rng.uniform(-v.td_rel, v.td_rel)
    # Cắt về biên theo cấu hình gen nhưng không chạy sửa chữa hình học để giữ sai số thực tế
    lo, hi = gene_bounds(cfg.genes)
    return np.clip(xp, lo, hi)


def _load_mc_checkpoint(path: Path | None) -> dict[int, dict[str, Any]]:
    """Nạp các mẫu Monte Carlo đã hoàn thành từ file checkpoint JSONL (bỏ qua dòng lỗi)."""
    cached: dict[int, dict[str, Any]] = {}
    if path is None or not path.is_file():
        return cached
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            res = rec.get("result", {})
            if is_failed_result(res):
                continue
            cached[int(rec["k"])] = res
    if cached:
        log.info("loaded %d cached Monte Carlo samples from %s", len(cached), path)
    return cached


def _append_mc_checkpoint(path: Path | None, k: int, result: dict[str, Any]) -> None:
    """Ghi nối tiếp 1 mẫu Monte Carlo hợp lệ xuống đĩa để chạy tiếp được khi bị ngắt."""
    if path is None or is_failed_result(result):
        return
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"k": k, "result": result}, default=_default) + "\n")
        fh.flush()


def verify(
    x: np.ndarray,
    nominal: dict[str, Any],
    cfg: Config,
    checkpoint: Path | None = None,
) -> dict[str, Any]:
    """Chạy khớp CMT trên phổ danh định và khảo sát dung sai Monte Carlo."""
    tc, v = cfg.target, cfg.verify
    report: dict[str, Any] = {"manual_checks": MANUAL_CHECKS}

    # --- 1. Khớp CMT quanh hai đỉnh -----------------------------------------
    spec = nominal.get("spectrum")
    if spec:
        lam, A = np.asarray(spec["lam"]), np.asarray(spec["A_Q"])
        fits = []
        for lt in tc.targets:
            f = cmt_fit(lam, A, lt, tc.win_rel)
            if f.get("ok"):
                f["passed"] = v.cmt_ratio[0] <= f["ratio"] <= v.cmt_ratio[1]
            fits.append(f)
        report["cmt"] = fits

    # --- 2. Khảo sát dung sai Monte Carlo -----------------------------------
    rng = np.random.default_rng(cfg.run.seed + 1000)
    samples = [_perturb(rng, np.asarray(x, float), cfg) for _ in range(v.mc_samples)]
    # Sinh ngẫu nhiên hệ số tăng tổn hao s_gamma trong [1.0, 3.0] cho từng mẫu
    extras = [{"gam_scale": float(rng.uniform(*v.gam_scale))} for _ in range(v.mc_samples)]
    fwhm0 = [m["fwhm"] for m in nominal["mets"]]
    lpk0 = [m["l_pk"] for m in nominal["mets"]]

    # Nạp lại các mẫu MC đã hoàn thành (nếu chạy lại sau khi bị gián đoạn)
    results = _load_mc_checkpoint(checkpoint)
    todo_idx = [k for k in range(v.mc_samples) if k not in results]
    if todo_idx:
        todo_x = [samples[k] for k in todo_idx]
        todo_ext = [extras[k] for k in todo_idx]
        if cfg.run.workers <= 1:
            # Khi workers <= 1: chạy trực tiếp trong tiến trình chính để ghi log vào verify.log
            init_worker(cfg)
            for k, r in zip(todo_idx, map(worker_evaluate, todo_x, todo_ext), strict=True):
                results[k] = r
                _append_mc_checkpoint(checkpoint, k, r)
        else:
            with ProcessPoolExecutor(
                cfg.run.workers, initializer=init_worker, initargs=(cfg,)
            ) as ex:
                for k, r in zip(todo_idx, ex.map(worker_evaluate, todo_x, todo_ext), strict=True):
                    results[k] = r
                    _append_mc_checkpoint(checkpoint, k, r)

    rows, n_pass = [], 0
    for k in range(v.mc_samples):
        xp, ext, r = samples[k], extras[k], results[k]
        ok_th, failed = meets_thresholds(r, tc, cfg.threshold)
        # Tính độ dịch đỉnh |δλ_pk| so với thiết kế danh định
        shifts = (
            [abs(m["l_pk"] - l0) for m, l0 in zip(r["mets"], lpk0, strict=True)]
            if r.get("ok")
            else [math.inf] * len(tc.targets)
        )
        # Tiêu chí Bảng 4: độ dịch đỉnh không vượt quá FWHM danh định Δλ_k
        ok_shift = all(s <= fw for s, fw in zip(shifts, fwhm0, strict=True))
        passed = ok_th and ok_shift
        n_pass += passed
        rows.append(
            dict(
                x=xp.tolist(),
                gam_scale=ext["gam_scale"],
                F=r["F"],
                shifts_um=shifts,
                passed=passed,
                failed=failed,
            )
        )
        log.info("MC %2d/%d  F = %.4f  passed = %s", k + 1, v.mc_samples, r["F"], passed)
    frac = n_pass / max(v.mc_samples, 1)
    report["monte_carlo"] = dict(
        n=v.mc_samples, pass_fraction=frac, passed=frac >= v.pass_frac, samples=rows
    )
    log.info(
        "Monte Carlo pass fraction = %.0f %% (required %.0f %%)",
        100 * frac,
        100 * v.pass_frac,
    )
    return report
