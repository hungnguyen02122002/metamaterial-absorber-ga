"""Tinh chỉnh cục bộ kiểu memetic: Nelder–Mead trên các gen thực, giữ nguyên gen nguyên."""

from __future__ import annotations

import contextlib
import logging
import shutil
from pathlib import Path
from typing import Any

import numpy as np

# scipy.optimize.minimize: bộ tối ưu không cần đạo hàm Nelder–Mead
from scipy.optimize import minimize

from .cache import EvalCache
from .config import Config
from .evaluation import evaluate_design, get_active_evaluator
from .genes import INT, decode, gene_bounds, repair
from .plotting import format_score_tag, normalize_save_mode, save_individual_artifacts
from .spectrum import meets_thresholds, wavelength_grid

log = logging.getLogger(__name__)


def refine(
    x0: np.ndarray,
    cfg: Config,
    cache: EvalCache | None = None,
    run_dir: Path | None = None,
) -> dict[str, Any]:
    """Tinh chỉnh cá thể ``x0`` với tối đa ``cfg.refine.max_eval`` lần đánh giá.

    Dùng lại phiên COMSOL đang mở (nếu có) và ``cache`` của GA để không giải lại các điểm
    đã mô phỏng. Các gen thực được tối ưu trong toạ độ chuẩn hoá u = (x - LO)/(HI - LO).
    """
    evaluator = get_active_evaluator(cfg)
    lam = wavelength_grid(cfg.target)
    # Mặt nạ chọn các gen số thực có miền biến thiên (loại gen nguyên và gen cố định lo == hi)
    lo, hi = gene_bounds(cfg.genes)
    real = (~INT) & (hi > lo)
    span = hi[real] - lo[real]
    x0 = repair(np.asarray(x0, float), cfg.geometry, cfg.genes)
    if cache is None:
        cache = EvalCache(None, cfg.ga.cache_round)
    save_plots = normalize_save_mode(cfg.run.save_plots, "run.save_plots")
    save_mph = normalize_save_mode(cfg.run.save_mph, "run.save_mph")
    mph_tmp_dir = (run_dir / ".tmp_mph") if (run_dir is not None and save_mph != "none") else None
    best_F = max((float(cache[k]["F"]) for k in cache if cache[k].get("ok")), default=-np.inf)
    tried: list[tuple[float, ...]] = []
    local_res: dict[tuple[float, ...], dict[str, Any]] = {}
    trace: list[float] = []

    def to_x(u: np.ndarray) -> np.ndarray:
        """Quy đổi từ toạ độ chuẩn hoá u ∈ [0, 1] về nhiễm sắc thể thực và sửa chữa."""
        x = x0.copy()
        x[real] = lo[real] + np.clip(u, 0.0, 1.0) * span
        return repair(x, cfg.geometry, cfg.genes)

    def objective(u: np.ndarray) -> float:
        """Hàm mục tiêu cần cực tiểu hoá (-F) cho Nelder-Mead, dùng chung cache với GA."""
        nonlocal best_F
        x = to_x(u)
        key = cache.key(x)
        tried.append(key)
        if key in cache:
            r = cache[key]
        else:
            r = (
                evaluate_design(np.array(key), evaluator, cfg, lam, mph_tmp_dir=mph_tmp_dir)
                if mph_tmp_dir is not None
                else evaluate_design(np.array(key), evaluator, cfg, lam)
            )
            mph_raw = r.pop("_mph_tmp", None)
            mph_tmp = Path(mph_raw) if mph_raw else None
            cache[key] = r  # EvalCache tự bỏ qua nếu là F_FAILED (-0.5)
            trace.append(r["F"])
            step_idx = len(trace)
            log.info("refine eval %2d  F = %.4f", step_idx, r["F"])
            try:
                if run_dir is not None and r.get("ok"):
                    score = float(r["F"])
                    is_new_best = score > best_F
                    if is_new_best:
                        best_F = score
                    mph_for_best = mph_tmp
                    if save_plots == "all" or save_mph == "all":
                        step_dir = (
                            run_dir / "refine" / f"buoc_{step_idx:02d}_{format_score_tag(score)}"
                        )
                        saved = save_individual_artifacts(
                            step_dir,
                            np.array(key),
                            r,
                            cfg,
                            save_plots=(save_plots == "all"),
                            mph_src=(mph_tmp if save_mph == "all" else None),
                            copy_mph=True,
                            label=f"Tinh chinh - Buoc {step_idx:02d}",
                        )
                        if saved is not None:
                            mph_for_best = saved
                    if is_new_best and (save_plots != "none" or save_mph != "none"):
                        save_individual_artifacts(
                            run_dir / "best",
                            np.array(key),
                            r,
                            cfg,
                            save_plots=(save_plots != "none"),
                            mph_src=(mph_for_best if save_mph != "none" else None),
                            copy_mph=True,
                            label=f"Best (Tinh chinh - Buoc {step_idx:02d})",
                        )
                        log.info("NEW BEST (refine) F = %+.4f -> updated best/", score)
            finally:
                if mph_tmp is not None and mph_tmp.exists():
                    # COMSOL trên Windows giữ file lock trên file vừa save() -> bỏ qua OSError
                    with contextlib.suppress(OSError):
                        mph_tmp.unlink(missing_ok=True)
        local_res[key] = r
        return -r["F"]

    # Đưa x0 về toạ độ chuẩn hoá u0 ∈ [0, 1]^10
    u0 = (x0[real] - lo[real]) / span
    # Tạo simplex khởi tạo: mỗi chiều tiến +init_step (hoặc lùi -init_step nếu chạm biên 1.0)
    step = np.where(u0 + cfg.refine.init_step <= 1.0, cfg.refine.init_step, -cfg.refine.init_step)
    # np.vstack(): xếp chồng u0 và các đỉnh lệch thành ma trận simplex (11 x 10)
    simplex = np.vstack([u0, u0 + np.diag(step)])
    # Chạy thuật toán Nelder–Mead giới hạn tối đa maxfev lần gọi hàm objective
    try:
        minimize(
            objective,
            u0,
            method="Nelder-Mead",
            options=dict(
                maxfev=cfg.refine.max_eval,
                initial_simplex=simplex,
                xatol=cfg.refine.xatol,
                fatol=cfg.refine.fatol,
            ),
        )
    finally:
        if mph_tmp_dir is not None and mph_tmp_dir.exists():
            shutil.rmtree(mph_tmp_dir, ignore_errors=True)
    # Lấy điểm tốt nhất trong các điểm Nelder-Mead đã thử (gồm cả x0 để không bị tệ đi)
    best_key = max(tried, key=lambda k: local_res[k]["F"])
    x_best, r_best = np.array(best_key), local_res[best_key]
    passed, failed = meets_thresholds(r_best, cfg.target, cfg.threshold)
    log.info("refine done: F = %.4f (%d evals), passed = %s", r_best["F"], len(trace), passed)
    return dict(
        genes=decode(x_best, cfg.genes),
        x=x_best.tolist(),
        result=r_best,
        thresholds=dict(passed=passed, failed=failed),
        history=dict(refine=trace),
        n_simulations=len(trace),
    )
