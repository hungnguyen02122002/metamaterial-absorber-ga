"""Đánh giá một cá thể và quản lý trạng thái riêng cho từng tiến trình worker song song."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import Config
from .evaluators import Evaluator, make_evaluator
from .evaluators.comsol import ComsolConnectionError
from .genes import decode
from .geometry import build_shapes
from .io import setup_logging
from .spectrum import fitness, wavelength_grid

log = logging.getLogger(__name__)

# Điểm phạt khi cá thể vi phạm ràng buộc hình học (không cần gọi COMSOL)
F_INFEASIBLE = -1.0
# Điểm phạt khi COMSOL gặp lỗi dựng hình/lưới/solver
F_FAILED = -0.5


def evaluate_design(
    x: np.ndarray,
    evaluator: Evaluator,
    cfg: Config,
    lam: np.ndarray,
    extra: dict[str, Any] | None = None,
    mph_tmp_dir: Path | None = None,
) -> dict[str, Any]:
    """Đánh giá một nhiễm sắc thể ``x``. ``extra`` truyền thêm tham số phụ (vd ``gam_scale``)."""
    # Giải mã vector số thành dict tham số vật lý theo bảng gen trong cấu hình
    d = decode(x, cfg.genes)
    if extra:
        d.update(extra)
    # Dựng đa giác Gielis và kiểm tra ràng buộc chế tạo (14)-(16)
    shapes = build_shapes(d, cfg.geometry)
    if not shapes.feasible:
        log.info("eval skip (infeasible: %s)", shapes.info.get("why", "constraint"))
        return dict(F=cfg.ga.f_infeasible, ok=False, info=shapes.info)
    try:
        # time.perf_counter(): đo thời gian thực thi chính xác cao
        t0 = time.perf_counter()
        mat_name = (
            cfg.genes.materials[d["mat"]]
            if 0 <= d["mat"] < len(cfg.genes.materials)
            else str(d["mat"])
        )
        log.info(
            "eval start P=%.1f t_d=%.1f t_m=%.1f R_o=%.1f w_r=%.1f R_i=%.1f m=(%d,%d) mat=%s",
            d["P"],
            d["t_d"],
            d["t_m"],
            d["R_o"],
            d["w_r"],
            d["R_i"],
            d["m_o"],
            d["m_i"],
            mat_name,
        )
        # Gọi COMSOL (hoặc Mock) để tính phổ hấp thụ
        lam_out, A_Q, A_S = evaluator(d, shapes, lam)
        # Tính điểm thích nghi F và các chỉ số từng dải
        fr = fitness(lam_out, A_Q, cfg.target)
        dt = time.perf_counter() - t0
        bands_str = " | ".join(
            f"b{i}: l_pk={m['l_pk']:.3f} A_t={m['A_t']:.3f} A_pk={m['A_pk']:.3f} Q={m['Q']:.1f}"
            for i, m in enumerate(fr.mets, 1)
        )
        bal = float(np.max(np.abs(A_Q - A_S)))
        log.info(
            "eval done  F = %.4f  A_off = %.3f  bal = %.4f  (%.1fs) | %s",
            fr.F,
            fr.A_off,
            bal,
            dt,
            bands_str,
        )
        res: dict[str, Any] = dict(
            F=fr.F,
            ok=True,
            mets=fr.mets,
            A_off=fr.A_off,
            info=shapes.info,
            # Độ lệch cân bằng năng lượng max |A_Q - (1 - R)|
            balance=bal,
            t=dt,
            spectrum=dict(lam=lam_out.tolist(), A_Q=A_Q.tolist(), A_S=A_S.tolist()),
        )
        # Nếu cần lưu .mph nhẹ (Hình học + Tham số sau m.clear()), ghi đè 1 file tạm cố định
        # theo PID worker để tránh tích rác và tránh lỗi Windows lock file khi đổi tên/xoá.
        if mph_tmp_dir is not None and hasattr(evaluator, "save_geometry_mph"):
            try:
                saved = evaluator.save_geometry_mph(mph_tmp_dir / f"worker_{os.getpid()}.mph")
                if saved is not None:
                    res["_mph_tmp"] = str(saved)
            except Exception as save_err:  # noqa: BLE001 - lỗi lưu .mph không làm mất kết quả giải
                log.warning("Could not save geometry .mph: %s", str(save_err)[:160])
        return res
    except ComsolConnectionError:
        # Lỗi mất kết nối COMSOL server không thể khôi phục -> ném lên để dừng có kiểm soát
        raise
    except Exception as e:  # noqa: BLE001 - các lỗi hình học/lưới/solver cục bộ nhận điểm phạt
        log.warning("eval failed: %s", str(e)[:500], exc_info=True)
        return dict(F=cfg.ga.f_failed, ok=False, info={**shapes.info, "error": str(e)[:200]})


# ----------------------------------------------------------------------------
# Trạng thái cục bộ của từng tiến trình con (ProcessPoolExecutor initializer).
# Mỗi tiến trình giữ một phiên COMSOL độc lập, không dùng chung với tiến trình cha.
# ----------------------------------------------------------------------------
@dataclass
class _WorkerState:
    cfg: Config
    lam: np.ndarray
    evaluator: Evaluator
    mph_tmp_dir: Path | None = None


_STATE: _WorkerState | None = None


def init_worker(cfg: Config, mph_tmp_dir: Path | None = None) -> None:
    """Hàm khởi tạo chạy 1 lần khi mỗi worker sinh ra: cấu hình log, nạp lưới và mở COMSOL."""
    global _STATE
    # Trên Windows (spawn), tiến trình con chưa có handler -> cấu hình log ra console
    if not logging.getLogger().handlers:
        setup_logging()
    _STATE = _WorkerState(
        cfg=cfg,
        lam=wavelength_grid(cfg.target),
        evaluator=make_evaluator(cfg),
        mph_tmp_dir=Path(mph_tmp_dir) if mph_tmp_dir is not None else None,
    )


def worker_evaluate(x: np.ndarray, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Hàm thực thi trong worker để đánh giá một cá thể bằng ``_STATE`` đã khởi tạo."""
    if _STATE is None:
        raise RuntimeError("worker not initialised")
    return evaluate_design(
        x, _STATE.evaluator, _STATE.cfg, _STATE.lam, extra, mph_tmp_dir=_STATE.mph_tmp_dir
    )


def get_active_evaluator(cfg: Config) -> Evaluator:
    """Dùng lại phiên COMSOL đang mở trong tiến trình hiện tại (nếu có), tránh mở lần 2."""
    if _STATE is not None:
        return _STATE.evaluator
    return make_evaluator(cfg)
