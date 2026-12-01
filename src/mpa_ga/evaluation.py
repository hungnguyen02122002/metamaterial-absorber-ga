"""Single-design evaluation and per-process worker state for parallel runs."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import Config
from .evaluators import Evaluator, make_evaluator
from .genes import decode
from .geometry import build_shapes
from .spectrum import fitness, wavelength_grid

F_INFEASIBLE = -1.0  # constraint violated, no simulation
F_FAILED = -0.5  # geometry/mesh/solver failure


def evaluate_design(
    x: np.ndarray,
    evaluator: Evaluator,
    cfg: Config,
    lam: np.ndarray,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate one chromosome. ``extra`` adds non-gene parameters (e.g. ``gam_scale``)."""
    d = decode(x)
    if extra:
        d.update(extra)
    shapes = build_shapes(d, cfg.geometry)
    if not shapes.feasible:
        return dict(F=F_INFEASIBLE, ok=False, info=shapes.info)
    try:
        t0 = time.perf_counter()
        lam_out, A_Q, A_S = evaluator(d, shapes, lam)
        fr = fitness(lam_out, A_Q, cfg.target)
        return dict(
            F=fr.F,
            ok=True,
            mets=fr.mets,
            A_off=fr.A_off,
            info=shapes.info,
            balance=float(np.max(np.abs(A_Q - A_S))),
            t=time.perf_counter() - t0,
            spectrum=dict(lam=lam_out.tolist(), A_Q=A_Q.tolist(), A_S=A_S.tolist()),
        )
    except Exception as e:  # noqa: BLE001 - any COMSOL failure must not kill the GA
        return dict(F=F_FAILED, ok=False, info={**shapes.info, "error": str(e)[:200]})


# ----------------------------------------------------------------------------
# Worker process state (ProcessPoolExecutor initializer). Each process holds its own
# COMSOL session; this is process-local, never shared with the parent.
# ----------------------------------------------------------------------------
@dataclass
class _WorkerState:
    cfg: Config
    lam: np.ndarray
    evaluator: Evaluator


_STATE: _WorkerState | None = None


def init_worker(cfg: Config) -> None:
    global _STATE
    _STATE = _WorkerState(cfg=cfg, lam=wavelength_grid(cfg.target), evaluator=make_evaluator(cfg))


def worker_evaluate(x: np.ndarray, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    if _STATE is None:
        raise RuntimeError("worker not initialised")
    return evaluate_design(x, _STATE.evaluator, _STATE.cfg, _STATE.lam, extra)
