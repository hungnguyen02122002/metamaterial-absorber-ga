"""Spectrum evaluators: COMSOL (through MPh) and a CMT surrogate for pipeline tests."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from ..config import Config
from ..genes import Design
from ..geometry import Shapes


class Evaluator(Protocol):
    def __call__(
        self, d: Design, shapes: Shapes, lam_um: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (lambda [um], A_Q from Joule loss, A_S = 1 - R), sorted by wavelength."""
        ...


def make_evaluator(cfg: Config) -> Evaluator:
    if cfg.run.mock:
        from .mock import MockEvaluator

        return MockEvaluator()
    from .comsol import ComsolEvaluator

    return ComsolEvaluator(cfg.run.template, cores=cfg.run.cores)


__all__ = ["Evaluator", "make_evaluator"]
