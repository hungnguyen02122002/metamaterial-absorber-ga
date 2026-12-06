"""Bộ đánh giá phổ hấp thụ: COMSOL (qua MPh) và mô hình thay thế CMT để kiểm thử pipeline."""

from __future__ import annotations

# Protocol: định nghĩa giao diện kiểu vịt (duck-typing) cho các bộ đánh giá
from typing import Protocol

import numpy as np

from ..config import Config
from ..genes import Design
from ..geometry import Shapes


class Evaluator(Protocol):
    """Giao diện chung cho mọi bộ đánh giá phổ A(λ)."""

    def __call__(
        self, d: Design, shapes: Shapes, lam_um: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Trả về (lambda [µm], A_Q từ tổn hao Joule, A_S = 1 - R) đã sắp tăng theo bước sóng."""
        ...


def make_evaluator(cfg: Config) -> Evaluator:
    """Factory chọn bộ đánh giá giả lập ``MockEvaluator`` hoặc ``ComsolEvaluator`` theo cấu hình."""
    if cfg.run.mock:
        from .mock import MockEvaluator

        return MockEvaluator()
    from .comsol import ComsolEvaluator

    return ComsolEvaluator(
        cfg.run.template,
        cores=cfg.run.cores,
        freq_batch=cfg.run.freq_batch,
        wp_tag=cfg.comsol.wp_tag,
        study=cfg.comsol.study,
        dataset=cfg.comsol.dataset,
        max_reconnects=cfg.comsol.max_reconnects,
    )


__all__ = ["Evaluator", "make_evaluator"]
