"""Bộ nhớ đệm kết quả đánh giá, lưu bền vững xuống đĩa (JSON Lines) để chạy tiếp khi bị ngắt."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from .io import _default

log = logging.getLogger(__name__)

Key = tuple[float, ...]


class EvalCache:
    """Từ điển ``khoá gen làm tròn -> kết quả`` kèm file ``eval_cache.jsonl`` ghi nối tiếp.

    Mỗi cá thể được ghi thành 1 dòng JSON ngay sau khi giải xong, nên nếu chương trình bị
    ngắt (Ctrl+C, mất điện, COMSOL crash) thì chỉ mất đúng cá thể đang giải dở.
    """

    def __init__(self, path: Path | None, round_digits: int) -> None:
        self.path = path
        self.round_digits = round_digits
        self._data: dict[Key, dict[str, Any]] = {}
        if path is not None and path.is_file():
            self._load(path)

    # ------------------------------------------------------------------ đọc / ghi đĩa
    def _load(self, path: Path) -> None:
        """Nạp lại các kết quả đã lưu; bỏ qua dòng cuối bị cắt dở nếu có."""
        n_bad = 0
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    n_bad += 1  # dòng ghi dở khi bị ngắt đột ngột
                    continue
                self._data[tuple(float(v) for v in rec["key"])] = rec["result"]
        log.info("loaded %d cached evaluations from %s", len(self._data), path)
        if n_bad:
            log.warning("skipped %d corrupted line(s) in %s", n_bad, path)

    def _append(self, key: Key, result: dict[str, Any]) -> None:
        if self.path is None:
            return
        line = json.dumps({"key": list(key), "result": result}, default=_default)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()  # xả ngay xuống đĩa để không mất khi bị ngắt

    # ------------------------------------------------------------------ giao diện dict
    def key(self, x: np.ndarray) -> Key:
        """Khoá bất biến: gen làm tròn ``round_digits`` chữ số thập phân."""
        return tuple(float(v) for v in np.round(np.asarray(x, float), self.round_digits))

    def __contains__(self, key: object) -> bool:
        return key in self._data

    def __getitem__(self, key: Key) -> dict[str, Any]:
        return self._data[key]

    def __setitem__(self, key: Key, result: dict[str, Any]) -> None:
        self._data[key] = result
        self._append(key, result)

    def __len__(self) -> int:
        return len(self._data)

    def __iter__(self) -> Iterator[Key]:
        return iter(self._data)
