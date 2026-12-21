"""Unit tests cho tính năng lưu ảnh 2D, phổ A(λ), summary.json và model.mph theo cây thư mục."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from mpa_ga.config import Config
from mpa_ga.evaluators.comsol import ComsolEvaluator
from mpa_ga.evaluators.mock import MockEvaluator
from mpa_ga.ga import GeneticAlgorithm
from mpa_ga.plotting import normalize_save_mode, plot_result
from mpa_ga.refine import refine


class _FakeModelWithSave:
    """Giả lập MPh Model ghi lại thứ tự build -> mesh -> solve -> clear -> save."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.saved_paths: list[Path] = []
        self.java = _FakeJava()

    def parameter(self, name: str, value: str) -> None:
        self.calls.append(f"param:{name}")

    def build(self) -> None:
        self.calls.append("build")

    def mesh(self) -> None:
        self.calls.append("mesh")

    def solve(self, study: str) -> None:
        self.calls.append("solve")

    def evaluate(self, expr: str, unit: str | None = None, dataset: str | None = None):
        if expr == "freq":
            return np.array([3e13, 2.5e13, 2.3e13])
        if "abs" in expr and not expr.startswith("1-"):
            return np.array([0.8, 0.2, 0.7])
        return np.array([0.2, 0.8, 0.3])

    def clear(self) -> None:
        self.calls.append("clear")

    def save(self, path: str) -> None:
        self.calls.append("save")
        p = Path(path)
        p.write_bytes(b"FAKE-MPH-GEOM-ONLY")
        self.saved_paths.append(p)


class _FakeFreqNode:
    def set(self, key: str, value: str) -> None:
        pass


class _FakeStudy:
    def feature(self, name: str):
        return _FakeFreqNode()


class _FakeJava:
    def study(self, name: str):
        return _FakeStudy()


class _FakeComsolEval(ComsolEvaluator):
    """ComsolEvaluator dùng MockEvaluator tính phổ và ghi model.mph sau khi clear()."""

    def __init__(self, fake_model: _FakeModelWithSave) -> None:
        self.model = fake_model
        self.mock = MockEvaluator()

    def __call__(self, d, shapes, lam_um):
        self.model.build()
        self.model.mesh()
        self.model.solve("Study 1")
        self.model.clear()
        return self.mock(d, shapes, lam_um)


def test_ga_and_refine_create_folder_tree_and_pngs(tmp_path: Path) -> None:
    """GA + Refine (mock) tạo đúng ga/the_he_XX/ca_the_YY_F..., refine/buoc_XX_F... và best/."""
    cfg = Config()
    cfg.run.mock = True
    cfg.run.workers = 1
    cfg.run.save_plots = "all"
    cfg.run.save_mph = "all"
    cfg.target.grid_stride = 4
    cfg.ga.pop = 4
    cfg.ga.gens = 2
    cfg.ga.n_elite = 1
    cfg.ga.early_stop = False
    cfg.refine.max_eval = 3

    ga = GeneticAlgorithm(cfg, tmp_path)
    best = ga.run()
    refined = refine(np.asarray(best["x"]), cfg, cache=ga.cache, run_dir=tmp_path)
    refined["history"] = {**best.get("history", {}), **refined.get("history", {})}
    final_best = refined if refined["result"]["F"] >= best["result"]["F"] else best
    plot_result(final_best, cfg, tmp_path)

    # Thư mục gốc vẫn đủ spectrum.png và convergence.png
    assert (tmp_path / "spectrum.png").is_file()
    assert (tmp_path / "convergence.png").is_file()
    # Không còn thư mục tạm .tmp_mph sót lại
    assert not (tmp_path / ".tmp_mph").exists()

    # Kiểm tra cấu trúc ga/the_he_00/ca_the_01_F...
    gen0_dirs = sorted((tmp_path / "ga" / "the_he_00").iterdir())
    assert len(gen0_dirs) >= 1
    assert gen0_dirs[0].name.startswith("ca_the_01_F")
    for fname in ("geom.png", "spectrum.png", "summary.json"):
        f = gen0_dirs[0] / fname
        assert f.is_file() and f.stat().st_size > 0

    # Kiểm tra cấu trúc refine/buoc_01_F...
    ref_dirs = sorted((tmp_path / "refine").iterdir())
    assert len(ref_dirs) >= 1
    assert ref_dirs[0].name.startswith("buoc_01_F")
    for fname in ("geom.png", "spectrum.png", "summary.json"):
        assert (ref_dirs[0] / fname).is_file()

    # Kiểm tra thư mục best/ khớp với điểm F cao nhất
    best_summary = json.loads((tmp_path / "best" / "summary.json").read_text(encoding="utf-8"))
    assert (tmp_path / "best" / "geom.png").is_file()
    assert (tmp_path / "best" / "spectrum.png").is_file()
    assert best_summary["F"] == pytest.approx(final_best["result"]["F"], abs=1e-9)

    # eval_cache.jsonl không được chứa khóa tạm _mph_tmp
    cache_text = (tmp_path / "eval_cache.jsonl").read_text(encoding="utf-8")
    assert "_mph_tmp" not in cache_text


def test_save_mph_modes_and_clear_before_save(tmp_path: Path) -> None:
    """Kiểm tra model.mph chỉ được lưu sau khi m.clear() và tuân thủ all/best/none."""
    # 1. Mode save_mph = "all"
    dir_all = tmp_path / "run_all"
    dir_all.mkdir()
    fake_model = _FakeModelWithSave()
    cfg = Config()
    cfg.run.mock = False
    cfg.run.workers = 1
    cfg.run.save_plots = "none"
    cfg.run.save_mph = "all"
    cfg.target.grid_stride = 6
    cfg.ga.pop = 3
    cfg.ga.gens = 1
    cfg.ga.early_stop = False

    with patch("mpa_ga.evaluation.make_evaluator", return_value=_FakeComsolEval(fake_model)):
        GeneticAlgorithm(cfg, dir_all).run()

    # Thứ tự phải luôn là clear trước save
    clear_indices = [i for i, c in enumerate(fake_model.calls) if c == "clear"]
    save_indices = [i for i, c in enumerate(fake_model.calls) if c == "save"]
    assert len(save_indices) >= 1
    assert all(s > c for c, s in zip(clear_indices, save_indices, strict=True))

    gen0_dirs = sorted((dir_all / "ga" / "the_he_00").iterdir())
    assert all((d / "model.mph").is_file() for d in gen0_dirs)
    assert (dir_all / "best" / "model.mph").is_file()
    assert not (dir_all / ".tmp_mph").exists()

    # 2. Mode save_mph = "best" -> chỉ lưu best/model.mph, không tạo ga/
    dir_best = tmp_path / "run_best"
    dir_best.mkdir()
    fake_model2 = _FakeModelWithSave()
    cfg.run.save_mph = "best"
    with patch("mpa_ga.evaluation.make_evaluator", return_value=_FakeComsolEval(fake_model2)):
        GeneticAlgorithm(cfg, dir_best).run()

    assert not (dir_best / "ga").exists()
    assert (dir_best / "best" / "model.mph").is_file()
    assert not (dir_best / ".tmp_mph").exists()

    # 3. Mode save_mph = "none" và save_plots = "none" -> không gọi save() và không tạo ga/, best/
    dir_none = tmp_path / "run_none"
    dir_none.mkdir()
    fake_model3 = _FakeModelWithSave()
    cfg.run.save_mph = "none"
    with patch("mpa_ga.evaluation.make_evaluator", return_value=_FakeComsolEval(fake_model3)):
        GeneticAlgorithm(cfg, dir_none).run()

    assert "save" not in fake_model3.calls
    assert not (dir_none / "ga").exists()
    assert not (dir_none / "best").exists()


def test_invalid_save_mode_raises() -> None:
    """Chế độ save_plots/save_mph không hợp lệ phải báo ValueError rõ ràng."""
    assert normalize_save_mode("ALL", "run.save_plots") == "all"
    assert normalize_save_mode("best", "run.save_mph") == "best"
    assert normalize_save_mode("none", "run.save_mph") == "none"
    with pytest.raises(ValueError, match="Invalid run.save_mph"):
        normalize_save_mode("every", "run.save_mph")


def test_locked_tmp_mph_does_not_crash_ga_on_windows(tmp_path: Path, monkeypatch) -> None:
    """Giả lập WinError 32: file tạm worker_<pid>.mph bị COMSOL lock không xoá được."""
    fake_model = _FakeModelWithSave()
    cfg = Config()
    cfg.run.mock = False
    cfg.run.workers = 1
    cfg.run.save_plots = "none"
    cfg.run.save_mph = "all"
    cfg.target.grid_stride = 6
    cfg.ga.pop = 2
    cfg.ga.gens = 1
    cfg.ga.early_stop = False

    real_unlink = Path.unlink

    def _locked_unlink(self: Path, missing_ok: bool = False) -> None:
        if ".tmp_mph" in self.parts:
            raise PermissionError(32, "The process cannot access the file")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", _locked_unlink)
    with patch("mpa_ga.evaluation.make_evaluator", return_value=_FakeComsolEval(fake_model)):
        best = GeneticAlgorithm(cfg, tmp_path).run()

    assert best["result"]["ok"] is True
    # Chỉ dùng đúng 1 file tạm cố định theo PID worker (không tích luỹ nhiều uuid)
    assert len({p.name for p in fake_model.saved_paths}) == 1
    assert fake_model.saved_paths[0].name.startswith("worker_")
    gen0_dirs = sorted((tmp_path / "ga" / "the_he_00").iterdir())
    assert len(gen0_dirs) >= 1
    assert all((d / "model.mph").is_file() for d in gen0_dirs)
    assert (tmp_path / "best" / "model.mph").is_file()

    # Kiểm tra thêm mode save_mph="best" khi file tạm bị lock (không được gọi move -> WinError 32)
    best_dir = tmp_path / "best_only"
    best_dir.mkdir()
    fake_model_best = _FakeModelWithSave()
    cfg.run.save_mph = "best"
    with patch("mpa_ga.evaluation.make_evaluator", return_value=_FakeComsolEval(fake_model_best)):
        best2 = GeneticAlgorithm(cfg, best_dir).run()
    assert best2["result"]["ok"] is True
    assert (best_dir / "best" / "model.mph").is_file()
    assert not (best_dir / "ga").exists()
