"""Bộ kiểm thử giả lập các lỗi COMSOL và cơ chế tự phục hồi / chống nhiễm bẩn cache."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from shapely.geometry import GeometryCollection, LineString, MultiPolygon, Point, Polygon

from mpa_ga import cli, evaluation
from mpa_ga.cache import EvalCache
from mpa_ga.config import Config
from mpa_ga.evaluation import F_FAILED, F_INFEASIBLE, evaluate_design
from mpa_ga.evaluators.comsol import (
    ComsolConnectionError,
    ComsolEvaluator,
    _is_disconnect_error,
    _iter_polygons,
)
from mpa_ga.ga import GeneticAlgorithm
from mpa_ga.genes import decode, literature_seeds, repair
from mpa_ga.geometry import build_shapes
from mpa_ga.refine import refine
from mpa_ga.spectrum import band_metrics, wavelength_grid
from mpa_ga.verify import verify


# ----------------------------------------------------------------------------
# Các lớp giả lập (fake) cho COMSOL Java model / MPh client-server
# ----------------------------------------------------------------------------
class _FakeFreqFeature:
    def __init__(self) -> None:
        self.plist: list[float] = []

    def set(self, key: str, value: Any) -> None:
        if key == "plist":
            self.plist = [float(v) for v in str(value).split()]


class _FakeStudy:
    def __init__(self) -> None:
        self.freq = _FakeFreqFeature()

    def feature(self, name: str) -> _FakeFreqFeature:
        assert name == "freq"
        return self.freq


class _FakeJavaModel:
    def __init__(self) -> None:
        self.std1 = _FakeStudy()

    def study(self, name: str) -> _FakeStudy:
        assert name == "std1"
        return self.std1


class _FakeComsolModel:
    """Giả lập đối tượng model của MPh với kịch bản lỗi tuỳ chỉnh cho từng lần gọi solve."""

    def __init__(
        self, solve_outcomes: list[Exception | None], clear_error: Exception | None = None
    ):
        self.java = _FakeJavaModel()
        self.solve_outcomes = list(solve_outcomes)
        self.clear_error = clear_error
        self.params: dict[str, str] = {}
        self.solve_calls = 0
        self.clear_calls = 0

    def parameter(self, name: str, value: str) -> None:
        self.params[name] = value

    def build(self) -> None:
        return None

    def mesh(self) -> None:
        return None

    def solve(self, study: str) -> None:
        self.solve_calls += 1
        outcome = self.solve_outcomes.pop(0) if self.solve_outcomes else None
        if outcome is not None:
            raise outcome

    def evaluate(
        self, expr: str, unit: str | None = None, dataset: str | None = None
    ) -> np.ndarray:
        freqs = np.asarray(self.java.std1.freq.plist, float)
        if expr == "freq":
            return freqs
        if expr.startswith("1-"):
            return np.full_like(freqs, 0.92)
        return np.full_like(freqs, 0.08)

    def clear(self) -> None:
        self.clear_calls += 1
        if self.clear_error is not None:
            raise self.clear_error


def _make_stub_evaluator(
    models: list[_FakeComsolModel],
    max_reconnects: int = 2,
    restart_error: Exception | None = None,
) -> tuple[ComsolEvaluator, list[int]]:
    """Tạo ComsolEvaluator bỏ qua __init__ thật, dùng chuỗi fake model qua mỗi lần restart."""
    ev = object.__new__(ComsolEvaluator)
    ev.template = Path("fake.mph")
    ev.cores = 1
    ev.freq_batch = 0
    ev.wp_tag = "wp1"
    ev.study = "Study 1"
    ev.ds = "Study 1//Solution 1"
    ev.max_reconnects = max_reconnects
    ev.par_map = {"P": "L1", "t_m": "H6"}
    ev.has_mat_id = False
    ev.has_gam_scale = False
    ev.corner_cell = True
    ev.phys = "ewfd"
    ev.expr_R = "abs(ewfd.S11)^2"
    ev.expr_AQ = "1-abs(ewfd.S11)^2"
    ev.model = models[0]
    ev.client = None

    restarts: list[int] = []

    def _fake_set_top_layer(polygons: list[Any], offset_nm: float) -> None:
        assert list(_iter_polygons(polygons))

    def _fake_restart() -> None:
        restarts.append(len(restarts) + 1)
        if restart_error is not None:
            raise restart_error
        ev.model = models[min(len(restarts), len(models) - 1)]

    ev._set_top_layer = _fake_set_top_layer  # type: ignore[method-assign]
    ev._restart_session = _fake_restart  # type: ignore[method-assign]
    return ev, restarts


def _sample_design_and_shapes(cfg: Config):
    x = repair(literature_seeds()[0], cfg.geometry)
    d = decode(x)
    shapes = build_shapes(d, cfg.geometry)
    assert shapes.feasible
    lam = np.array([2.2, 3.0, 4.4], float)
    return x, d, shapes, lam


# ----------------------------------------------------------------------------
# 1. Các case lỗi kết nối / crash COMSOL server
# ----------------------------------------------------------------------------
def test_disconnect_triggers_restart_and_recovers() -> None:
    """COMSOL báo 'Not connected to a server' ở lần đầu -> tự restart và giải thành công."""
    cfg = Config()
    _, d, shapes, lam = _sample_design_and_shapes(cfg)
    disconnect_err = RuntimeError(
        "com.comsol.util.exceptions.FlException: Not connected to a server"
    )
    m1 = _FakeComsolModel(solve_outcomes=[disconnect_err], clear_error=disconnect_err)
    m2 = _FakeComsolModel(solve_outcomes=[None])
    ev, restarts = _make_stub_evaluator([m1, m2], max_reconnects=2)

    lam_out, A_Q, A_S = ev(d, shapes, lam)

    assert restarts == [1]
    assert m1.clear_calls == 1
    assert m2.clear_calls == 1
    assert np.allclose(lam_out, lam, rtol=1e-5)
    assert np.allclose(A_Q, 0.92)
    assert np.allclose(A_S, 0.92)


def test_disconnect_exceeding_retries_raises_connection_error_through_evaluate_design() -> None:
    """Nếu COMSOL tiếp tục sập quá max_reconnects -> ném ComsolConnectionError, KHÔNG trả -0.5."""
    cfg = Config()
    x, _, _, lam = _sample_design_and_shapes(cfg)
    disconnect_err = RuntimeError("Not connected to a server")
    models = [_FakeComsolModel(solve_outcomes=[disconnect_err]) for _ in range(3)]
    ev, restarts = _make_stub_evaluator(models, max_reconnects=2)

    with pytest.raises(ComsolConnectionError):
        evaluate_design(x, ev, cfg, lam)

    assert restarts == [1, 2]


def test_non_disconnect_comsol_error_does_not_restart_and_returns_f_failed() -> None:
    """Lỗi lưới/solver cục bộ không restart server và được evaluate_design chuyển thành -0.5."""
    cfg = Config()
    x, _, _, lam = _sample_design_and_shapes(cfg)
    mesh_err = RuntimeError("Failed to generate mesh for domain 3")
    m1 = _FakeComsolModel(solve_outcomes=[mesh_err])
    ev, restarts = _make_stub_evaluator([m1], max_reconnects=2)

    res = evaluate_design(x, ev, cfg, lam)

    assert restarts == []
    assert res["ok"] is False
    assert res["F"] == F_FAILED
    assert "Failed to generate mesh" in res["info"]["error"]


def test_clear_error_does_not_mask_original_solve_exception() -> None:
    """Lỗi trong finally: m.clear() không được ghi đè lên exception gốc của m.solve()."""
    cfg = Config()
    _, d, shapes, lam = _sample_design_and_shapes(cfg)
    solve_err = ValueError("singular stiffness matrix")
    clear_err = RuntimeError("clear() boom")
    m1 = _FakeComsolModel(solve_outcomes=[solve_err], clear_error=clear_err)
    ev, _ = _make_stub_evaluator([m1], max_reconnects=1)

    with pytest.raises(ValueError, match="singular stiffness matrix"):
        ev(d, shapes, lam)


def test_restart_session_resets_mph_singleton_and_stops_old_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_restart_session() dọn client/server cũ (kể cả khi disconnect lỗi) và reset mph.session."""
    events: list[str] = []

    class _DeadClient:
        def disconnect(self) -> None:
            events.append("client.disconnect")
            raise RuntimeError(
                "java.lang.IllegalStateException: Tried to disconnect while not connected."
            )

    class _OldServer:
        def running(self) -> bool:
            return True

        def stop(self) -> None:
            events.append("server.stop")

    fake_session = types.SimpleNamespace(client=_DeadClient(), server=_OldServer())
    fake_mph = types.ModuleType("mph")
    fake_mph.session = fake_session  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mph", fake_mph)
    monkeypatch.setitem(sys.modules, "mph.session", fake_session)  # type: ignore[arg-type]

    ev = object.__new__(ComsolEvaluator)
    ev.client = fake_session.client
    ev.model = object()

    def _fake_start() -> None:
        events.append("start_session")
        assert fake_session.client is None
        assert fake_session.server is None
        ev.client = object()
        ev.model = object()

    ev._start_session = _fake_start  # type: ignore[method-assign]
    ev._restart_session()

    assert events == ["client.disconnect", "server.stop", "start_session"]
    assert ev.client is not None and ev.model is not None


def test_is_disconnect_error_inspects_chained_cause() -> None:
    """_is_disconnect_error() nhận diện lỗi kể cả khi bị bọc trong __cause__."""
    root = RuntimeError("com.comsol.util.exceptions.FlException: Not connected to a server")
    wrapped = RuntimeError("Java Exception")
    wrapped.__cause__ = root
    assert _is_disconnect_error(wrapped) is True
    assert _is_disconnect_error(RuntimeError("Out of bounds in mesh")) is False


# ----------------------------------------------------------------------------
# 2. EvalCache, GA và Refine khi có lỗi F_FAILED (-0.5)
# ----------------------------------------------------------------------------
def test_eval_cache_skips_failed_on_write_and_load(tmp_path: Path) -> None:
    """EvalCache không ghi F=-0.5 xuống đĩa và bỏ qua các dòng F=-0.5/hỏng khi nạp --resume."""
    cache_path = tmp_path / "eval_cache.jsonl"
    k_ok = (1.0, 2.0)
    k_inf = (3.0, 4.0)
    k_fail = (5.0, 6.0)

    # Ghi trước file cũ có lẫn 1 dòng hợp lệ, 1 dòng F=-0.5, và 1 dòng JSON bị cắt dở
    cache_path.write_text(
        "\n".join(
            [
                json.dumps({"key": list(k_ok), "result": {"F": 0.75, "ok": True}}),
                json.dumps(
                    {
                        "key": list(k_fail),
                        "result": {"F": F_FAILED, "ok": False, "info": {"error": "err"}},
                    }
                ),
                '{"key": [9.0], "result": {"F": 0.1',  # dòng bị cắt dở
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    cache = EvalCache(cache_path, round_digits=1)
    assert k_ok in cache
    assert k_fail not in cache

    # Ghi thêm infeasible (phải lưu) và failed (phải bỏ qua)
    cache[k_inf] = {"F": F_INFEASIBLE, "ok": False, "info": {"why": "cell gap"}}
    cache[k_fail] = {"F": F_FAILED, "ok": False, "info": {"error": "solver failed"}}

    assert k_inf in cache
    assert k_fail not in cache

    # Nạp lại từ đĩa để xác nhận bền vững
    reloaded = EvalCache(cache_path, round_digits=1)
    assert k_ok in reloaded
    assert k_inf in reloaded
    assert k_fail not in reloaded


def test_ga_and_refine_handle_f_failed_without_keyerror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Khi một cá thể trả về F=-0.5 (không lưu cache), GA và refine không bị KeyError."""
    cfg = Config()
    cfg.run.mock = True
    cfg.run.workers = 1
    cfg.ga.pop = 4
    cfg.ga.gens = 1
    cfg.refine.max_eval = 3

    calls = {"n": 0}

    def _flaky_worker(x: np.ndarray, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        calls["n"] += 1
        if calls["n"] == 1:
            return {"F": F_FAILED, "ok": False, "info": {"error": "mesh failed"}}
        return {
            "F": 0.5,
            "ok": True,
            "mets": [{"A_t": 0.9, "Q": 15.0, "l_pk": 10.0, "fwhm": 0.2, "detune": 0.0}]
            * len(cfg.target.targets),
            "A_off": 0.1,
            "balance": 0.0,
        }

    monkeypatch.setattr("mpa_ga.ga.worker_evaluate", _flaky_worker)
    monkeypatch.setattr("mpa_ga.ga.init_worker", lambda *_a, **_kw: None)

    ga = GeneticAlgorithm(cfg, tmp_path)
    best = ga.run()
    assert best["result"]["F"] == 0.5
    # Cá thể đầu bị F_FAILED không được lưu trong cache
    assert len(ga.cache) == 3

    # Kiểm tra tiếp refine() gặp 1 eval lỗi F_FAILED cũng không KeyError
    ref_calls = {"n": 0}

    def _flaky_eval(x, evaluator, cfg_, lam, extra=None):
        ref_calls["n"] += 1
        if ref_calls["n"] == 1:
            return {"F": F_FAILED, "ok": False, "info": {"error": "mesh failed"}}
        return {
            "F": 0.6,
            "ok": True,
            "mets": [{"A_t": 0.9, "Q": 15.0, "l_pk": 10.0, "fwhm": 0.2, "detune": 0.0}]
            * len(cfg.target.targets),
            "A_off": 0.1,
            "balance": 0.0,
        }

    monkeypatch.setattr("mpa_ga.refine.evaluate_design", _flaky_eval)
    monkeypatch.setattr("mpa_ga.refine.get_active_evaluator", lambda _cfg: object())

    cache = EvalCache(tmp_path / "ref_cache.jsonl", cfg.ga.cache_round)
    out = refine(np.asarray(best["x"]), cfg, cache=cache)
    assert out["result"]["F"] == 0.6
    # Dòng lỗi đầu tiên không được ghi vào ref_cache.jsonl
    assert all(cache[k]["F"] != F_FAILED for k in cache)


# ----------------------------------------------------------------------------
# 3. Các case phòng thủ: Shapely Collection, spectrum NaN/âm, verify checkpoint, CLI plot
# ----------------------------------------------------------------------------
def test_iter_polygons_filters_geometry_collection() -> None:
    """_iter_polygons() bỏ qua Point/LineString/rỗng và tách đúng mọi Polygon."""
    p1 = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    p2 = Polygon([(2, 2), (3, 2), (3, 3), (2, 3)])
    gc = GeometryCollection([Point(0, 0), LineString([(0, 0), (1, 1)]), MultiPolygon([p1, p2])])

    polys = list(_iter_polygons([gc, Polygon()]))
    assert len(polys) == 2
    assert all(p.geom_type == "Polygon" for p in polys)


def test_band_metrics_guards_nan_and_non_positive_spectrum() -> None:
    """Phổ chứa NaN báo ValueError; phổ toàn số âm không gây chia cho 0."""
    lam = np.linspace(2.0, 6.0, 41)
    A_nan = np.full_like(lam, 0.5)
    A_nan[10] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        band_metrics(lam, A_nan, 4.4, 0.08)

    A_neg = np.full_like(lam, -0.05)
    m = band_metrics(lam, A_neg, 4.4, 0.08)
    assert np.isfinite(m["Q"])
    assert m["fwhm"] > 0


def test_verify_in_process_and_mc_checkpoint_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """verify() với workers=1 lưu checkpoint từng mẫu MC và chạy tiếp phần còn lại khi bị ngắt."""
    cfg = Config()
    cfg.run.mock = True
    cfg.run.workers = 1
    cfg.verify.mc_samples = 4
    cfg.target.grid_stride = 50

    x = repair(literature_seeds()[0], cfg.geometry)
    lam = wavelength_grid(cfg.target)
    from mpa_ga.evaluators.mock import MockEvaluator

    nominal = evaluate_design(x, MockEvaluator(), cfg, lam)
    assert nominal["ok"]

    ckpt = tmp_path / "verify_mc.jsonl"
    evaluated_calls: list[int] = []
    real_worker_eval = evaluation.worker_evaluate

    def _interrupt_on_third(xp: np.ndarray, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        evaluated_calls.append(1)
        if len(evaluated_calls) == 3:
            raise ComsolConnectionError("simulated COMSOL crash on sample 3")
        return real_worker_eval(xp, extra)

    monkeypatch.setattr("mpa_ga.verify.worker_evaluate", _interrupt_on_third)
    with pytest.raises(ComsolConnectionError):
        verify(x, nominal, cfg, checkpoint=ckpt)

    # 2 mẫu đầu đã được lưu vào checkpoint trước khi crash ở mẫu thứ 3
    lines = [ln for ln in ckpt.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2

    # Lần chạy lại: chỉ gọi worker cho 2 mẫu còn lại (tổng thêm 2 cuộc gọi)
    resumed_calls: list[int] = []

    def _counting_worker(xp: np.ndarray, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        resumed_calls.append(1)
        return real_worker_eval(xp, extra)

    monkeypatch.setattr("mpa_ga.verify.worker_evaluate", _counting_worker)
    report = verify(x, nominal, cfg, checkpoint=ckpt)

    assert len(resumed_calls) == 2
    assert report["monte_carlo"]["n"] == 4
    assert len(report["monte_carlo"]["samples"]) == 4


def test_cli_run_refine_preserves_ga_history_for_convergence_plot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chạy `run --mock --refine` phải giữ lại history.best/mean của GA trong refine_best.json."""
    monkeypatch.chdir(tmp_path)
    cli.main(
        [
            "run",
            "--mock",
            "--workers",
            "1",
            "--gens",
            "2",
            "--pop",
            "4",
            "--refine",
            "--out-dir",
            str(tmp_path / "runs"),
            "--set",
            "refine.max_eval=3",
        ]
    )
    run_dirs = list((tmp_path / "runs").glob("*-mock"))
    assert len(run_dirs) == 1
    ref_best = json.loads((run_dirs[0] / "refine_best.json").read_text(encoding="utf-8"))
    assert "best" in ref_best["history"] and len(ref_best["history"]["best"]) >= 1
    assert "mean" in ref_best["history"]
    assert "refine" in ref_best["history"]


def test_interrupted_reply_triggers_restart_and_recovers() -> None:
    """Lỗi 'Interrupted while waiting for reply' (run.log 16/12) phải kích hoạt restart."""
    bad = _FakeComsolModel(
        [
            RuntimeError(
                "java.lang.IllegalStateException: Internal error. "
                "Interrupted while waiting for reply."
            )
        ]
    )
    good = _FakeComsolModel([None])
    ev, restarts = _make_stub_evaluator([bad, good])
    cfg = Config()
    lam = wavelength_grid(cfg.target)
    x = repair(literature_seeds(cfg.genes)[0], cfg.geometry, cfg.genes)
    res = evaluate_design(x, ev, cfg, lam)

    assert len(restarts) == 1
    assert bad.solve_calls == 1
    assert good.solve_calls == 1
    assert res["ok"] is True


def test_jvm_not_running_raises_connection_error_immediately() -> None:
    """Khi JVM đã tắt (JVMNotRunning), phải ném ComsolConnectionError ngay, không restart."""
    dead = _FakeComsolModel([RuntimeError("Java Virtual Machine is not running")])
    ev, restarts = _make_stub_evaluator([dead])
    cfg = Config()
    lam = wavelength_grid(cfg.target)
    x = repair(literature_seeds(cfg.genes)[0], cfg.geometry, cfg.genes)

    with pytest.raises(ComsolConnectionError, match="Java Virtual Machine"):
        evaluate_design(x, ev, cfg, lam)
    assert len(restarts) == 0
    assert dead.solve_calls == 1


def test_cli_run_skips_refine_when_ga_has_no_valid_design(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nếu GA kết thúc với best ok=False (F=-0.5), CLI phải bỏ qua --refine."""
    monkeypatch.chdir(tmp_path)
    refine_called = {"flag": False}

    class _FakeGA:
        def __init__(self, cfg, run_dir):
            self.cache = None

        def run(self):
            return {
                "genes": {},
                "x": [0.0] * 13,
                "result": {"F": -0.5, "ok": False},
                "history": {"best": [-0.5], "mean": [-0.5]},
            }

    def _fail_if_called(*_a, **_kw):
        refine_called["flag"] = True
        raise AssertionError("refine() must not run when GA best is invalid")

    monkeypatch.setattr("mpa_ga.ga.GeneticAlgorithm", _FakeGA)
    monkeypatch.setattr("mpa_ga.refine.refine", _fail_if_called)

    cli.main(["run", "--mock", "--refine", "--out-dir", str(tmp_path / "runs")])
    assert refine_called["flag"] is False
    run_dirs = list((tmp_path / "runs").glob("*-mock"))
    assert len(run_dirs) == 1
    assert not (run_dirs[0] / "refine_best.json").exists()
