"""Giao diện dòng lệnh (CLI): ``mpa-ga <lệnh> ...`` hoặc ``python -m mpa_ga ...``."""

from __future__ import annotations

# argparse: phân tích tham số dòng lệnh; sys: thoát chương trình kèm thông báo lỗi
import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .config import Config, load_config
from .evaluators.comsol import ComsolConnectionError
from .io import load_json, new_run_dir, save_json, setup_logging

# Lấy logger tên "mpa_ga" để ghi log thống nhất toàn ứng dụng
log = logging.getLogger("mpa_ga")

# Đường dẫn file cấu hình mặc định (tính từ thư mục gốc project)
DEFAULT_CONFIG = Path("configs/default.toml")


# ---------------------------------------------------------------------------- hàm trợ giúp CLI
def _add_common(p: argparse.ArgumentParser) -> None:
    """Thêm nhóm tham số cấu hình dùng chung cho các lệnh run, refine, verify, plot."""
    g = p.add_argument_group("configuration (CLI overrides the config file)")
    g.add_argument("--config", type=Path, help="TOML config file (default: configs/default.toml)")
    # action="append": cho phép lặp lại --set nhiều lần thành list các chuỗi
    g.add_argument(
        "--set",
        dest="sets",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="override any config key, repeatable (e.g. --set ga.pop=48)",
    )
    # default=None giúp phân biệt người dùng có truyền --mock hay không
    g.add_argument("--mock", action="store_true", default=None, help="CMT surrogate, no COMSOL")
    g.add_argument("--template", help="finished COMSOL template (.mph)")
    g.add_argument("--workers", type=int, help="parallel COMSOL sessions")
    g.add_argument("--cores", type=int, help="cores per COMSOL session")
    g.add_argument("--seed", type=int)
    g.add_argument("-v", "--verbose", action="store_true")


def _resolve_config(a: argparse.Namespace, fallback: Path | None = None) -> Config:
    """Xác định file cấu hình và hợp nhất với các cờ truyền từ CLI."""
    path = a.config
    if path is None and fallback is not None and fallback.is_file():
        path = fallback
    if path is None and DEFAULT_CONFIG.is_file():
        path = DEFAULT_CONFIG
    # getattr(a, ..., None): lấy giá trị cờ nếu subcommand hiện tại có khai báo
    overrides: dict[str, Any] = {
        "run.mock": a.mock,
        "run.template": a.template,
        "run.workers": a.workers,
        "run.cores": a.cores,
        "run.seed": a.seed,
        "ga.gens": getattr(a, "gens", None),
        "ga.pop": getattr(a, "pop", None),
        "run.out_dir": getattr(a, "out_dir", None),
        "verify.mc_samples": getattr(a, "samples", None),
    }
    return load_config(path, overrides, a.sets)


def _check_template(cfg: Config) -> None:
    """Kiểm tra file .mph tồn tại trước khi khởi động COMSOL (bỏ qua nếu dùng --mock)."""
    if not cfg.run.mock and not Path(cfg.run.template).is_file():
        # sys.exit(): in thông báo lỗi ra stderr và thoát với mã lỗi khác 0
        sys.exit(
            f"COMSOL template not found: {cfg.run.template}\n"
            "Run `mpa-ga build-template`, finish physics/mesh/study in the GUI (README), "
            "or use --mock to test the pipeline."
        )


# ---------------------------------------------------------------------------- các lệnh con
def cmd_build_template(a: argparse.Namespace) -> None:
    """Thực thi lệnh ``mpa-ga build-template``: sinh khung hình học/vật liệu .mph."""
    from .template import build_template

    setup_logging(verbose=a.verbose)
    build_template(a.out, cores=a.cores or 1)


def cmd_run(a: argparse.Namespace) -> None:
    """Thực thi lệnh ``mpa-ga run``: chạy GA (hoặc --resume), tuỳ chọn refine và plot."""
    from .ga import GeneticAlgorithm

    if a.resume is not None:
        run_dir = Path(a.resume)
        if not run_dir.is_dir():
            sys.exit(f"Run directory not found: {run_dir}")
        cfg = _resolve_config(a, run_dir / "config.json")
        _check_template(cfg)
        setup_logging(run_dir / "run.log", a.verbose)
        log.info("resuming run directory: %s", run_dir)
    else:
        cfg = _resolve_config(a)
        _check_template(cfg)
        # Tạo thư mục runs/<timestamp>[-mock]/ để lưu toàn bộ kết quả lần chạy này
        run_dir = new_run_dir(cfg.run.out_dir, "mock" if cfg.run.mock else "")
        setup_logging(run_dir / "run.log", a.verbose)
        # Lưu lại bản cấu hình đầy đủ để các bước refine/verify/plot sau dùng lại
        save_json(run_dir / "config.json", cfg.to_dict())
        log.info("run directory: %s", run_dir)

    # Chạy vòng lặp thuật toán di truyền chính (tự nạp eval_cache.jsonl nếu resume)
    ga = GeneticAlgorithm(cfg, run_dir)
    try:
        best = ga.run()
        if a.refine:
            if not best["result"].get("ok"):
                log.warning(
                    "skipping --refine: GA did not produce a valid design (F=%.4f)",
                    best["result"]["F"],
                )
            else:
                from .refine import refine

                # Truyền cache của GA (và dùng lại phiên COMSOL đang mở nếu workers <= 1)
                refined = refine(np.asarray(best["x"]), cfg, cache=ga.cache, run_dir=run_dir)
                # Giữ lại lịch sử hội tụ GA (best/mean) để --refine --plot vẫn vẽ convergence.png
                refined["history"] = {**best.get("history", {}), **refined.get("history", {})}
                save_json(run_dir / "refine_best.json", refined)
                # Chỉ thay thế kết quả tốt nhất nếu bước refine thực sự cải thiện (hoặc bằng) F
                best = refined if refined["result"]["F"] >= best["result"]["F"] else best
    except ComsolConnectionError as err:
        log.error("COMSOL connection lost permanently: %s", err)
        sys.exit(
            f"COMSOL server disconnected and could not recover.\n"
            f"All completed evaluations are saved in {run_dir / 'eval_cache.jsonl'}.\n"
            f"Resume with: mpa-ga run --resume {run_dir}"
        )
    except KeyboardInterrupt:
        log.warning("run interrupted by user (Ctrl+C); progress saved in %s", run_dir)
        sys.exit(130)
    except Exception:
        log.exception("fatal error during run in %s", run_dir)
        raise
    if a.plot:
        _plot(best, cfg, run_dir)
    log.info("best genes: %s", best["genes"])


def cmd_refine(a: argparse.Namespace) -> None:
    """Thực thi lệnh ``mpa-ga refine <ga_best.json>``: tinh chỉnh cục bộ kết quả đã lưu."""
    from .cache import EvalCache
    from .refine import refine

    best_path = Path(a.best)
    # Ưu tiên đọc lại config.json nằm cạnh ga_best.json nếu không truyền --config
    cfg = _resolve_config(a, best_path.parent / "config.json")
    _check_template(cfg)
    setup_logging(best_path.parent / "refine.log", a.verbose)
    cache = EvalCache(best_path.parent / "eval_cache.jsonl", cfg.ga.cache_round)
    src = load_json(best_path)
    try:
        refined = refine(np.asarray(src["x"]), cfg, cache=cache, run_dir=best_path.parent)
    except ComsolConnectionError as err:
        log.error("COMSOL connection lost permanently: %s", err)
        sys.exit(
            f"COMSOL server disconnected and could not recover.\n"
            f"Resume refine with: mpa-ga refine {best_path}"
        )
    except KeyboardInterrupt:
        log.warning("refine interrupted by user (Ctrl+C); cache saved in %s", best_path.parent)
        sys.exit(130)
    except Exception:
        log.exception("fatal error during refine for %s", best_path)
        raise
    refined["history"] = {**src.get("history", {}), **refined.get("history", {})}
    out = save_json(best_path.parent / "refine_best.json", refined)
    log.info("saved %s", out)


def cmd_verify(a: argparse.Namespace) -> None:
    """Thực thi lệnh ``mpa-ga verify <best.json>``: khớp CMT và chạy Monte Carlo dung sai."""
    from .verify import verify

    best_path = Path(a.best)
    cfg = _resolve_config(a, best_path.parent / "config.json")
    _check_template(cfg)
    setup_logging(best_path.parent / "verify.log", a.verbose)
    best = load_json(best_path)
    if not best["result"].get("ok"):
        sys.exit("best design has no valid result; nothing to verify")
    ckpt = best_path.parent / f"verify_{best_path.stem}_mc.jsonl"
    try:
        report = verify(np.asarray(best["x"]), best["result"], cfg, checkpoint=ckpt)
    except ComsolConnectionError as err:
        log.error("COMSOL connection lost permanently: %s", err)
        sys.exit(
            f"COMSOL server disconnected and could not recover.\n"
            f"Completed MC samples are saved in {ckpt}.\n"
            f"Resume verify with: mpa-ga verify {best_path}"
        )
    except KeyboardInterrupt:
        log.warning("verify interrupted by user (Ctrl+C); checkpoint saved in %s", ckpt)
        sys.exit(130)
    except Exception:
        log.exception("fatal error during verify for %s", best_path)
        raise
    out = save_json(best_path.parent / f"verify_{best_path.stem}.json", report)
    log.info("saved %s", out)


def _plot(best: dict[str, Any], cfg: Config, out_dir: Path) -> None:
    """Gọi module plotting vẽ phổ và hội tụ; cảnh báo nhẹ nếu chưa cài matplotlib."""
    try:
        from .plotting import plot_result
    except ImportError:  # pragma: no cover
        log.warning("matplotlib not installed: pip install .[plot]")
        return
    for p in plot_result(best, cfg, out_dir):
        log.info("saved %s", p)


def cmd_plot(a: argparse.Namespace) -> None:
    """Thực thi lệnh ``mpa-ga plot <best.json>``: vẽ lại đồ thị từ kết quả JSON."""
    best_path = Path(a.best)
    cfg = _resolve_config(a, best_path.parent / "config.json")
    setup_logging(verbose=a.verbose)
    _plot(load_json(best_path), cfg, best_path.parent)


# ---------------------------------------------------------------------------- tạo parser
def build_parser() -> argparse.ArgumentParser:
    """Khởi tạo bộ phân tích cú pháp lệnh chính và 5 lệnh con của ``mpa-ga``."""
    # argparse.ArgumentParser(): tạo parser chính của chương trình
    ap = argparse.ArgumentParser(
        prog="mpa-ga",
        description="GA inverse design of a dual-band MIM metamaterial absorber (COMSOL/MPh).",
    )
    # add_subparsers(required=True): bắt buộc người dùng chọn 1 trong các lệnh con
    sub = ap.add_subparsers(dest="command", required=True)

    # Lệnh con 1: build-template
    p = sub.add_parser("build-template", help="create geometry/material template in COMSOL")
    p.add_argument("--out", default="templates/absorber_template_geom.mph")
    p.add_argument("--cores", type=int)
    p.add_argument("-v", "--verbose", action="store_true")
    # set_defaults(func=...): gắn hàm xử lý tương ứng với lệnh con này
    p.set_defaults(func=cmd_build_template)

    # Lệnh con 2: run
    p = sub.add_parser("run", help="run the genetic algorithm")
    _add_common(p)
    p.add_argument("--gens", type=int, help="max generations")
    p.add_argument("--pop", type=int, help="population size")
    p.add_argument("--out-dir", help="base directory for run outputs")
    p.add_argument("--resume", type=Path, help="resume an interrupted runs/<timestamp> directory")
    p.add_argument("--refine", action="store_true", help="Nelder-Mead refinement after the GA")
    p.add_argument("--plot", action="store_true", help="save spectrum/convergence plots")
    p.set_defaults(func=cmd_run)

    # Lệnh con 3: refine
    p = sub.add_parser("refine", help="Nelder-Mead refinement of a saved design")
    p.add_argument("best", help="path to ga_best.json")
    _add_common(p)
    p.set_defaults(func=cmd_refine)

    # Lệnh con 4: verify
    p = sub.add_parser("verify", help="CMT fit + Monte Carlo tolerance study")
    p.add_argument("best", help="path to ga_best.json or refine_best.json")
    _add_common(p)
    p.add_argument("--samples", type=int, help="number of Monte Carlo samples")
    p.set_defaults(func=cmd_verify)

    # Lệnh con 5: plot
    p = sub.add_parser("plot", help="plot spectrum and convergence of a saved design")
    p.add_argument("best", help="path to ga_best.json or refine_best.json")
    _add_common(p)
    p.set_defaults(func=cmd_plot)
    return ap


def main(argv: list[str] | None = None) -> None:
    """Hàm vào chính: phân tích tham số ``argv`` và gọi hàm xử lý lệnh con tương ứng."""
    a = build_parser().parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
