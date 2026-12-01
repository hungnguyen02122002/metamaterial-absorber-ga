"""Command-line interface: ``mpa-ga <command> ...`` (or ``python -m mpa_ga ...``)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .config import Config, load_config
from .io import load_json, new_run_dir, save_json, setup_logging

log = logging.getLogger("mpa_ga")

DEFAULT_CONFIG = Path("configs/default.toml")


# ---------------------------------------------------------------------------- helpers
def _add_common(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("configuration (CLI overrides the config file)")
    g.add_argument("--config", type=Path, help="TOML config file (default: configs/default.toml)")
    g.add_argument(
        "--set",
        dest="sets",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="override any config key, repeatable (e.g. --set ga.pop=48)",
    )
    g.add_argument("--mock", action="store_true", default=None, help="CMT surrogate, no COMSOL")
    g.add_argument("--template", help="finished COMSOL template (.mph)")
    g.add_argument("--workers", type=int, help="parallel COMSOL sessions")
    g.add_argument("--cores", type=int, help="cores per COMSOL session")
    g.add_argument("--seed", type=int)
    g.add_argument("-v", "--verbose", action="store_true")


def _resolve_config(a: argparse.Namespace, fallback: Path | None = None) -> Config:
    path = a.config
    if path is None and fallback is not None and fallback.is_file():
        path = fallback
    if path is None and DEFAULT_CONFIG.is_file():
        path = DEFAULT_CONFIG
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
    if not cfg.run.mock and not Path(cfg.run.template).is_file():
        sys.exit(
            f"COMSOL template not found: {cfg.run.template}\n"
            "Run `mpa-ga build-template`, finish physics/mesh/study in the GUI (README), "
            "or use --mock to test the pipeline."
        )


# ---------------------------------------------------------------------------- commands
def cmd_build_template(a: argparse.Namespace) -> None:
    from .template import build_template

    setup_logging(verbose=a.verbose)
    build_template(a.out, cores=a.cores or 1)


def cmd_run(a: argparse.Namespace) -> None:
    from .ga import GeneticAlgorithm

    cfg = _resolve_config(a)
    _check_template(cfg)
    run_dir = new_run_dir(cfg.run.out_dir, "mock" if cfg.run.mock else "")
    setup_logging(run_dir / "run.log", a.verbose)
    save_json(run_dir / "config.json", cfg.to_dict())
    log.info("run directory: %s", run_dir)

    best = GeneticAlgorithm(cfg, run_dir).run()
    if a.refine:
        from .refine import refine

        refined = refine(np.asarray(best["x"]), cfg)
        save_json(run_dir / "refine_best.json", refined)
        best = refined if refined["result"]["F"] >= best["result"]["F"] else best
    if a.plot:
        _plot(best, cfg, run_dir)
    log.info("best genes: %s", best["genes"])


def cmd_refine(a: argparse.Namespace) -> None:
    from .refine import refine

    best_path = Path(a.best)
    cfg = _resolve_config(a, best_path.parent / "config.json")
    _check_template(cfg)
    setup_logging(best_path.parent / "refine.log", a.verbose)
    refined = refine(np.asarray(load_json(best_path)["x"]), cfg)
    out = save_json(best_path.parent / "refine_best.json", refined)
    log.info("saved %s", out)


def cmd_verify(a: argparse.Namespace) -> None:
    from .verify import verify

    best_path = Path(a.best)
    cfg = _resolve_config(a, best_path.parent / "config.json")
    _check_template(cfg)
    setup_logging(best_path.parent / "verify.log", a.verbose)
    best = load_json(best_path)
    if not best["result"].get("ok"):
        sys.exit("best design has no valid result; nothing to verify")
    report = verify(np.asarray(best["x"]), best["result"], cfg)
    out = save_json(best_path.parent / f"verify_{best_path.stem}.json", report)
    log.info("saved %s", out)


def _plot(best: dict[str, Any], cfg: Config, out_dir: Path) -> None:
    try:
        from .plotting import plot_result
    except ImportError:  # pragma: no cover
        log.warning("matplotlib not installed: pip install .[plot]")
        return
    for p in plot_result(best, cfg, out_dir):
        log.info("saved %s", p)


def cmd_plot(a: argparse.Namespace) -> None:
    best_path = Path(a.best)
    cfg = _resolve_config(a, best_path.parent / "config.json")
    setup_logging(verbose=a.verbose)
    _plot(load_json(best_path), cfg, best_path.parent)


# ---------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="mpa-ga",
        description="GA inverse design of a dual-band MIM metamaterial absorber (COMSOL/MPh).",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build-template", help="create geometry/material template in COMSOL")
    p.add_argument("--out", default="templates/absorber_template_geom.mph")
    p.add_argument("--cores", type=int)
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=cmd_build_template)

    p = sub.add_parser("run", help="run the genetic algorithm")
    _add_common(p)
    p.add_argument("--gens", type=int, help="max generations")
    p.add_argument("--pop", type=int, help="population size")
    p.add_argument("--out-dir", help="base directory for run outputs")
    p.add_argument("--refine", action="store_true", help="Nelder-Mead refinement after the GA")
    p.add_argument("--plot", action="store_true", help="save spectrum/convergence plots")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("refine", help="Nelder-Mead refinement of a saved design")
    p.add_argument("best", help="path to ga_best.json")
    _add_common(p)
    p.set_defaults(func=cmd_refine)

    p = sub.add_parser("verify", help="CMT fit + Monte Carlo tolerance study")
    p.add_argument("best", help="path to ga_best.json or refine_best.json")
    _add_common(p)
    p.add_argument("--samples", type=int, help="number of Monte Carlo samples")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("plot", help="plot spectrum and convergence of a saved design")
    p.add_argument("best", help="path to ga_best.json or refine_best.json")
    _add_common(p)
    p.set_defaults(func=cmd_plot)
    return ap


def main(argv: list[str] | None = None) -> None:
    a = build_parser().parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
