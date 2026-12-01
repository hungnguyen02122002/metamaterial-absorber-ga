"""Configuration dataclasses, TOML loading and CLI overrides."""

from __future__ import annotations

import ast
import json
import tomllib
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any


@dataclass
class RunConfig:
    template: str = "templates/absorber_template_geom.mph"
    workers: int = 1
    cores: int = 1
    mock: bool = False
    seed: int = 1
    out_dir: str = "runs"


@dataclass
class TargetConfig:
    targets: tuple[float, ...] = (4.4, 2.2)
    Q_ref: tuple[float, ...] = (20.0, 20.0)
    win_rel: float = 0.08
    alpha_off: float = 0.5


@dataclass
class GeometryConfig:
    w_min: float = 100.0
    g_min: float = 100.0
    n_theta: int = 96
    open_ratio_min: float = 0.97
    R_i_min: float = 50.0


@dataclass
class GAConfig:
    pop: int = 32
    gens: int = 30
    n_elite: int = 2
    p_cx: float = 0.9
    eta_cx: float = 15.0
    eta_mut: float = 20.0
    tour_k: int = 3
    immigrant_frac: float = 0.10
    stall_gens: int = 8
    stall_tol: float = 1e-3
    cache_round: int = 1
    early_stop: bool = True


@dataclass
class ThresholdConfig:
    A_min: float = 0.90
    detune_rel_max: float = 0.01
    Q_min: float = 10.0
    A_off_max: float = 0.15
    balance_max: float = 0.02


@dataclass
class RefineConfig:
    max_eval: int = 40
    init_step: float = 0.05


@dataclass
class VerifyConfig:
    mc_samples: int = 50
    tol_nm: float = 10.0
    td_rel: float = 0.05
    gam_scale: tuple[float, float] = (1.0, 3.0)
    pass_frac: float = 0.90
    cmt_ratio: tuple[float, float] = (0.8, 1.25)


@dataclass
class Config:
    run: RunConfig = field(default_factory=RunConfig)
    target: TargetConfig = field(default_factory=TargetConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    ga: GAConfig = field(default_factory=GAConfig)
    threshold: ThresholdConfig = field(default_factory=ThresholdConfig)
    refine: RefineConfig = field(default_factory=RefineConfig)
    verify: VerifyConfig = field(default_factory=VerifyConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _coerce(value: Any, current: Any) -> Any:
    """Coerce a TOML/CLI value to the type of the current default."""
    if isinstance(current, tuple):
        return tuple(value)
    if isinstance(current, bool):
        return bool(value)
    if isinstance(current, int) and not isinstance(value, bool):
        return int(value)
    if isinstance(current, float):
        return float(value)
    return value


def _apply(cfg: Config, section: str, key: str, value: Any) -> None:
    sub = getattr(cfg, section, None)
    if sub is None or not is_dataclass(sub):
        raise KeyError(f"unknown config section [{section}]")
    names = {f.name for f in fields(sub)}
    if key not in names:
        raise KeyError(f"unknown config key {section}.{key}")
    setattr(sub, key, _coerce(value, getattr(sub, key)))


def _parse_literal(text: str) -> Any:
    low = text.strip().lower()
    if low in ("true", "false"):
        return low == "true"
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def load_config(
    path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
    sets: list[str] | None = None,
) -> Config:
    """Build a Config from defaults <- TOML/JSON file <- ``--set a.b=v`` <- explicit overrides.

    ``overrides`` maps dotted keys (``"ga.gens"``) to values; ``None`` values are skipped
    so that unset CLI options do not clobber the file.
    """
    cfg = Config()
    if path:
        path = Path(path)
        if path.suffix.lower() == ".json":  # resolved config saved in a run directory
            data = json.loads(path.read_text(encoding="utf-8"))
        else:
            with open(path, "rb") as fh:
                data = tomllib.load(fh)
        for section, table in data.items():
            for key, value in table.items():
                _apply(cfg, section, key, value)
    for item in sets or []:
        dotted, _, raw = item.partition("=")
        section, _, key = dotted.strip().partition(".")
        _apply(cfg, section, key, _parse_literal(raw))
    for dotted, value in (overrides or {}).items():
        if value is None:
            continue
        section, _, key = dotted.partition(".")
        _apply(cfg, section, key, value)
    return cfg
