"""Kiểm thử nạp cấu hình TOML (default 6–14 um & paper 2–6 um), lưới bước sóng và miền gen."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mpa_ga.config import load_config
from mpa_ga.genes import decode, gene_bounds, idx, literature_seeds, repair
from mpa_ga.geometry import build_shapes
from mpa_ga.spectrum import off_band_mask, wavelength_grid

ROOT = Path(__file__).resolve().parents[1]


def test_default_toml_lwir_6_14_um_grid_and_seeds() -> None:
    """default.toml dùng dải 6–14 um, mục tiêu đơn 10.0 um, cắt lưới gọn và 4 hạt giống khả thi."""
    cfg = load_config(ROOT / "configs/default.toml")

    assert cfg.target.targets == (10.0,)
    assert cfg.target.Q_ref == (20.0,)
    assert cfg.target.lam_min == 6.0
    assert cfg.target.lam_max == 14.0
    assert cfg.target.clip_grid is True
    assert cfg.comsol.max_reconnects == 2

    lam = wavelength_grid(cfg.target)
    assert len(lam) == 75
    assert lam.min() >= 6.0 - 1e-9
    assert lam.max() <= 14.0 + 1e-9
    # Vùng ngoài dải có điểm trong khoảng 6–8.5 um
    off = off_band_mask(lam, cfg.target)
    assert off.any()
    assert lam[off].min() == 6.0

    # Miền gen mở rộng cho dải 6–14 um
    lo, hi = gene_bounds(cfg.genes)
    assert lo[idx("P")] == 2000.0
    assert hi[idx("P")] == 5800.0

    # Toàn bộ 4 hạt giống trong default.toml phải hợp lệ sau repair
    seeds = literature_seeds(cfg.genes)
    assert len(seeds) == 4
    for s in seeds:
        xr = repair(s, cfg.geometry, cfg.genes)
        shapes = build_shapes(decode(xr, cfg.genes), cfg.geometry)
        assert shapes.feasible, f"seed infeasible: {shapes.info}"


def test_paper_preset_2_6_um_grid_and_seeds() -> None:
    """paper_2_6um.toml giữ nguyên thông số gốc của bài báo (2–6 um, mục tiêu 4.4/2.2 um)."""
    cfg = load_config(ROOT / "configs/paper_2_6um.toml")

    assert cfg.target.targets == (4.4, 2.2)
    assert cfg.target.lam_min == 2.0
    assert cfg.target.lam_max == 6.0
    lo, hi = gene_bounds(cfg.genes)
    assert lo[idx("P")] == 1000.0
    assert hi[idx("P")] == 2200.0

    lam = wavelength_grid(cfg.target)
    assert np.isclose(lam.min(), 1.98, atol=0.05)
    assert np.isclose(lam.max(), 6.0, atol=0.05)

    for s in literature_seeds(cfg.genes):
        xr = repair(s, cfg.geometry, cfg.genes)
        assert build_shapes(decode(xr, cfg.genes), cfg.geometry).feasible


def test_cli_set_overrides_wavelength_and_comsol_config() -> None:
    """Kiểm tra ghi đè --set cho targets, clip_grid, genes.P và comsol.max_reconnects."""
    cfg = load_config(
        ROOT / "configs/default.toml",
        sets=[
            "target.targets=[10.0, 6.0]",
            "target.Q_ref=[20.0, 20.0]",
            "target.clip_grid=false",
            "genes.P=[1800.0, 5500.0]",
            "comsol.max_reconnects=4",
            "ga.pm=0.1",
        ],
    )
    assert cfg.target.targets == (10.0, 6.0)
    assert cfg.target.clip_grid is False
    assert cfg.genes.P == (1800.0, 5500.0)
    assert cfg.comsol.max_reconnects == 4
    assert cfg.ga.pm == 0.1

    lam = wavelength_grid(cfg.target)
    # Khi clip_grid=false, vùng ±10% quanh 6.0 um mở rộng xuống 5.4 um
    assert lam.min() < 6.0
    assert np.isclose(lam.min(), 5.4, atol=0.02)


def test_single_target_fitness_and_ga_csv_columns(tmp_path: Path) -> None:
    """Mục tiêu đơn 10.0 um: fitness() không IndexError và ga_log.csv ghi đúng cột A_t1, Q1."""
    import csv
    import math

    from mpa_ga.ga import GeneticAlgorithm
    from mpa_ga.spectrum import fitness

    cfg = load_config(ROOT / "configs/default.toml")
    cfg.run.mock = True
    cfg.run.workers = 1
    cfg.run.save_plots = "none"
    cfg.run.save_mph = "none"
    cfg.target.grid_stride = 4
    cfg.ga.pop = 3
    cfg.ga.gens = 1
    cfg.ga.early_stop = False

    lam = wavelength_grid(cfg.target)
    # Phổ Lorentzian giả lập đỉnh tại 10.0 um, A=1, FWHM=0.5 (Q=20)
    A = 1.0 / (1.0 + ((lam - 10.0) / 0.25) ** 2)
    fr = fitness(lam, A, cfg.target)
    assert len(fr.mets) == 1
    expected_f0 = fr.mets[0]["A_t"] * (1.0 - math.exp(-fr.mets[0]["Q"] / 20.0))
    assert np.isclose(fr.F, expected_f0 - cfg.target.alpha_off * fr.A_off, atol=1e-9)

    best = GeneticAlgorithm(cfg, tmp_path).run()
    assert len(best["result"]["mets"]) == 1
    with open(tmp_path / "ga_log.csv", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert "A_t1" in rows[0] and "Q1" in rows[0]
    assert "A_t2" not in rows[0] and "Q2" not in rows[0]
    assert len(rows) == 4  # 1 header + 3 cá thể top-k


def test_threshold_check_balance_toggle() -> None:
    """default.toml chỉ kiểm tra điều kiện 1, 2, 3, 5 (bỏ balance); paper preset vẫn kiểm tra."""
    from mpa_ga.spectrum import meets_thresholds

    cfg_default = load_config(ROOT / "configs/default.toml")
    cfg_paper = load_config(ROOT / "configs/paper_2_6um.toml")
    assert cfg_default.threshold.check_balance is False
    assert cfg_paper.threshold.check_balance is True

    sample = {
        "ok": True,
        "mets": [{"A_t": 0.95, "detune": 0.05, "Q": 15.0}],
        "A_off": 0.10,
        "balance": 0.20,  # cố tình vượt balance_max=0.02
    }
    passed, failed = meets_thresholds(sample, cfg_default.target, cfg_default.threshold)
    assert passed is True and failed == []

    cfg_default.threshold.check_balance = True
    passed2, failed2 = meets_thresholds(sample, cfg_default.target, cfg_default.threshold)
    assert passed2 is False and any("balance=" in m for m in failed2)
