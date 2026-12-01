"""Plots of the best spectrum and GA convergence (requires matplotlib: pip install .[plot])."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .config import Config
from .spectrum import off_band_mask


def plot_result(best: dict[str, Any], cfg: Config, out_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    r = best["result"]
    spec = r.get("spectrum")

    if spec:
        lam, A_Q, A_S = (np.asarray(spec[k]) for k in ("lam", "A_Q", "A_S"))
        fig, ax = plt.subplots(figsize=(8, 4.5))
        off = off_band_mask(lam, cfg.target)
        ax.fill_between(lam, 0, 1, where=off, color="0.92", step="mid", label="off-band region")
        ax.plot(lam, A_Q, "-", lw=1.8, label=r"$A_Q$ (Joule loss)")
        ax.plot(lam, A_S, "--", lw=1.0, label=r"$1-R$")
        ax.axhline(
            cfg.threshold.A_min, color="k", ls=":", lw=0.8, label=f"A = {cfg.threshold.A_min}"
        )
        for lt, m in zip(cfg.target.targets, r["mets"], strict=True):
            ax.axvline(lt, color="r", lw=0.8, alpha=0.6)
            ax.annotate(
                f"A={m['A_t']:.2f}\nQ={m['Q']:.1f}",
                (lt, min(m["A_pk"], 0.95)),
                xytext=(5, -25),
                textcoords="offset points",
                fontsize=8,
            )
        ax.set(
            xlabel=r"Wavelength $\lambda$ ($\mu$m)",
            ylabel="Absorptance A",
            ylim=(0, 1.02),
            title=f"Best design  F = {r['F']:.4f}",
        )
        ax.legend(fontsize=8, loc="upper right")
        fig.tight_layout()
        p = out_dir / "spectrum.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths.append(p)

    hist = best.get("history", {})
    if hist.get("best"):
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(hist["best"], "o-", label="best F")
        if hist.get("mean"):
            ax.plot(hist["mean"], "s--", ms=3, label="mean F")
        ax.set(xlabel="Generation", ylabel="Fitness F", title="GA convergence")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        p = out_dir / "convergence.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths.append(p)
    return paths
