"""Vẽ đồ thị phổ hấp thụ A(λ), mặt cắt 2D hình học và đường hội tụ GA (cần matplotlib)."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry.base import BaseGeometry

from .config import Config
from .genes import Design, decode
from .geometry import Shapes, build_shapes
from .io import save_json
from .spectrum import off_band_mask

log = logging.getLogger(__name__)

_VALID_SAVE_MODES = {"all", "best", "none"}


def normalize_save_mode(mode: str, field_name: str) -> str:
    """Chuẩn hoá và kiểm tra chế độ lưu ('all', 'best', 'none')."""
    val = str(mode).strip().lower()
    if val not in _VALID_SAVE_MODES:
        raise ValueError(
            f"Invalid {field_name}={mode!r}; expected one of {sorted(_VALID_SAVE_MODES)}"
        )
    return val


def format_score_tag(score: float) -> str:
    """Định dạng điểm F để gắn vào tên thư mục, ví dụ ``F+0.0832`` hoặc ``F-0.0312``."""
    return f"F{score:+.4f}"


def _iter_polygons(geoms: list[BaseGeometry]):
    """Duyệt đệ quy mọi Polygon hợp lệ (bỏ qua phần tử rỗng hoặc suy biến)."""
    for g in geoms:
        if g is None or g.is_empty:
            continue
        if g.geom_type == "Polygon":
            yield g
        elif hasattr(g, "geoms"):
            yield from _iter_polygons(list(g.geoms))


def _ring_path_parts(ring, reverse: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Chuyển một vòng toạ độ Shapely thành mảng (vertices, codes) cho matplotlib Path."""
    from matplotlib.path import Path as MplPath

    coords = np.asarray(ring.coords, dtype=float)
    if reverse:
        coords = coords[::-1]
    codes = np.full(len(coords), MplPath.LINETO, dtype=np.uint8)
    codes[0] = MplPath.MOVETO
    codes[-1] = MplPath.CLOSEPOLY
    return coords, codes


def plot_geometry(d: Design, shapes: Shapes, out_path: Path, title: str | None = None) -> Path:
    """Vẽ mặt cắt 2D hình học ô đơn vị (top-view) trên khung P×P và lưu ra ``out_path``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import PathPatch, Rectangle
    from matplotlib.path import Path as MplPath

    out_path.parent.mkdir(parents=True, exist_ok=True)
    P = float(d["P"])
    half = P / 2.0

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    # Vẽ khung biên ô đơn vị [-P/2, P/2] x [-P/2, P/2]
    ax.add_patch(
        Rectangle(
            (-half, -half),
            P,
            P,
            facecolor="#f4f6f8",
            edgecolor="#334155",
            lw=1.2,
            ls="--",
            zorder=1,
        )
    )

    # Vẽ từng đa giác kim loại (hỗ trợ khoét lỗ interior chuẩn xác bằng compound Path)
    for poly in _iter_polygons(shapes.polygons):
        ext_v, ext_c = _ring_path_parts(poly.exterior, reverse=False)
        verts = [ext_v]
        codes = [ext_c]
        # Nếu exterior ngược chiều kim đồng hồ thì đảo lỗ sang cùng chiều để tạo lỗ rỗng
        ext_ccw = poly.exterior.is_ccw
        for hole in poly.interiors:
            hole_v, hole_c = _ring_path_parts(hole, reverse=(hole.is_ccw == ext_ccw))
            verts.append(hole_v)
            codes.append(hole_c)
        patch = PathPatch(
            MplPath(np.concatenate(verts), np.concatenate(codes)),
            facecolor="#d97706",
            edgecolor="#78350f",
            lw=1.1,
            alpha=0.92,
            zorder=2,
        )
        ax.add_patch(patch)

    pad = 0.08 * P
    ax.set_xlim(-half - pad, half + pad)
    ax.set_ylim(-half - pad, half + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.25, ls=":")
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("y (nm)")

    info = shapes.info or {}
    fill = info.get("fill")
    gap = info.get("gap_cell")
    subtitle = (
        f"P={P:.0f} nm | t_m={d['t_m']:.0f} nm | R_o={d['R_o']:.0f} | w_r={d['w_r']:.0f} | "
        f"R_i={d['R_i']:.0f}"
    )
    if fill is not None and gap is not None:
        subtitle += f"\nfill={fill * 100:.1f}% | gap={gap:.0f} nm | m_o={d['m_o']}, m_i={d['m_i']}"
    ax.set_title(title or subtitle, fontsize=9.5)
    if title:
        ax.text(
            0.5,
            0.02,
            subtitle.replace("\n", " | "),
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=7.5,
            bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#cbd5e1", "alpha": 0.9},
        )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_spectrum(
    r: dict[str, Any], cfg: Config, out_path: Path, title: str | None = None
) -> Path | None:
    """Vẽ phổ hấp thụ A(λ) cho một kết quả đánh giá ``r`` và lưu ra ``out_path``."""
    spec = r.get("spectrum")
    if not spec:
        return None

    import matplotlib

    # Đặt backend "Agg" để vẽ và lưu file ảnh không cần mở cửa sổ giao diện (headless)
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    lam, A_Q, A_S = (np.asarray(spec[k]) for k in ("lam", "A_Q", "A_S"))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    off = off_band_mask(lam, cfg.target)
    # ax.fill_between(): tô xám các miền tính hấp thụ ngoài dải Ω_off
    ax.fill_between(lam, 0, 1, where=off, color="0.92", step="mid", label="off-band region")
    # Vẽ đường A_Q (nét liền) và 1 - R (nét đứt) để đối chiếu cân bằng năng lượng
    ax.plot(lam, A_Q, "-", lw=1.8, label=r"$A_Q$ (Joule loss)")
    ax.plot(lam, A_S, "--", lw=1.0, label=r"$1-R$")
    # ax.axhline(): vẽ đường ngang biểu diễn ngưỡng A_min
    ax.axhline(cfg.threshold.A_min, color="k", ls=":", lw=0.8, label=f"A = {cfg.threshold.A_min}")
    for lt, m in zip(cfg.target.targets, r.get("mets", []), strict=False):
        # ax.axvline(): kẻ vạch đứng tại bước sóng mục tiêu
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
        title=title or f"Best design  F = {r['F']:.4f}",
    )
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_individual_artifacts(
    out_dir: Path,
    x: np.ndarray,
    r: dict[str, Any],
    cfg: Config,
    *,
    save_plots: bool = True,
    mph_src: Path | None = None,
    copy_mph: bool = True,
    label: str | None = None,
) -> Path | None:
    """Lưu trọn bộ kết quả của một cá thể vào ``out_dir``:
    ``summary.json``, ``geom.png``, ``spectrum.png`` và ``model.mph`` (nếu có).

    Trả về đường dẫn ``model.mph`` đã lưu (nếu có), ngược lại ``None``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    d = decode(x, cfg.genes)
    summary: dict[str, Any] = {
        "label": label,
        "F": r.get("F"),
        "ok": r.get("ok", False),
        "A_off": r.get("A_off"),
        "balance": r.get("balance"),
        "t": r.get("t"),
        "mets": r.get("mets"),
        "info": r.get("info"),
        "genes": d,
        "x": np.asarray(x, dtype=float).tolist(),
    }
    save_json(out_dir / "summary.json", summary)

    if save_plots and r.get("ok"):
        try:
            shapes = build_shapes(d, cfg.geometry)
            tag = f"{label}  " if label else ""
            plot_geometry(
                d,
                shapes,
                out_dir / "geom.png",
                title=f"{tag}F = {r['F']:+.4f}  (P={d['P']:.0f} nm)",
            )
            plot_spectrum(
                r,
                cfg,
                out_dir / "spectrum.png",
                title=f"{tag}F = {r['F']:+.4f}  (A_off = {r.get('A_off', 0.0):.3f})",
            )
        except Exception as err:  # noqa: BLE001 - thiếu matplotlib/lỗi vẽ không được làm dừng COMSOL
            log.warning("Could not save plots for %s: %s", out_dir.name, err)

    saved_mph: Path | None = None
    if mph_src is not None and mph_src.is_file():
        dst = out_dir / "model.mph"
        try:
            if mph_src.resolve() != dst.resolve():
                if copy_mph:
                    shutil.copy2(mph_src, dst)
                else:
                    shutil.move(str(mph_src), str(dst))
            saved_mph = dst
        except OSError as err:
            log.warning("Could not save model.mph for %s: %s", out_dir.name, err)
    return saved_mph


def plot_result(best: dict[str, Any], cfg: Config, out_dir: Path) -> list[Path]:
    """Xuất ``spectrum.png`` và ``convergence.png`` (nếu có dữ liệu) vào ``out_dir``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    r = best["result"]
    spec_path = plot_spectrum(r, cfg, out_dir / "spectrum.png")
    if spec_path is not None:
        paths.append(spec_path)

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
