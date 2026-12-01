"""Wavelength grid, spectral metrics (Eq. 17), fitness (Eqs. 18-19) and acceptance (Table 4)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import TargetConfig, ThresholdConfig

C0 = 299_792_458.0  # speed of light [m/s]


def wavelength_grid(tc: TargetConfig) -> np.ndarray:
    """Non-uniform grid [um]: dense +/-3 %, medium +/-10 % around targets, sparse 2-6 um."""
    segs = []
    for lt in tc.targets:
        segs.append(np.arange(lt * 0.97, lt * 1.03, lt * 0.002))  # dense
        segs.append(np.arange(lt * 0.90, lt * 1.10, lt * 0.01))  # medium
    segs.append(np.arange(2.0, 6.0001, 0.1))  # sparse
    return np.unique(np.round(np.concatenate(segs), 4))


def band_metrics(lam: np.ndarray, A: np.ndarray, lt: float, win_rel: float) -> dict[str, float]:
    """Peak position, absorption at target, FWHM and Q inside window W_k (Eq. 17)."""
    sel = (lam >= lt * (1 - win_rel)) & (lam <= lt * (1 + win_rel))
    l, a = lam[sel], A[sel]
    a_t = float(np.interp(lt, lam, A))
    if l.size < 2:  # fix: guard against an empty window (not in the paper's listing)
        fw = 2 * win_rel * lt
        return dict(A_t=a_t, A_pk=a_t, l_pk=lt, fwhm=fw, Q=lt / fw, detune=0.0)
    i = int(np.argmax(a))
    a_pk, l_pk = a[i], l[i]
    half = a_pk / 2

    def cross(j_range: range) -> float | None:
        for j in j_range:
            if a[j] < half:
                k = j + 1 if j_range.step == -1 else j - 1
                return float(l[j] + (half - a[j]) * (l[k] - l[j]) / (a[k] - a[j]))
        return None

    lo = cross(range(i, -1, -1))
    hi = cross(range(i, len(a)))
    # no half-maximum point inside the window -> penalise as a broad peak (0.16 * lambda_k)
    fwhm = (hi - lo) if (lo is not None and hi is not None) else 2 * win_rel * lt
    return dict(
        A_t=a_t,
        A_pk=float(a_pk),
        l_pk=float(l_pk),
        fwhm=float(fwhm),
        Q=float(l_pk / fwhm),
        detune=float(abs(l_pk - lt)),
    )


def off_band_mask(lam: np.ndarray, tc: TargetConfig) -> np.ndarray:
    """Omega_off of Eq. (19)."""
    off = np.ones_like(lam, bool)
    for lt, Qr in zip(tc.targets, tc.Q_ref, strict=True):
        off &= np.abs(lam - lt) > 3 * lt / Qr
    return off


@dataclass
class FitnessResult:
    F: float
    mets: list[dict[str, float]]
    A_off: float


def fitness(lam: np.ndarray, A: np.ndarray, tc: TargetConfig) -> FitnessResult:
    """F(x) = sqrt(f1 f2) - alpha * mean(A_off), f_k = A_k (1 - exp(-Q_k / Q_ref,k))."""
    mets, f = [], []
    for lt, Qr in zip(tc.targets, tc.Q_ref, strict=True):
        m = band_metrics(lam, A, lt, tc.win_rel)
        mets.append(m)
        f.append(m["A_t"] * (1 - math.exp(-m["Q"] / Qr)))
    off = off_band_mask(lam, tc)
    A_off = float(A[off].mean()) if off.any() else 0.0
    F = math.sqrt(max(f[0], 0) * max(f[1], 0)) - tc.alpha_off * A_off
    return FitnessResult(F=F, mets=mets, A_off=A_off)


def meets_thresholds(
    result: dict[str, Any], tc: TargetConfig, th: ThresholdConfig
) -> tuple[bool, list[str]]:
    """Check the 'threshold' column of Table 4 that can be computed from a spectrum.

    Returns (passed, list_of_failed_criteria). Angle robustness and fabrication tolerance
    are checked separately (``mpa-ga verify``).
    """
    if not result.get("ok"):
        return False, ["infeasible or failed"]
    failed: list[str] = []
    for k, (lt, m) in enumerate(zip(tc.targets, result["mets"], strict=True), start=1):
        if m["A_t"] < th.A_min:
            failed.append(f"A(lambda{k})={m['A_t']:.3f} < {th.A_min}")
        if m["detune"] / lt > th.detune_rel_max:
            failed.append(f"detune{k}={m['detune'] / lt:.2%} > {th.detune_rel_max:.0%}")
        if m["Q"] < th.Q_min:
            failed.append(f"Q{k}={m['Q']:.1f} < {th.Q_min}")
    if result["A_off"] > th.A_off_max:
        failed.append(f"A_off={result['A_off']:.3f} > {th.A_off_max}")
    if result.get("balance", 0.0) > th.balance_max:
        failed.append(f"balance={result['balance']:.3f} > {th.balance_max}")
    return not failed, failed
