"""Post-optimisation verification (Section 9, Table 6).

Automated here:
  * CMT fit of Eq. (9) around each peak -> gamma_r, gamma_a, Q;
  * Monte Carlo fabrication tolerance (+/-10 nm on R_o, w_r, R_i; +/-5 % on t_d;
    s_gamma in [1, 3]).
Mesh convergence, angle/polarisation sweeps and field maps require extra studies in the
COMSOL template and are listed in the report as manual steps.
"""

from __future__ import annotations

import logging
import math
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
from scipy.optimize import curve_fit

from .config import Config
from .evaluation import init_worker, worker_evaluate
from .genes import HI, LO, idx
from .spectrum import band_metrics, meets_thresholds

log = logging.getLogger(__name__)

MANUAL_CHECKS = [
    "Mesh convergence: halve hmax twice; delta lambda_pk < 2 nm, delta A < 0.005",
    "Energy balance: compare A_Q with 1 - R for lambda > P (balance in result)",
    "Angle/polarisation: theta = 0-60 deg, TE and TM; A(lambda_k, theta <= 30 deg) >= 0.80",
    "Field maps |H| and Qh at both peaks: MP (field in spacer) or SPP (field at air surface)",
]


def _cmt(w: np.ndarray, w0: float, gr: float, ga: float) -> np.ndarray:
    return 4 * gr * ga / ((w - w0) ** 2 + (gr + ga) ** 2)


def cmt_fit(lam: np.ndarray, A: np.ndarray, lt: float, win_rel: float) -> dict[str, Any]:
    """Fit Eq. (9) in angular frequency (units of 2*pi/um) inside the window around ``lt``.

    Eq. (9) is symmetric in gamma_r <-> gamma_a, so a reflection-only spectrum cannot tell
    under- from over-coupling; the reported ratio is min/max (<= 1). Use the phase of r or a
    t_d sweep to resolve which one is which.
    """
    sel = (lam >= lt * (1 - win_rel)) & (lam <= lt * (1 + win_rel))
    w, a = 2 * np.pi / lam[sel], A[sel]
    m = band_metrics(lam, A, lt, win_rel)
    w0 = 2 * np.pi / m["l_pk"]
    g_tot = 0.5 * w0 / max(m["Q"], 1e-3)  # FWHM in omega = 2 (gr + ga)
    a_max = min(max(m["A_pk"], 1e-3), 0.999)
    rho = (1 - math.sqrt(1 - a_max)) / (1 + math.sqrt(1 - a_max))  # A_max = 4 rho / (1 + rho)^2
    p0 = [w0, g_tot * rho / (1 + rho), g_tot / (1 + rho)]
    try:
        (w0f, gr, ga), _ = curve_fit(
            _cmt,
            w,
            a,
            p0=p0,
            bounds=([w.min(), 1e-6, 1e-6], [w.max(), np.inf, np.inf]),
            maxfev=20000,
        )
    except (RuntimeError, ValueError) as e:
        return dict(ok=False, error=str(e))
    ratio = min(gr, ga) / max(gr, ga)
    return dict(
        ok=True,
        lam0=float(2 * np.pi / w0f),
        gamma_1=float(gr),
        gamma_2=float(ga),
        ratio=float(ratio),
        Q=float(w0f / (2 * (gr + ga))),
        A_max=float(4 * gr * ga / (gr + ga) ** 2),
    )


def _perturb(rng: np.random.Generator, x: np.ndarray, cfg: Config) -> np.ndarray:
    v = cfg.verify
    xp = x.copy()
    for name in ("R_o", "w_r", "R_i"):
        if name == "R_i" and x[idx(name)] == 0.0:
            continue  # no pistil
        xp[idx(name)] += rng.uniform(-v.tol_nm, v.tol_nm)
    xp[idx("t_d")] *= 1 + rng.uniform(-v.td_rel, v.td_rel)
    return np.clip(xp, LO, HI)  # no geometric repair: keep the perturbed design as-is


def verify(x: np.ndarray, nominal: dict[str, Any], cfg: Config) -> dict[str, Any]:
    """Run CMT fits on the nominal spectrum and a Monte Carlo tolerance study."""
    tc, v = cfg.target, cfg.verify
    report: dict[str, Any] = {"manual_checks": MANUAL_CHECKS}

    # --- CMT fit -----------------------------------------------------------------
    spec = nominal.get("spectrum")
    if spec:
        lam, A = np.asarray(spec["lam"]), np.asarray(spec["A_Q"])
        fits = []
        for lt in tc.targets:
            f = cmt_fit(lam, A, lt, tc.win_rel)
            if f.get("ok"):
                f["passed"] = v.cmt_ratio[0] <= f["ratio"] <= v.cmt_ratio[1]
            fits.append(f)
        report["cmt"] = fits

    # --- Monte Carlo tolerance -------------------------------------------------
    rng = np.random.default_rng(cfg.run.seed + 1000)
    samples = [_perturb(rng, np.asarray(x, float), cfg) for _ in range(v.mc_samples)]
    extras = [{"gam_scale": float(rng.uniform(*v.gam_scale))} for _ in range(v.mc_samples)]
    fwhm0 = [m["fwhm"] for m in nominal["mets"]]
    lpk0 = [m["l_pk"] for m in nominal["mets"]]
    rows, n_pass = [], 0
    with ProcessPoolExecutor(cfg.run.workers, initializer=init_worker, initargs=(cfg,)) as ex:
        for k, (xp, ext, r) in enumerate(
            zip(samples, extras, ex.map(worker_evaluate, samples, extras), strict=True)
        ):
            ok_th, failed = meets_thresholds(r, tc, cfg.threshold)
            shifts = (
                [abs(m["l_pk"] - l0) for m, l0 in zip(r["mets"], lpk0, strict=True)]
                if r.get("ok")
                else [math.inf] * len(tc.targets)
            )
            ok_shift = all(s <= fw for s, fw in zip(shifts, fwhm0, strict=True))
            passed = ok_th and ok_shift
            n_pass += passed
            rows.append(
                dict(
                    x=xp.tolist(),
                    gam_scale=ext["gam_scale"],
                    F=r["F"],
                    shifts_um=shifts,
                    passed=passed,
                    failed=failed,
                )
            )
            log.info("MC %2d/%d  F = %.4f  passed = %s", k + 1, v.mc_samples, r["F"], passed)
    frac = n_pass / max(v.mc_samples, 1)
    report["monte_carlo"] = dict(
        n=v.mc_samples, pass_fraction=frac, passed=frac >= v.pass_frac, samples=rows
    )
    log.info(
        "Monte Carlo pass fraction = %.0f %% (required %.0f %%)", 100 * frac, 100 * v.pass_frac
    )
    return report
