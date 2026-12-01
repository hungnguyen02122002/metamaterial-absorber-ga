"""Main GA loop (Section 7, Fig. 8)."""

from __future__ import annotations

import csv
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from .config import Config
from .evaluation import F_INFEASIBLE, init_worker, worker_evaluate
from .genes import N_GENES, NAMES, decode, latin_hypercube, literature_seeds, repair
from .io import save_json
from .operators import poly_mutation, sbx, tournament
from .spectrum import meets_thresholds

log = logging.getLogger(__name__)

CSV_HEADER = ["gen", "rank", "F", *NAMES, "A_t1", "Q1", "A_t2", "Q2", "A_off", "balance"]


class GeneticAlgorithm:
    """Real-coded GA with elitism, immigration, Lamarckian repair and a result cache."""

    def __init__(self, cfg: Config, run_dir: Path) -> None:
        self.cfg = cfg
        self.run_dir = run_dir
        self.rng = np.random.default_rng(cfg.run.seed)
        self.pm = 1.0 / N_GENES
        self.cache: dict[tuple[float, ...], dict[str, Any]] = {}
        self.n_sim = 0

    # ------------------------------------------------------------------ helpers
    def _key(self, x: np.ndarray) -> tuple[float, ...]:
        return tuple(float(v) for v in np.round(x, self.cfg.ga.cache_round))

    def _evaluate(self, ex: ProcessPoolExecutor, pop: np.ndarray) -> list[dict[str, Any]]:
        keys = [self._key(x) for x in pop]
        todo = [k for k in dict.fromkeys(keys) if k not in self.cache]
        for k, r in zip(todo, ex.map(worker_evaluate, [np.array(k) for k in todo]), strict=True):
            self.cache[k] = r
            if r["F"] != F_INFEASIBLE:  # count actual simulations only
                self.n_sim += 1
        return [self.cache[k] for k in keys]

    def _initial_population(self) -> np.ndarray:
        g = self.cfg.ga
        seeds = literature_seeds()[: g.pop]
        pop = seeds + list(latin_hypercube(self.rng, g.pop - len(seeds)))
        return np.array([repair(x, self.cfg.geometry) for x in pop])

    def _reproduce(self, pop: np.ndarray, fit: np.ndarray, order: np.ndarray) -> np.ndarray:
        g, geo = self.cfg.ga, self.cfg.geometry
        n_imm = int(g.immigrant_frac * g.pop)
        children = [pop[i].copy() for i in order[: g.n_elite]]  # elitism
        while len(children) < g.pop - n_imm:
            p1 = pop[tournament(self.rng, fit, g.tour_k)]
            p2 = pop[tournament(self.rng, fit, g.tour_k)]
            if self.rng.random() < g.p_cx:
                c1, c2 = sbx(self.rng, p1, p2, g.eta_cx)
            else:
                c1, c2 = p1.copy(), p2.copy()
            for c in (c1, c2):
                children.append(repair(poly_mutation(self.rng, c, g.eta_mut, self.pm), geo))
        children = children[: g.pop - n_imm]
        children += [repair(x, geo) for x in latin_hypercube(self.rng, n_imm)]  # migration
        return np.array(children)

    @staticmethod
    def _csv_row(gen: int, rank: int, x: np.ndarray, r: dict[str, Any]) -> list[Any]:
        m = r.get("mets", [{}, {}])
        return [
            gen,
            rank,
            f"{r['F']:.4f}",
            *np.round(x, 2).tolist(),
            m[0].get("A_t"),
            m[0].get("Q"),
            m[1].get("A_t"),
            m[1].get("Q"),
            r.get("A_off"),
            r.get("balance"),
        ]

    # ------------------------------------------------------------------ main loop
    def run(self) -> dict[str, Any]:
        cfg, g = self.cfg, self.cfg.ga
        t_start = time.perf_counter()
        pop = self._initial_population()
        best_hist: list[float] = []
        mean_hist: list[float] = []
        stall = 0
        stop_reason = "max generations"
        best_x, best_r = pop[0], {"F": -np.inf}

        log_path = self.run_dir / "ga_log.csv"
        with (
            ProcessPoolExecutor(cfg.run.workers, initializer=init_worker, initargs=(cfg,)) as ex,
            open(log_path, "w", newline="", encoding="utf-8") as fh,
        ):
            writer = csv.writer(fh)
            writer.writerow(CSV_HEADER)
            res = self._evaluate(ex, pop)
            for gen in range(g.gens):
                fit = np.array([r["F"] for r in res])
                order = np.argsort(-fit)
                for rank, i in enumerate(order[:5]):
                    writer.writerow(self._csv_row(gen, rank, pop[i], res[i]))
                fh.flush()

                i0 = int(order[0])
                if res[i0]["F"] > best_r["F"]:
                    best_x, best_r = pop[i0].copy(), res[i0]
                best_hist.append(float(fit[i0]))
                mean_hist.append(float(fit.mean()))
                log.info(
                    "gen %3d  best F = %.4f  mean F = %.4f  sims = %d",
                    gen,
                    fit[i0],
                    fit.mean(),
                    self.n_sim,
                )

                # stopping rules (a) generations, (b) stagnation, (c) Table 4 thresholds
                if gen and best_hist[-1] - best_hist[-2] < g.stall_tol:
                    stall += 1
                else:
                    stall = 0
                if stall >= g.stall_gens:
                    stop_reason = f"stagnation ({g.stall_gens} generations)"
                    break
                if g.early_stop and meets_thresholds(best_r, cfg.target, cfg.threshold)[0]:
                    stop_reason = "thresholds of Table 4 reached"
                    break
                if gen == g.gens - 1:
                    break  # fix: do not breed/evaluate a generation that is never used
                pop = self._reproduce(pop, fit, order)
                res = self._evaluate(ex, pop)

        passed, failed = meets_thresholds(best_r, cfg.target, cfg.threshold)
        best = dict(
            genes=decode(best_x),
            x=best_x.tolist(),
            result=best_r,
            thresholds=dict(passed=passed, failed=failed),
            history=dict(best=best_hist, mean=mean_hist),
            stop_reason=stop_reason,
            n_simulations=self.n_sim,
            elapsed_s=time.perf_counter() - t_start,
        )
        save_json(self.run_dir / "ga_best.json", best)
        log.info("stop: %s | best F = %.4f | passed = %s", stop_reason, best_r["F"], passed)
        for msg in failed:
            log.info("  not met: %s", msg)
        return best
