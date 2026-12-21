"""Vòng lặp thuật toán di truyền (GA) chính (Mục 7, Hình 8)."""

from __future__ import annotations

import contextlib
import csv
import logging
import shutil
import time

# ProcessPoolExecutor: chạy song song nhiều tiến trình con độc lập (mỗi tiến trình 1 phiên COMSOL)
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from .cache import EvalCache
from .config import Config
from .evaluation import init_worker, worker_evaluate
from .genes import N_GENES, NAMES, decode, gene_bounds, latin_hypercube, literature_seeds, repair
from .io import save_json
from .operators import poly_mutation, sbx, tournament
from .plotting import format_score_tag, normalize_save_mode, save_individual_artifacts
from .spectrum import meets_thresholds

log = logging.getLogger(__name__)


def csv_header(n_targets: int) -> list[str]:
    """Sinh tiêu đề các cột ghi vào file nhật ký ``ga_log.csv`` theo số bước sóng mục tiêu."""
    band_cols = [col for k in range(1, n_targets + 1) for col in (f"A_t{k}", f"Q{k}")]
    return ["gen", "rank", "F", *NAMES, *band_cols, "A_off", "balance"]


# Giữ tên CSV_HEADER tương thích ngược cho mặc định 2 dải nếu có module ngoài tham chiếu
CSV_HEADER = csv_header(2)


class GeneticAlgorithm:
    """GA mã hoá thực có elitism, di cư LHS, sửa chữa Lamarck và bộ nhớ đệm (cache)."""

    def __init__(self, cfg: Config, run_dir: Path) -> None:
        self.cfg = cfg
        self.run_dir = run_dir
        # np.random.default_rng(): bộ sinh số ngẫu nhiên hiện đại của NumPy theo seed cố định
        self.rng = np.random.default_rng(cfg.run.seed)
        # Xác suất đột biến mỗi gen (pm <= 0 -> mặc định 1 / N_GENES)
        self.pm = cfg.ga.pm if cfg.ga.pm > 0 else 1.0 / N_GENES
        self.lo, self.hi = gene_bounds(cfg.genes)
        # Bộ nhớ đệm bền vững trên đĩa (eval_cache.jsonl), tự nạp lại nếu --resume
        self.cache = EvalCache(self.run_dir / "eval_cache.jsonl", cfg.ga.cache_round)
        # Bộ đếm số lần gọi mô phỏng thực sự (không tính các cá thể bị loại hình học / trùng cache)
        self.n_sim = sum(1 for k in self.cache if self.cache[k]["F"] != cfg.ga.f_infeasible)
        # Cấu hình xuất ảnh 2D + phổ + file COMSOL .mph nhẹ cho từng cá thể và best/
        self.save_plots = normalize_save_mode(cfg.run.save_plots, "run.save_plots")
        self.save_mph = normalize_save_mode(cfg.run.save_mph, "run.save_mph")
        self.mph_tmp_dir = (self.run_dir / ".tmp_mph") if self.save_mph != "none" else None
        # Khởi tạo kỷ lục F từ cache (nếu --resume) để tránh ghi đè best/ bằng cá thể kém hơn
        self.best_F = max(
            (float(self.cache[k]["F"]) for k in self.cache if self.cache[k].get("ok")),
            default=-np.inf,
        )

    # ------------------------------------------------------------------ các hàm phụ trợ
    def _save_eval_artifacts(
        self, gen: int, idx: int, x: np.ndarray, r: dict[str, Any], mph_tmp: Path | None
    ) -> None:
        """Xuất thư mục cá thể ``ga/the_he_XX/ca_the_YY_F.../`` và cập nhật ``best/``."""
        try:
            if not r.get("ok"):
                return
            score = float(r["F"])
            is_new_best = score > self.best_F
            if is_new_best:
                self.best_F = score

            mph_for_best = mph_tmp
            if self.save_plots == "all" or self.save_mph == "all":
                ind_dir = (
                    self.run_dir
                    / "ga"
                    / f"the_he_{gen:02d}"
                    / f"ca_the_{idx:02d}_{format_score_tag(score)}"
                )
                saved = save_individual_artifacts(
                    ind_dir,
                    x,
                    r,
                    self.cfg,
                    save_plots=(self.save_plots == "all"),
                    mph_src=(mph_tmp if self.save_mph == "all" else None),
                    copy_mph=True,
                    label=f"The he {gen:02d} - Ca the {idx:02d}",
                )
                if saved is not None:
                    mph_for_best = saved
                log.info(
                    "saved artifacts -> %s (plots=%s, mph=%s)",
                    ind_dir.relative_to(self.run_dir),
                    self.save_plots == "all",
                    saved is not None,
                )

            if is_new_best and (self.save_plots != "none" or self.save_mph != "none"):
                save_individual_artifacts(
                    self.run_dir / "best",
                    x,
                    r,
                    self.cfg,
                    save_plots=(self.save_plots != "none"),
                    mph_src=(mph_for_best if self.save_mph != "none" else None),
                    copy_mph=True,
                    label=f"Best (The he {gen:02d} - Ca the {idx:02d})",
                )
                log.info("NEW BEST F = %+.4f -> updated %s", score, "best/")
        finally:
            if mph_tmp is not None and mph_tmp.exists():
                # COMSOL trên Windows giữ file lock trên file vừa save() -> bỏ qua OSError
                with contextlib.suppress(OSError):
                    mph_tmp.unlink(missing_ok=True)

    def _evaluate(self, map_fn: Any, pop: np.ndarray, gen: int = 0) -> list[dict[str, Any]]:
        """Đánh giá quần thể: tra cache trước, chỉ gửi cá thể mới sang ``map_fn`` và in ETA."""
        keys = [self.cache.key(x) for x in pop]
        # dict.fromkeys(keys): giữ thứ tự và loại bỏ các khoá trùng nhau trong cùng thế hệ
        unique_keys = list(dict.fromkeys(keys))
        todo = [k for k in unique_keys if k not in self.cache]
        log.info(
            "gen %3d start: pop=%d, unique=%d, cache_hit=%d, to_eval=%d",
            gen,
            len(keys),
            len(unique_keys),
            len(unique_keys) - len(todo),
            len(todo),
        )
        # Lưu tạm kết quả trong thế hệ hiện tại (phòng trường hợp lỗi F=-0.5 không ghi vào cache)
        batch_res: dict[tuple[float, ...], dict[str, Any]] = {}
        if todo:
            t0 = time.perf_counter()
            n_todo = len(todo)
            for idx, (k, r) in enumerate(
                zip(todo, map_fn(worker_evaluate, [np.array(k) for k in todo]), strict=True), 1
            ):
                # Tách đường dẫn .mph tạm trước khi lưu cache để eval_cache.jsonl luôn sạch
                mph_raw = r.pop("_mph_tmp", None)
                mph_tmp = Path(mph_raw) if mph_raw else None
                # Lưu ngay vào cache (EvalCache tự bỏ qua kết quả F=-0.5)
                self.cache[k] = r
                batch_res[k] = r
                if r["F"] != self.cfg.ga.f_infeasible:  # chỉ đếm các cá thể thực sự qua mô phỏng
                    self.n_sim += 1
                self._save_eval_artifacts(gen, idx, np.array(k), r, mph_tmp)
                elapsed = time.perf_counter() - t0
                eta = elapsed / idx * (n_todo - idx)
                log.info(
                    "gen eval %2d/%d  F = %.4f  elapsed = %.0fs  ETA = %.0fs",
                    idx,
                    n_todo,
                    r["F"],
                    elapsed,
                    eta,
                )
        return [batch_res[k] if k in batch_res else self.cache[k] for k in keys]

    def _initial_population(self) -> np.ndarray:
        """Khởi tạo thế hệ 0: hạt giống trong config + phần còn lại lấy mẫu Latin Hypercube."""
        g, gc = self.cfg.ga, self.cfg.genes
        seeds = literature_seeds(gc)[: g.pop]
        pop = seeds + list(latin_hypercube(self.rng, g.pop - len(seeds), gc))
        return np.array([repair(x, self.cfg.geometry, gc) for x in pop])

    def _reproduce(self, pop: np.ndarray, fit: np.ndarray, order: np.ndarray) -> np.ndarray:
        """Sinh thế hệ mới: Elitism -> Giải đấu + SBX + Đột biến đa thức -> Di cư LHS 10 %."""
        g, geo, gc = self.cfg.ga, self.cfg.geometry, self.cfg.genes
        n_imm = int(g.immigrant_frac * g.pop)
        # Giữ nguyên n_elite cá thể tốt nhất sang thế hệ tiếp theo
        children = [pop[i].copy() for i in order[: g.n_elite]]
        while len(children) < g.pop - n_imm:
            # Chọn 2 cha mẹ bằng giải đấu kích thước k = 3
            p1 = pop[tournament(self.rng, fit, g.tour_k)]
            p2 = pop[tournament(self.rng, fit, g.tour_k)]
            if self.rng.random() < g.p_cx:
                c1, c2 = sbx(self.rng, p1, p2, g.eta_cx)
            else:
                c1, c2 = p1.copy(), p2.copy()
            for c in (c1, c2):
                # Đột biến đa thức rồi sửa chữa Lamarck ngay theo cận trong cfg.genes
                mut = poly_mutation(self.rng, c, g.eta_mut, self.pm, self.lo, self.hi)
                children.append(repair(mut, geo, gc))
        # Cắt đúng số lượng trước khi chèn thêm các cá thể di cư ngẫu nhiên
        children = children[: g.pop - n_imm]
        children += [repair(x, geo, gc) for x in latin_hypercube(self.rng, n_imm, gc)]
        return np.array(children)

    @staticmethod
    def _csv_row(
        gen: int, rank: int, x: np.ndarray, r: dict[str, Any], n_targets: int = 2
    ) -> list[Any]:
        """Đóng gói một dòng dữ liệu để ghi vào file ``ga_log.csv``."""
        m = r.get("mets") or []
        band_vals: list[Any] = []
        for k in range(n_targets):
            mk = m[k] if k < len(m) else {}
            band_vals.extend((mk.get("A_t"), mk.get("Q")))
        return [
            gen,
            rank,
            f"{r['F']:.4f}",
            *np.round(x, 2).tolist(),
            *band_vals,
            r.get("A_off"),
            r.get("balance"),
        ]

    # ------------------------------------------------------------------ vòng lặp chính
    def run(self) -> dict[str, Any]:
        """Chạy toàn bộ vòng lặp tối ưu GA và lưu kết quả ra ``ga_log.csv``, ``ga_best.json``."""
        cfg, g = self.cfg, self.cfg.ga
        t_start = time.perf_counter()
        log_path = self.run_dir / "ga_log.csv"
        if self.mph_tmp_dir is not None and self.mph_tmp_dir.exists():
            # Dọn file .mph tạm còn sót từ phiên bị ngắt trước đó (nếu --resume)
            shutil.rmtree(self.mph_tmp_dir, ignore_errors=True)
        try:
            if cfg.run.workers <= 1:
                # workers == 1: chạy trực tiếp trong tiến trình chính (không spawn), log vào run.log
                init_worker(cfg, self.mph_tmp_dir)
                with open(log_path, "w", newline="", encoding="utf-8") as fh:
                    return self._run_loop(cfg, g, fh, map, t_start)
            with (
                # Khởi tạo pool tiến trình con và gọi init_worker ở mỗi tiến trình
                ProcessPoolExecutor(
                    cfg.run.workers,
                    initializer=init_worker,
                    initargs=(cfg, self.mph_tmp_dir),
                ) as ex,
                open(log_path, "w", newline="", encoding="utf-8") as fh,
            ):
                return self._run_loop(cfg, g, fh, ex.map, t_start)
        finally:
            if self.mph_tmp_dir is not None and self.mph_tmp_dir.exists():
                shutil.rmtree(self.mph_tmp_dir, ignore_errors=True)

    def _run_loop(
        self, cfg: Config, g: Any, fh: Any, map_fn: Any, t_start: float
    ) -> dict[str, Any]:
        """Vòng lặp thế hệ dùng chung cho cả chế độ 1 tiến trình và đa tiến trình."""
        pop = self._initial_population()
        best_hist: list[float] = []
        mean_hist: list[float] = []
        best_x, best_r = pop[0], {"F": -np.inf}
        n_targets = len(cfg.target.targets)
        # csv.writer(): ghi các dòng dữ liệu dạng bảng CSV
        writer = csv.writer(fh)
        writer.writerow(csv_header(n_targets))
        res = self._evaluate(map_fn, pop, gen=0)
        stall = 0
        stop_reason = "max generations"
        for gen in range(g.gens):
            fit = np.array([r["F"] for r in res])
            # np.argsort(-fit): sắp xếp chỉ số theo thứ tự điểm F giảm dần
            order = np.argsort(-fit)
            # Ghi top-k cá thể của thế hệ hiện tại vào CSV và xả đệm đĩa ngay
            for rank, i in enumerate(order[: g.log_top_k]):
                writer.writerow(self._csv_row(gen, rank, pop[i], res[i], n_targets))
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

            # Kiểm tra 3 điều kiện dừng: (a) hết thế hệ, (b) trì trệ, (c) đạt ngưỡng Bảng 4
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
                break  # không lai tạo/đánh giá thêm một thế hệ dư thừa ở vòng cuối
            pop = self._reproduce(pop, fit, order)
            res = self._evaluate(map_fn, pop, gen=gen + 1)

        # Kiểm tra lại các tiêu chí Bảng 4 trên cá thể tốt nhất và lưu ga_best.json
        passed, failed = meets_thresholds(best_r, cfg.target, cfg.threshold)
        best = dict(
            genes=decode(best_x, cfg.genes),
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
