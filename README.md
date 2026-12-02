# metamaterial-absorber-ga

Thiết kế ngược bộ hấp thụ hoàn hảo siêu vật liệu (MPA) kiểu kim loại–điện môi–kim loại (MIM), lọc lựa đồng thời hai dải hẹp tại **λ₁ = 4,4 µm** và **λ₂ = 2,2 µm**, bằng **thuật toán di truyền (GA)** điều khiển **COMSOL Multiphysics** (module Wave Optics) qua thư viện **MPh**.

Mã nguồn được tổ chức chuẩn package Python từ Phụ lục A (`ga_mph_absorber.py`) và Phụ lục B (`build_template.py`) của tài liệu *Heuristic_Metamaterial_Perfect_Absorber.pdf*, bổ sung tinh chỉnh cục bộ Nelder–Mead, kiểm chứng sau tối ưu (CMT + Monte Carlo), vẽ phổ và cấu hình TOML.

---

## 1. Yêu cầu về môi trường

- **Hệ điều hành**: Windows 11 (64-bit) — hỗ trợ chạy song song `ProcessPoolExecutor` với `freeze_support()`.
- **Python**: **3.12** (64-bit; sử dụng `tomllib` chuẩn của Python 3.12).
- **COMSOL Multiphysics**: phiên bản **≥ 6.0** có bản quyền module **Wave Optics** (chỉ bắt buộc khi chạy mô phỏng thật; chế độ `--mock` dùng mô hình thay thế CMT để kiểm thử đường ống không cần COMSOL).
- **Java (JDK/JRE)**: dùng bản đi kèm COMSOL (thư viện `mph` gọi COMSOL Java API thông qua `jpype`).
- **Thư viện Python**:
  - Bắt buộc: `numpy>=1.26`, `scipy>=1.11`, `shapely>=2.0`, `mph>=1.2`
  - Tuỳ chọn vẽ đồ thị (`[plot]`): `matplotlib>=3.8`
  - Tuỳ chọn phát triển (`[dev]`): `ruff>=0.5`

---

## 2. Cách cài đặt (Windows 11)

Di chuyển vào thư mục project và tạo môi trường ảo:

**Command Prompt (`cmd`)**:
```bat
cd metamaterial-absorber-ga
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -e ".[plot,dev]"
```

**PowerShell**:
```powershell
cd metamaterial-absorber-ga
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[plot,dev]"
```

> Nếu chưa kích hoạt venv, có thể gọi trực tiếp `.venv\Scripts\mpa-ga` (hoặc `.venv\Scripts\python -m mpa_ga`).

Sau khi cài ở chế độ editable (`-e`), hệ thống cung cấp lệnh CLI `mpa-ga` (tương đương `python -m mpa_ga`).
**Lưu ý**: Luôn chạy lệnh từ thư mục gốc project (`metamaterial-absorber-ga/`) để các đường dẫn tương đối (`configs/`, `templates/`, `runs/`) hoạt động chính xác. Các lệnh ở mục 4 dùng được giống nhau trên cả `cmd` và PowerShell.

---

## 3. Giải thích toàn bộ thư mục và file trong project

```
metamaterial-absorber-ga/
├── .gitignore                 # Loại trừ file tạm Python, runs/, *.png, templates/*.mph, IDE khỏi Git
├── pyproject.toml             # Metadata package, yêu cầu Python >=3.12, dependencies, CLI mpa-ga, ruff
├── README.md                  # Tài liệu cài đặt, cấu trúc mã nguồn, cách chạy và tiêu chí nghiệm thu
├── configs/                   # Thư mục chứa file cấu hình TOML
│   └── default.toml           # Tham số mặc định theo Bảng 4 & 5 (mục tiêu 4.4/2.2 um, GA, refine, verify)
├── templates/                 # Thư mục lưu file mẫu COMSOL (.mph)
│   └── .gitkeep               # Giữ chỗ để Git theo dõi thư mục rỗng templates/
├── runs/                      # (tự tạo khi chạy) Lưu kết quả runs/<timestamp>/: log, JSON, CSV, PNG
└── src/                       # Thư mục gốc mã nguồn (src-layout)
    └── mpa_ga/                # Package Python chính
        ├── __init__.py        # Khởi tạo package mpa_ga và khai báo __version__
        ├── __main__.py        # Entry point cho `python -m mpa_ga`; gọi freeze_support() cho Windows
        ├── cli.py             # CLI `mpa-ga` (build-template, run, refine, verify, plot)
        ├── cache.py           # Bộ nhớ đệm bền vững trên đĩa (eval_cache.jsonl) hỗ trợ --resume
        ├── config.py          # Dataclass cấu hình, đọc TOML/JSON và ghi đè qua --set / CLI
        ├── genes.py           # 13 gen (Bảng 3), decode/encode, repair Lamarck, LHS, 4 hạt giống tài liệu
        ├── geometry.py        # Siêu công thức Gielis (tràng hoa-nhụy) và ràng buộc chế tạo (14)-(16)
        ├── spectrum.py        # Lưới bước sóng 129 điểm, đặc trưng phổ (17), fitness (18)-(19), Bảng 4
        ├── evaluation.py      # Đánh giá 1 cá thể (F=-1 / -0.5) và _WorkerState riêng mỗi tiến trình con
        ├── operators.py       # Toán tử GA: giải đấu, lai ghép SBX (20), đột biến đa thức (21)
        ├── ga.py              # Vòng lặp GA: cache, song song, elitism, di cư 10%, log CSV/JSON, dừng sớm
        ├── refine.py          # Tinh chỉnh cục bộ Nelder-Mead (tối đa 40 đánh giá) trên các gen thực
        ├── verify.py          # Kiểm chứng Mục 9: khớp CMT (9) và Monte Carlo dung sai chế tạo
        ├── plotting.py        # Vẽ phổ hấp thụ A(lambda) (spectrum.png) và đường hội tụ (convergence.png)
        ├── template.py        # Tạo mẫu COMSOL ban đầu (Phụ lục B: hình học, vật liệu, biến, intop_metal)
        ├── io.py              # Tạo thư mục runs/<timestamp>/, đọc/ghi JSON và cấu hình logging
        └── evaluators/        # Subpackage các bộ đánh giá phổ hấp thụ
            ├── __init__.py    # Protocol Evaluator và factory make_evaluator() chọn COMSOL hoặc Mock
            ├── comsol.py      # Điều khiển COMSOL qua MPh/JPype (dựng wp1, giải std1, trích xuất A_Q, 1-R)
            └── mock.py        # Mô hình thay thế CMT (--mock) để kiểm thử pipeline không cần COMSOL
```

---

## 4. Cách chạy project

### Bước 1: Kiểm thử pipeline không cần COMSOL (`--mock`)

```powershell
mpa-ga run --mock --gens 5 --workers 2 --refine --plot
```

### Bước 2: Tạo mẫu COMSOL và hoàn thiện trong GUI

```powershell
mpa-ga build-template --out templates/absorber_template_geom.mph
```

Mở `templates/absorber_template_geom.mph` bằng COMSOL GUI, hoàn thiện vật lý, lưới và nghiên cứu theo **Bảng 2** của đề bài (giữ đúng các tag):

| Nút (tag) | Thiết lập bắt buộc |
|---|---|
| Vật lý `ewfd` | *Electromagnetic Waves, Frequency Domain*; PML (Cartesian, `z`) trên miền `pml`; *Periodic Condition* kiểu Floquet cho cặp mặt `x` và cặp mặt `y` (vectơ $k_F$ lấy từ cổng); *Port 1* kiểu Periodic trên `s_port`, bật kích thích, công suất `P_in`, $E_0 = (1, 0, 0)$, bật *Activate slit condition on interior port*, góc cực $\theta = 0$; *PEC* ở đáy. |
| Lưới `mesh1` | *Copy Face* cho 2 cặp mặt tuần hoàn; tứ diện tự do với $h_{\max} = \min(t_d/3, 30\text{ nm})$ trong lớp đệm, $15\text{ nm}$ trên biên kim loại, $\lambda_{\min}/8$ trong không khí; PML *Swept* 8 lớp. |
| Nghiên cứu `std1` | *Frequency Domain* (feature `freq`), `plist` do Python ghi; bộ giải trực tiếp MUMPS; tuỳ chọn Adaptive Frequency Sweep (AWE). |
| Dữ liệu | Tập dữ liệu `Study 1//Solution 1`; đại lượng `intop_metal(ewfd.Qh)/P_in` và `ewfd.Rtotal`. |

Lưu file hoàn chỉnh thành `templates/absorber_template.mph`.

### Bước 3: Chạy tối ưu GA với COMSOL

```powershell
mpa-ga run --workers 1 --cores 10 --refine --plot
mpa-ga run --workers 1 --cores 10 --gens 1 --pop 4 --plot --set target.grid_stride=50 --set run.freq_batch=1
```

- `--workers` bị giới hạn bởi số lượng giấy phép COMSOL (mỗi worker mở một phiên COMSOL riêng).
- Có thể ghi đè cấu hình bằng file khác (`--config configs/custom.toml`) hoặc cờ `--set`:
  ```powershell
  mpa-ga run --set ga.pop=48 --set ga.gens=40 --set target.alpha_off=0.3
  ```
- Đầu ra lưu trong `runs/<timestamp>/`: `config.json`, `eval_cache.jsonl` (lưu từng cá thể ngay khi xong), `ga_log.csv`, `ga_best.json`, `refine_best.json` (nếu có `--refine`), `spectrum.png`, `convergence.png` (nếu có `--plot`), `run.log`.
- Nếu bị ngắt giữa chừng (Ctrl+C, mất điện...), chạy tiếp mà không mất các cá thể đã giải:
  ```bat
  mpa-ga run --resume runs\20261201-201500 --refine --plot
  ```

### Bước 4: Tinh chỉnh, kiểm chứng và vẽ đồ thị cho kết quả đã lưu

```powershell
mpa-ga refine runs\20261201-201500\ga_best.json
mpa-ga verify runs\20261201-201500\refine_best.json --workers 4 --samples 50
mpa-ga plot   runs\20261201-201500\refine_best.json
```

---

## 5. Cách nghiệm thu kết quả theo yêu cầu đề bài

Một thiết kế cuối cùng (từ `ga_best.json` hoặc `refine_best.json`) được nghiệm thu khi thoả mãn **đồng thời** các tiêu chí định lượng ở **Bảng 4** và vượt qua **Giao thức kiểm chứng ở Bảng 6 (Mục 9)**:

### 5.1. Tiêu chí đạt yêu cầu (Bảng 4)

| Tiêu chí | Ký hiệu | Ngưỡng (bắt buộc) | Mục tiêu (sau tinh chỉnh) | Cách kiểm tra trong project |
|---|---|---|---|---|
| Độ hấp thụ tại bước sóng mục tiêu | $A(\lambda_k)$ | $\ge 0{,}90$ | $\ge 0{,}99$ | Tự động (`thresholds.passed` trong `ga_best.json` / `refine_best.json`) |
| Độ lệch đỉnh | $\|\lambda_{\text{pk},k} - \lambda_k\|/\lambda_k$ | $\le 1\%$ | $\le 0{,}3\%$ | Tự động (`meets_thresholds`) |
| Độ phân giải phổ | $Q_k = \lambda/\Delta\lambda$ | $\ge 10$ | $\ge 20$ | Tự động (`meets_thresholds`) |
| FWHM tương ứng (4,4 µm / 2,2 µm) | $\Delta\lambda_k$ | $\le 440 / 220\text{ nm}$ | $\le 220 / 110\text{ nm}$ | Tự động (`mets[k].fwhm`) |
| Hấp thụ ngoài dải | $\bar{A}_{\text{off}}$ | $\le 0{,}15$ | $\le 0{,}05$ | Tự động (`meets_thresholds`) |
| Cân bằng năng lượng (hội tụ lưới) | $\max\|A_Q - (1 - R)\|$ | $\le 0{,}02$ | $\le 0{,}01$ | Tự động (`result.balance` và `meets_thresholds`) |
| Kích thước & khe tối thiểu | $w_{\min}, g_{\min}$ | $\ge 100\text{ nm}$ | $\ge 100\text{ nm}$ | Tự động (`build_shapes`: `gap_cell`, `gap_in`, `open_ratio >= 0.97`) |
| Phân cực (tới vuông góc) | – | Bảo đảm bởi $C_{4v}$ | Bảo đảm bởi $C_{4v}$ | Đảm bảo bởi cấu trúc gen (`a=b, n2=n3, m ∈ {0,4,8,12}`) |
| Độ bền góc tới (TE và TM) | $A(\lambda_k, \theta \le 30^\circ)$ | $\ge 0{,}80$ | $\ge 0{,}90$ | Kiểm tra bổ sung trong COMSOL |
| Dung sai chế tạo $\pm 10\text{ nm}$ | $\|\delta\lambda_{\text{pk}}\|$ | $\le \Delta\lambda_k$ | $\le \Delta\lambda_k / 2$ | Tự động qua `mpa-ga verify` |

### 5.2. Giao thức kiểm chứng sau tối ưu (Bảng 6)

Sau khi chạy `mpa-ga verify <path_to_best.json>`, đọc file báo cáo `verify_*.json` và thực hiện các bước kiểm tra bổ sung trong COMSOL:

1. **Khớp CMT (tự động trong `verify`)**: Kiểm tra trường `cmt` trong `verify_*.json`. Hai đỉnh phải đạt tỉ số tốc độ suy hao $\gamma_r / \gamma_a \in [0{,}8;\; 1{,}25]$ (`passed: true`), xác nhận gần điều kiện ghép tới hạn.
2. **Dung sai chế tạo Monte Carlo (tự động trong `verify`)**: Lấy ngẫu nhiên 50 mẫu nhiễu kích thước ($\pm 10\text{ nm}$ cho $R_o, w_r, R_i$; $\pm 5\%$ cho $t_d$; hệ số tổn hao $s_\gamma \in [1; 3]$). Nghiệm thu khi `monte_carlo.pass_fraction >= 0.90` ($\ge 90\%$ mẫu vừa đạt mọi ngưỡng Bảng 4 vừa có $|\delta\lambda_{\text{pk}}| \le \Delta\lambda_k$).
3. **Hội tụ lưới (thủ công trong COMSOL)**: Giảm `hmax` hai lần liên tiếp trên thiết kế tốt nhất và kiểm tra sai lệch $\delta\lambda_{\text{pk}} < 2\text{ nm}$ và $\delta A < 0{,}005$.
4. **Cân bằng năng lượng tại $\lambda > P$ (tự động + kiểm tra lại trên lưới mịn)**: Đảm bảo $\max|A_Q - (1 - R)| \le 0{,}02$ (mục tiêu $\le 0{,}01$).
5. **Quét góc tới và phân cực (thủ công trong COMSOL)**: Quét $\theta = 0^\circ\text{–}60^\circ$ cho cả hai phân cực TE và TM (thay đổi $E_0$ và góc cổng Port 1); kiểm tra $A(\lambda_k, \theta \le 30^\circ) \ge 0{,}80$.
6. **Bản đồ trường $|H|$ và $Q_h$ (thủ công trong COMSOL)**: Vẽ phân bố trường tại $\lambda_1 = 4{,}4\text{ µm}$ và $\lambda_2 = 2{,}2\text{ µm}$ để xác nhận đúng cơ chế vật lý (mode MP tập trung từ trường trong lớp đệm; mode SPP tập trung trường trên bề mặt không khí).

---

## 6. Luồng thực thi của mã nguồn (theo file và hàm)

```mermaid
flowchart TD
    MAIN["__main__.py / cli.py: main() -> cmd_run()"] --> CFG["config.py: load_config()"]
    CFG --> IO1["io.py: new_run_dir(), setup_logging(), save_json()"]
    IO1 --> GARUN["ga.py: GeneticAlgorithm.run()"]

    GARUN --> INIT["ga.py: _initial_population() -> genes.py: literature_seeds(), latin_hypercube(), repair()"]
    INIT --> EVAL["ga.py: _evaluate() (cache theo gen lam tron 0.1)"]

    subgraph POOL ["ProcessPoolExecutor (evaluation.py)"]
        WINIT["evaluation.py: init_worker() -> spectrum.py: wavelength_grid() + evaluators/__init__.py: make_evaluator()"]
        WEVAL["evaluation.py: worker_evaluate() -> evaluate_design()"]
        DEC["genes.py: decode() -> geometry.py: build_shapes() (superformula, sf_polygon)"]
        FEAS{"shapes.feasible?"}
        INF["tra ve F_INFEASIBLE = -1.0"]
        SIM["evaluators/comsol.py: ComsolEvaluator.__call__() (_set_top_layer) / mock.py: MockEvaluator.__call__()"]
        FIT["spectrum.py: fitness() -> band_metrics(), off_band_mask()"]
        WINIT -.-> WEVAL --> DEC --> FEAS
        FEAS -- "False" --> INF
        FEAS -- "True" --> SIM --> FIT
    end

    EVAL -- "Chua co trong cache" --> POOL --> LOG["ga.py: _csv_row() -> ghi ga_log.csv"]
    EVAL -- "Co trong cache" --> LOG

    LOG --> STOP{"Dung? (gens / stall_gens / spectrum.py: meets_thresholds())"}
    STOP -- "Chua" --> REPRO["ga.py: _reproduce() -> operators.py: tournament(), sbx(), poly_mutation() + genes.py: latin_hypercube(), repair()"]
    REPRO --> EVAL

    STOP -- "Co" --> SAVE["io.py: save_json() -> ga_best.json"]
    SAVE --> REF["cli.py: cmd_run()/cmd_refine() -> refine.py: refine() -> evaluation.py: evaluate_design() -> refine_best.json"]
    REF --> PLOT["cli.py: cmd_plot() -> plotting.py: plot_result() -> spectrum.png, convergence.png"]
    SAVE --> VER["cli.py: cmd_verify() -> verify.py: verify() (cmt_fit, _perturb, worker_evaluate, meets_thresholds) -> verify_*.json"]
```
