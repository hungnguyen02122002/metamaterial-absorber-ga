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

## 2. Cách cài đặt (Windows 11 PowerShell)

```powershell
cd metamaterial-absorber-ga
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[plot,dev]"
```

Sau khi cài ở chế độ editable (`-e`), hệ thống cung cấp lệnh CLI `mpa-ga` (tương đương `python -m mpa_ga`).
**Lưu ý**: Luôn chạy lệnh từ thư mục gốc project (`metamaterial-absorber-ga/`) để các đường dẫn tương đối (`configs/`, `templates/`, `runs/`) hoạt động chính xác.

---

## 3. Giải thích toàn bộ thư mục và file trong project

```
metamaterial-absorber-ga/
├── .gitignore
├── pyproject.toml
├── README.md
├── configs/
│   └── default.toml
├── templates/
│   └── .gitkeep
├── runs/                          # (tự tạo khi chạy) lưu kết quả từng lần chạy
└── src/
    └── mpa_ga/
        ├── __init__.py
        ├── __main__.py
        ├── cli.py
        ├── config.py
        ├── genes.py
        ├── geometry.py
        ├── spectrum.py
        ├── evaluation.py
        ├── operators.py
        ├── ga.py
        ├── refine.py
        ├── verify.py
        ├── plotting.py
        ├── template.py
        ├── io.py
        └── evaluators/
            ├── __init__.py
            ├── comsol.py
            └── mock.py
```

### Thư mục & file ở gốc project

| Đường dẫn | Vai trò |
|---|---|
| `.gitignore` | Loại trừ các file tạm của Python (`__pycache__/`, `.venv/`, `.ruff_cache/`), thư mục kết quả (`runs/`, `*.png`), file COMSOL dung lượng lớn (`templates/*.mph`, `*.mph.lock`, `*.recovery`) và cấu hình IDE khỏi Git. |
| `pyproject.toml` | Khai báo metadata package `mpa-ga`, phiên bản Python yêu cầu (`>=3.12`), danh sách dependencies, optional extras (`plot`, `dev`), entry point CLI `mpa-ga = "mpa_ga.cli:main"`, và cấu hình linter/formatter `ruff`. |
| `README.md` | Tài liệu hướng dẫn cài đặt, mô tả cấu trúc mã nguồn, quy trình chạy và tiêu chí nghiệm thu kết quả. |
| `configs/` | Thư mục chứa các file cấu hình dạng TOML. |
| `configs/default.toml` | Cấu hình mặc định bám sát Bảng 4 & Bảng 5 của đề bài (mục tiêu `4.4`/`2.2 µm`, tham số GA, ngưỡng nghiệm thu, cấu hình Nelder–Mead và Monte Carlo). |
| `templates/` | Thư mục lưu các file mẫu COMSOL (`.mph`) được tạo bởi `build-template` và hoàn thiện trong COMSOL GUI. |
| `templates/.gitkeep` | File giữ chỗ để Git theo dõi thư mục rỗng `templates/`. |
| `runs/` | Thư mục tự động sinh ra khi chạy `mpa-ga run`; mỗi lần chạy tạo một thư mục con `runs/<timestamp>/` (hoặc `<timestamp>-mock/`) chứa log, cấu hình và kết quả JSON/CSV/PNG. |
| `src/` | Thư mục gốc chứa mã nguồn theo chuẩn `src`-layout. |

### Package `src/mpa_ga/`

| File | Vai trò |
|---|---|
| `src/mpa_ga/__init__.py` | Khởi tạo package `mpa_ga` và khai báo `__version__`. |
| `src/mpa_ga/__main__.py` | Điểm vào khi chạy `python -m mpa_ga`; gọi `multiprocessing.freeze_support()` trước `main()` để `ProcessPoolExecutor` hoạt động an toàn trên Windows. |
| `src/mpa_ga/cli.py` | Định nghĩa giao diện dòng lệnh `mpa-ga` với 5 lệnh con: `build-template`, `run`, `refine`, `verify`, `plot`; xử lý hợp nhất cấu hình và kiểm tra tồn tại file `.mph`. |
| `src/mpa_ga/config.py` | Định nghĩa các dataclass cấu hình (`Config`, `RunConfig`, `TargetConfig`, `GeometryConfig`, `GAConfig`, `ThresholdConfig`, `RefineConfig`, `VerifyConfig`) và hàm `load_config()` đọc TOML/JSON + ghi đè từ `--set` và CLI. |
| `src/mpa_ga/genes.py` | Định nghĩa nhiễm sắc thể 13 gen (Bảng 3: `GENES`, `LO`, `HI`, `INT`), chuyển đổi `decode`/`encode`, sửa chữa Lamarck (`repair`), lấy mẫu `latin_hypercube()` và 4 cá thể hạt giống tài liệu `literature_seeds()`. |
| `src/mpa_ga/geometry.py` | Tạo hình học tràng hoa–nhụy bằng siêu công thức Gielis (`superformula`, `sf_polygon`) và kiểm tra ràng buộc chế tạo (14)–(16) qua phép co/mở hình thái (`build_shapes`, `Shapes`). |
| `src/mpa_ga/spectrum.py` | Sinh lưới bước sóng 129 điểm không đều (`wavelength_grid`), trích xuất đặc trưng phổ công thức (17) (`band_metrics`), tính hàm thích nghi (18)–(19) (`fitness`) và kiểm tra ngưỡng Bảng 4 (`meets_thresholds`). |
| `src/mpa_ga/evaluation.py` | Đánh giá một cá thể (`evaluate_design`), xử lý cá thể không khả thi (`F_INFEASIBLE = -1.0`) hoặc lỗi solver (`F_FAILED = -0.5`), và quản lý `_WorkerState` riêng cho từng tiến trình con (`init_worker`, `worker_evaluate`). |
| `src/mpa_ga/operators.py` | Các toán tử di truyền cho GA mã hoá thực (Mục 7.1): chọn lọc giải đấu (`tournament`), lai ghép SBX công thức (20) (`sbx`), và đột biến đa thức công thức (21) (`poly_mutation`). |
| `src/mpa_ga/ga.py` | Vòng lặp GA chính (`GeneticAlgorithm`): khởi tạo quần thể, cache kết quả (gen làm tròn 0,1), đánh giá song song, elitism, di cư 10%, ghi `ga_log.csv` (top-5 mỗi thế hệ) và `ga_best.json`, kiểm tra 3 điều kiện dừng. |
| `src/mpa_ga/refine.py` | Tinh chỉnh cục bộ kiểu memetic (`refine`) bằng thuật toán Nelder–Mead (tối đa 40 lần đánh giá) trên các gen thực trong toạ độ chuẩn hoá, giữ cố định gen nguyên. |
| `src/mpa_ga/verify.py` | Kiểm chứng tự động sau tối ưu (Mục 9): khớp hàm Lorentzian CMT công thức (9) (`cmt_fit`) và mô phỏng Monte Carlo dung sai chế tạo (`verify`), đồng thời liệt kê các bước cần kiểm tra thủ công trong COMSOL. |
| `src/mpa_ga/plotting.py` | Vẽ biểu đồ phổ hấp thụ $A_Q(\lambda)$, $1 - R(\lambda)$, vùng ngoài dải (`spectrum.png`) và đường hội tụ `best F` / `mean F` (`convergence.png`). |
| `src/mpa_ga/template.py` | Tạo file mẫu COMSOL ban đầu (`build_template`, Phụ lục B): tham số toàn cục, hình học 3D ô đơn vị, selection `s_metal`/`s_port`, biến tán sắc Drude/Sellmeier, vật liệu và toán tử tích phân `intop_metal`. |
| `src/mpa_ga/io.py` | Các tiện ích tạo thư mục `runs/<timestamp>/` (`new_run_dir`), đọc/ghi JSON hỗ trợ kiểu `numpy`/`Path` (`save_json`, `load_json`) và cấu hình `logging` ra màn hình + file (`setup_logging`). |

### Subpackage `src/mpa_ga/evaluators/`

| File | Vai trò |
|---|---|
| `src/mpa_ga/evaluators/__init__.py` | Định nghĩa giao diện `Evaluator` (Protocol) và factory `make_evaluator(cfg)` chọn `MockEvaluator` hoặc `ComsolEvaluator`. |
| `src/mpa_ga/evaluators/comsol.py` | `ComsolEvaluator`: khởi động một phiên COMSOL qua `mph.start`, nạp template một lần, dựng lại đa giác trên `wp1` bằng Java API (hỗ trợ cả `MultiPolygon`), chạy nghiên cứu `std1`, trích xuất $A_Q$ và $1-R$, và gọi `model.clear()` trong `finally`. |
| `src/mpa_ga/evaluators/mock.py` | `MockEvaluator`: mô hình thay thế dựa trên lý thuyết mode ghép (CMT) để kiểm thử toàn bộ pipeline (GA, refine, verify, plot) mà không cần COMSOL. |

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
mpa-ga run --workers 4 --refine --plot
```

- `--workers` bị giới hạn bởi số lượng giấy phép COMSOL (mỗi worker mở một phiên COMSOL riêng).
- Có thể ghi đè cấu hình bằng file khác (`--config configs/custom.toml`) hoặc cờ `--set`:
  ```powershell
  mpa-ga run --set ga.pop=48 --set ga.gens=40 --set target.alpha_off=0.3
  ```
- Đầu ra lưu trong `runs/<timestamp>/`: `config.json`, `ga_log.csv`, `ga_best.json`, `refine_best.json` (nếu có `--refine`), `spectrum.png`, `convergence.png` (nếu có `--plot`), `run.log`.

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
