# metamaterial-absorber-ga

Thiết kế ngược bộ hấp thụ hoàn hảo siêu vật liệu (MPA) kiểu MIM, lọc lựa hai dải
**λ₁ = 4,4 µm** và **λ₂ = 2,2 µm**, bằng **thuật toán di truyền (GA)** điều khiển
**COMSOL Multiphysics** (Wave Optics) qua thư viện **MPh**.

Mã nguồn được tái cấu trúc từ Phụ lục A (`ga_mph_absorber.py`) và Phụ lục B
(`build_template.py`) của tài liệu *Heuristic_Metamaterial_Perfect_Absorber.pdf*. Thuật toán và
công thức giữ nguyên; phần bổ sung và sửa lỗi được liệt kê ở cuối file.

## Yêu cầu

- Windows 11, **Python 3.12** (64-bit)
- COMSOL Multiphysics ≥ 6.0 có module **Wave Optics** (chế độ `--mock` không cần COMSOL)
- Java đi kèm COMSOL (MPh dùng JPype để gọi COMSOL Java API)

## Cài đặt (PowerShell)

```powershell
cd metamaterial-absorber-ga
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[plot,dev]"
```

Sau khi cài sẽ có lệnh `mpa-ga` (tương đương `python -m mpa_ga`).
**Luôn chạy lệnh từ thư mục gốc project** để đường dẫn tương đối (`configs/`, `templates/`, `runs/`) đúng.

## Cấu trúc thư mục

```
metamaterial-absorber-ga/
├── pyproject.toml            # metadata, dependencies, entry point, ruff
├── configs/default.toml      # tham số mặc định (Bảng 4, 5 của tài liệu)
├── templates/                # file .mph của COMSOL (không commit)
├── runs/                     # kết quả mỗi lần chạy: runs/<timestamp>/
└── src/mpa_ga/
    ├── cli.py                # lệnh mpa-ga: build-template | run | refine | verify | plot
    ├── config.py             # dataclass cấu hình, đọc TOML, ghi đè từ CLI
    ├── genes.py              # (1) miền gen Bảng 3, decode/repair, LHS, hạt giống tài liệu
    ├── geometry.py           # (2) siêu công thức Gielis, tràng hoa–nhuỵ, ràng buộc (14)–(16)
    ├── spectrum.py           # (3)+(5) lưới bước sóng, đặc trưng phổ (17), fitness (18)–(19), Bảng 4
    ├── evaluators/
    │   ├── comsol.py         # (4) đánh giá bằng COMSOL qua MPh
    │   └── mock.py           # (4) mô hình thay thế CMT (chỉ để kiểm thử đường ống)
    ├── evaluation.py         # (6) đánh giá một cá thể + trạng thái tiến trình con
    ├── operators.py          # (7) giải đấu, SBX (20), đột biến đa thức (21)
    ├── ga.py                 # (8) vòng lặp GA, bộ nhớ đệm, ghi nhật ký
    ├── refine.py             # tinh chỉnh Nelder–Mead (memetic)
    ├── verify.py             # kiểm chứng Mục 9: khớp CMT, Monte Carlo dung sai
    ├── plotting.py           # vẽ phổ A(λ) và đường hội tụ
    ├── template.py           # tạo mẫu COMSOL (Phụ lục B)
    └── io.py                 # thư mục run, JSON, logging
```

## Quy trình sử dụng

### 1. Kiểm thử đường ống (không cần COMSOL)

```powershell
mpa-ga run --mock --gens 5 --workers 2 --plot
```

### 2. Tạo mẫu COMSOL

```powershell
mpa-ga build-template --out templates/absorber_template_geom.mph
```

Lệnh này tạo tham số, hình học, selection, biến tán sắc (Drude Au, Sellmeier Al₂O₃/SiO₂, Si),
vật liệu và toán tử `intop_metal`. Sau đó **mở file trong COMSOL GUI và hoàn thiện theo Bảng 2**
(giữ đúng thẻ/tag vì code tham chiếu theo tag):

| Nút (tag) | Thiết lập |
|---|---|
| Vật lý `ewfd` | Electromagnetic Waves, Frequency Domain; PML (Cartesian, z) trên miền `pml`; Periodic Condition kiểu Floquet cho cặp mặt x và cặp mặt y, k-vector lấy từ cổng; Port 1 kiểu Periodic trên `s_port`, bật kích thích, công suất `P_in`, E0 = (1,0,0), bật *Activate slit condition on interior port*, θ = 0; PEC ở đáy |
| Lưới `mesh1` | Copy Face cho hai cặp mặt tuần hoàn; tứ diện tự do: hmax = min(t_d/3, 30 nm) trong lớp đệm, 15 nm trên biên kim loại, λmin/8 trong không khí; PML swept 8 lớp |
| Nghiên cứu `std1` | Frequency Domain (feature `freq`), `plist` do Python ghi; bộ giải MUMPS; tuỳ chọn AWE |
| Dữ liệu | dataset `Study 1//Solution 1`; biểu thức `intop_metal(ewfd.Qh)/P_in` và `ewfd.Rtotal` |

Lưu thành `templates/absorber_template.mph`.
Mẹo: *File → Save As → Model File for Java* để xem đúng tên thuộc tính của phiên bản COMSOL đang dùng.

### 3. Chạy GA với COMSOL

```powershell
mpa-ga run --workers 4 --refine --plot
```

Số `--workers` bị giới hạn bởi giấy phép COMSOL (mỗi tiến trình mở một phiên COMSOL riêng).
Kết quả trong `runs/<timestamp>/`:

| File | Nội dung |
|---|---|
| `config.json` | cấu hình đã hợp nhất (dùng lại cho refine/verify/plot) |
| `ga_log.csv` | top-5 cá thể mỗi thế hệ |
| `ga_best.json` | cá thể tốt nhất: gen, phổ, chỉ số, lịch sử F, đạt/không đạt Bảng 4 |
| `refine_best.json` | kết quả sau Nelder–Mead (nếu `--refine`) |
| `spectrum.png`, `convergence.png` | đồ thị (nếu `--plot`) |
| `run.log` | nhật ký |

GA dừng khi (a) hết số thế hệ, (b) F_best tăng < 10⁻³ trong 8 thế hệ liên tiếp, hoặc
(c) cá thể tốt nhất đạt mọi "ngưỡng" của Bảng 4 (tắt bằng `--set ga.early_stop=false`).

### 4. Tinh chỉnh, kiểm chứng, vẽ đồ thị cho một kết quả đã có

```powershell
mpa-ga refine runs\20261201-201500\ga_best.json
mpa-ga verify runs\20261201-201500\refine_best.json --workers 4 --samples 50
mpa-ga plot   runs\20261201-201500\refine_best.json
```

Các lệnh này tự đọc `config.json` trong cùng thư mục run (trừ khi truyền `--config`).

`verify` tự động làm: khớp CMT (9) quanh mỗi đỉnh (γ, Q, tiêu chí tỉ số γ ∈ [0,8; 1,25]) và
Monte Carlo 50 mẫu (±10 nm cho R_o, w_r, R_i; ±5 % t_d; s_γ ∈ [1; 3]; đạt khi ≥ 90 % mẫu
thoả ngưỡng và |δλ_pk| ≤ Δλ). Các bước **hội tụ lưới, quét góc/phân cực, bản đồ trường** cần
thêm nghiên cứu trong COMSOL và được liệt kê trong báo cáo `verify_*.json` như bước thủ công.

## Cấu hình

Thứ tự ưu tiên: **giá trị mặc định → file TOML → `--set` → tuỳ chọn CLI riêng**.

```powershell
# dùng file khác
mpa-ga run --config configs/my_run.toml
# ghi đè từng khoá bất kỳ
mpa-ga run --mock --set ga.pop=48 --set target.alpha_off=0.3 --set "target.Q_ref=[25, 25]"
```

Xem toàn bộ khoá trong [configs/default.toml](configs/default.toml).

## Phát triển

```powershell
ruff check src
ruff format src
```

## Khác biệt so với code trong tài liệu

Thuật toán, miền gen, công thức fitness và toán tử GA giữ nguyên. Thay đổi:

- Tách file đơn thành package `src/mpa_ga`, có type hint, docstring, `logging` thay `print`.
- Bỏ biến global của tiến trình chính; trạng thái tiến trình con gói trong `_WorkerState`.
- Kết quả ghi vào `runs/<timestamp>/` thay vì thư mục hiện hành; lưu kèm phổ của cá thể tốt nhất.
- Theo dõi cá thể tốt nhất qua mọi thế hệ; không lai tạo/đánh giá thêm thế hệ sau thế hệ cuối.
- `band_metrics`: thêm kiểm tra cửa sổ rỗng.
- `ComsolEvaluator`: kiểm tra file template tồn tại, `model.clear()` đặt trong `finally`,
  ghi thêm tham số `gam_scale` (dùng cho Monte Carlo), truyền `cores` từ cấu hình.
- Mock: hệ số tổn hao nhân thêm `gam_scale` để `verify --mock` có ý nghĩa.
- Hạt giống S1 có n1 = 10 nằm ngoài miền [0,5; 6]; `repair` cắt về 6 (giữ như tài liệu, có ghi chú).
- Thông báo cuối `build_template` tham chiếu đúng Bảng 2 (tài liệu ghi nhầm "Table 4").
- Bổ sung: điều kiện dừng (c), Nelder–Mead, `verify`, `plot`, cấu hình TOML.
