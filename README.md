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
│   ├── default.toml           # Cấu hình mặc định dải LWIR 6–14 um (mục tiêu 13.0 & 10.0 um)
│   └── paper_2_6um.toml       # Preset gốc của bài báo (dải 2–6 um, mục tiêu 4.4 & 2.2 um)
├── templates/                 # Thư mục lưu file mẫu COMSOL (.mph)
│   └── .gitkeep               # Giữ chỗ để Git theo dõi thư mục rỗng templates/
├── tests/                     # Bộ unit test kiểm thử cấu hình, artifact và giả lập lỗi COMSOL
│   ├── test_artifacts.py      # Kiểm thử xuất geom.png, spectrum.png, summary.json, model.mph & cây thư mục
│   ├── test_config_params.py  # Kiểm thử cấu hình TOML 6–14 um, 2–6 um, lưới bước sóng & miền gen
│   └── test_resilience.py     # Giả lập COMSOL disconnect, restart, chống bẩn cache & checkpoint MC
├── runs/                      # (tự tạo khi chạy) Mỗi lần chạy tạo 1 thư mục runs/<timestamp>[-mock]/
│   └── <timestamp>/           # Ví dụ: 20261208-221500/
│       ├── config.json        # Bản chụp đầy đủ cấu hình (TOML + CLI/--set) dùng cho --resume/refine/verify
│       ├── run.log            # Nhật ký chạy GA & COMSOL (tiến độ %, điểm F, thời gian, ETA, reconnect)
│       ├── eval_cache.jsonl   # Bộ nhớ đệm bền vững từng cá thể (JSON Lines) giúp --resume không giải lại
│       ├── ga_log.csv         # Bảng top-K cá thể mỗi thế hệ (gen, rank, F, 13 gen, A_t, Q, A_off, balance)
│       ├── ga_best.json       # Cá thể tốt nhất sau pha GA (13 gen, phổ A(λ), lịch sử hội tụ, tiêu chí đạt/chưa)
│       ├── refine_best.json   # (khi bật --refine) Cá thể tốt nhất sau tinh chỉnh cục bộ Nelder–Mead
│       ├── refine.log         # (khi chạy lệnh `mpa-ga refine` riêng) Nhật ký pha tinh chỉnh cục bộ
│       ├── spectrum.png       # (khi bật --plot hoặc lệnh `plot`) Biểu đồ phổ hấp thụ A(λ) tổng kết cuối cùng
│       ├── convergence.png    # (khi bật --plot hoặc lệnh `plot`) Biểu đồ hội tụ best F / mean F qua các thế hệ
│       ├── verify.log         # (khi chạy lệnh `verify`) Nhật ký kiểm chứng CMT và Monte Carlo
│       ├── verify_<stem>_mc.jsonl  # (khi chạy `verify`) Checkpoint từng mẫu Monte Carlo hỗ trợ chạy tiếp
│       ├── verify_<stem>.json      # (khi chạy `verify`) Kết quả khớp CMT và tỷ lệ đạt dung sai Monte Carlo
│       ├── best/              # Luôn tự cập nhật bản mới nhất của cá thể có điểm F cao nhất hiện tại
│       │   ├── geom.png       # Ảnh mặt cắt 2D bộ cộng hưởng Gielis trên ô đơn vị P×P (tuỳ run.save_plots)
│       │   ├── spectrum.png   # Ảnh phổ hấp thụ A(λ), vùng ngoài dải và chú thích A, Q (tuỳ run.save_plots)
│       │   ├── model.mph      # File COMSOL nhẹ: chỉ Hình học + Tham số sau m.clear() (~50–200 KB, tuỳ run.save_mph)
│       │   └── summary.json   # Tóm tắt gọn 13 gen, điểm F, mets, A_off, balance và thông số hình học
│       ├── ga/                # Kết quả chi tiết từng cá thể hợp lệ trong pha GA (khi save_plots/save_mph="all")
│       │   └── the_he_00/     # Thư mục theo từng thế hệ (the_he_00, the_he_01, ...)
│       │       └── ca_the_01_F+0.0832/  # Thứ tự cá thể trong thế hệ + điểm Fitness F (4 chữ số thập phân)
│       │           ├── geom.png         # Ảnh mặt cắt 2D ô đơn vị của cá thể này
│       │           ├── spectrum.png     # Ảnh phổ hấp thụ A(λ) của cá thể này
│       │           ├── model.mph        # File COMSOL nhẹ (chỉ Hình học + Tham số; bỏ qua khi chạy --mock)
│       │           └── summary.json     # Thông số 13 gen, điểm F và các chỉ số phổ của cá thể này
│       └── refine/            # Kết quả từng bước đánh giá trong pha tinh chỉnh cục bộ (--refine)
│           └── buoc_01_F+0.4120/        # Bước tinh chỉnh thứ 01 + điểm Fitness F
│               ├── geom.png             # Ảnh mặt cắt 2D của bước tinh chỉnh này
│               ├── spectrum.png         # Ảnh phổ hấp thụ A(λ) của bước tinh chỉnh này
│               ├── model.mph            # File COMSOL nhẹ (chỉ Hình học + Tham số)
│               └── summary.json         # Thông số 13 gen và chỉ số phổ của bước tinh chỉnh này
└── src/                       # Thư mục gốc mã nguồn (src-layout)
    └── mpa_ga/                # Package Python chính
        ├── __init__.py        # Khởi tạo package mpa_ga và khai báo __version__
        ├── __main__.py        # Entry point cho `python -m mpa_ga`; gọi freeze_support() cho Windows
        ├── cli.py             # CLI `mpa-ga` (build-template, run, refine, verify, plot)
        ├── cache.py           # Bộ nhớ đệm bền vững trên đĩa (eval_cache.jsonl) hỗ trợ --resume
        ├── config.py          # Dataclass cấu hình, đọc TOML/JSON và ghi đè qua --set / CLI
        ├── genes.py           # 13 gen (Bảng 3), decode/encode, repair Lamarck, LHS, 4 hạt giống tài liệu
        ├── geometry.py        # Siêu công thức Gielis (tràng hoa-nhụy) và ràng buộc chế tạo (14)-(16)
        ├── spectrum.py        # Lưới bước sóng, đặc trưng phổ (17), fitness (18)-(19), Bảng 4
        ├── evaluation.py      # Đánh giá 1 cá thể (F=-1 / -0.5), lưu .mph tạm và _WorkerState mỗi worker
        ├── operators.py       # Toán tử GA: giải đấu, lai ghép SBX (20), đột biến đa thức (21)
        ├── ga.py              # Vòng lặp GA: cache, song song, elitism, di cư 10%, log CSV/JSON, lưu từng cá thể
        ├── refine.py          # Tinh chỉnh cục bộ Nelder-Mead trên các gen thực, lưu từng bước & cập nhật best/
        ├── verify.py          # Kiểm chứng Mục 9: khớp CMT (9) và Monte Carlo dung sai chế tạo
        ├── plotting.py        # Vẽ geom.png, spectrum.png, convergence.png và đóng gói artifact từng cá thể
        ├── template.py        # Tạo mẫu COMSOL ban đầu (Phụ lục B: hình học, vật liệu, biến, intop_metal)
        ├── io.py              # Tạo thư mục runs/<timestamp>/, đọc/ghi JSON và cấu hình logging
        └── evaluators/        # Subpackage các bộ đánh giá phổ hấp thụ
            ├── __init__.py    # Protocol Evaluator và factory make_evaluator() chọn COMSOL hoặc Mock
            ├── comsol.py      # Điều khiển COMSOL qua MPh/JPype (dựng wp1, giải std1, auto-reconnect, save .mph)
            └── mock.py        # Mô hình thay thế CMT (--mock) để kiểm thử pipeline không cần COMSOL
```

---

## 4. Cách chạy project

### 4.1. Các case kiểm thử (Test)

Chạy kiểm thử theo thứ tự từ nhanh đến chậm để xác nhận môi trường và kết nối COMSOL trước khi chạy thật nhiều giờ:

1. **Test nhanh toàn bộ pipeline không cần COMSOL (`--mock`)** *(mất ~5–10 giây)*:
   ```bat
   mpa-ga run --mock --gens 5 --pop 12 --workers 2 --refine --plot
   ```
   Kiểm tra thư mục `runs\<timestamp>-mock\` sinh đủ: `config.json`, `eval_cache.jsonl`, `ga_log.csv`, `ga_best.json`, `refine_best.json`, `spectrum.png`, `convergence.png`, `run.log`.

2. **Test riêng các lệnh `refine`, `verify`, `plot` với `--mock`**:
   ```bat
   mpa-ga refine runs\<timestamp>-mock\ga_best.json --mock
   mpa-ga verify runs\<timestamp>-mock\refine_best.json --mock --workers 2 --samples 10
   mpa-ga plot   runs\<timestamp>-mock\refine_best.json
   ```

3. **Test kết nối COMSOL thật siêu nhanh (5 điểm tần số, 1 thế hệ, 4 cá thể)** *(mất ~5–10 phút)*:
   ```bat
   mpa-ga run --workers 1 --cores 10 --gens 1 --pop 4 --plot --set target.grid_stride=50 --set run.freq_batch=1
   ```
   - `target.grid_stride=50`: lấy thưa lưới bước sóng còn 5 điểm (luôn giữ đúng 2 bước sóng mục tiêu 4,4 µm và 2,2 µm).
   - `run.freq_batch=1`: in tiến độ `%` và thời gian sau từng tần số để theo dõi trực tiếp tốc độ giải của COMSOL.

4. **Test COMSOL thật kèm tinh chỉnh cục bộ (`--refine`) ngắn** *(chỉ 5 eval refine)*:
   ```bat
   mpa-ga run --workers 1 --cores 10 --gens 1 --pop 4 --refine --plot --set target.grid_stride=50 --set run.freq_batch=1 --set refine.max_eval=5
   ```

5. **Test `verify` với COMSOL thật trên ít mẫu (3 mẫu Monte Carlo, 5 điểm tần số)**:
   ```bat
   mpa-ga verify runs\<timestamp>\ga_best.json --workers 1 --cores 10 --samples 3 --set target.grid_stride=50 --set run.freq_batch=1
   ```

---

### 4.2. Tạo mẫu COMSOL và hoàn thiện trong GUI

```bat
mpa-ga build-template --out templates/absorber_template_geom.mph --cores 4
```

Mở `templates/absorber_template_geom.mph` bằng COMSOL GUI, hoàn thiện vật lý, lưới và nghiên cứu theo **Bảng 2** của đề bài (giữ đúng các tag):

| Nút (tag) | Thiết lập bắt buộc |
|---|---|
| Vật lý `ewfd` | *Electromagnetic Waves, Frequency Domain*; PML (Cartesian, `z`) trên miền `pml`; *Periodic Condition* kiểu Floquet cho cặp mặt `x` và cặp mặt `y` (vectơ $k_F$ lấy từ cổng); *Port 1* kiểu Periodic trên `s_port`, bật kích thích, công suất `P_in`, $E_0 = (1, 0, 0)$, bật *Activate slit condition on interior port*, góc cực $\theta = 0$; *PEC* ở đáy. |
| Lưới `mesh1` | *Copy Face* cho 2 cặp mặt tuần hoàn; tứ diện tự do với $h_{\max} = \min(t_d/3, 30\text{ nm})$ trong lớp đệm, $15\text{ nm}$ trên biên kim loại, $\lambda_{\min}/8$ trong không khí; PML *Swept* 8 lớp. |
| Nghiên cứu `std1` | *Frequency Domain* (feature `freq`), `plist` do Python ghi; bộ giải trực tiếp MUMPS; tuỳ chọn Adaptive Frequency Sweep (AWE). |
| Dữ liệu | Tập dữ liệu `Study 1//Solution 1`; đại lượng `intop_metal(ewfd.Qh)/P_in` và `ewfd.Rtotal` (hoặc `1-abs(ewfd.S11)^2` với mẫu 1 cổng tuỳ biến). |

> `ComsolEvaluator` tự động nhận diện quy ước của file `.mph` (tên tham số `P`/`L1`, `t_d`/`td`, `t_m`/`tm`/`H6`, đơn vị `m`/`um`/`nm`, gốc ô `center`/`corner`, vật lý `ewfd`/`emw`, biểu thức `intop_metal` hay `|S11|^2`) và tắt sẵn Parametric Sweep (`param`) nếu có.

---

### 4.3. Các case chạy thật với COMSOL (đủ lưới 129 điểm bước sóng)

1. **Chạy thật chuẩn trên laptop 16 GB RAM (khuyến nghị `--workers 1`, tránh hết RAM)**:
   ```bat
   mpa-ga run --workers 1 --cores 10 --refine --plot
   ```
   *(Dùng mặc định trong `configs/default.toml`: `pop=32`, `gens=30`, `grid_stride=1` [129 điểm], `freq_batch=0` [giải 1 lần cả lưới nhanh nhất], `refine.max_eval=40`.)*

2. **Chạy thật muốn thấy log tiến độ từng lô 16 tần số**:
   ```bat
   mpa-ga run --workers 1 --cores 10 --refine --plot --set run.freq_batch=16
   ```

3. **Chạy thật chỉ định file `.mph` riêng, cấu hình riêng hoặc đổi tham số GA**:
   ```bat
   mpa-ga run --template templates/absorber_template.mph --workers 1 --cores 10 --gens 30 --pop 32 --seed 42 --refine --plot
   mpa-ga run --config configs/custom.toml --workers 1 --cores 10 --set ga.pop=48 --set ga.gens=40 --set target.alpha_off=0.3
   ```

4. **Chạy thật trên máy trạm nhiều RAM (≥ 64 GB) và nhiều license COMSOL**:
   ```bat
   mpa-ga run --workers 4 --cores 4 --refine --plot
   ```
   *(Lưu ý: mỗi worker mở 1 tiến trình COMSOL server riêng; tổng nhân CPU sử dụng ≈ `workers × cores`.)*

5. **Chạy tách từng bước sau khi GA xong (tinh chỉnh, kiểm chứng 50 mẫu Monte Carlo, vẽ lại đồ thị)**:
   ```bat
   mpa-ga refine runs\20261205-155512\ga_best.json --workers 1 --cores 10
   mpa-ga verify runs\20261205-155512\refine_best.json --workers 1 --cores 10 --samples 50
   mpa-ga plot   runs\20261205-155512\refine_best.json
   ```

- Đầu ra lưu trong `runs\<timestamp>\`: `config.json`, `eval_cache.jsonl` (lưu từng cá thể ngay khi xong), `ga_log.csv`, `ga_best.json`, `refine_best.json` (nếu có `--refine`), `verify_*_mc.jsonl` & `verify_*.json` (sau `verify`), `spectrum.png`, `convergence.png` (nếu có `--plot`), `run.log` / `refine.log` / `verify.log`.

---

### 4.4. Cơ chế tự phục hồi & Hướng dẫn chạy tiếp (`--resume`) chi tiết

#### Cơ chế tự động bảo vệ khi chạy dài nhiều giờ
- **Tự khởi động lại COMSOL Server**: Nếu tiến trình `comsolmphserver.exe` bị sập / ngắt kết nối giữa chừng (`Not connected to a server`), `ComsolEvaluator` sẽ tự động đóng kết nối chết, khởi chạy server COMSOL mới (RAM sạch từ đầu), nạp lại file `.mph` và chạy lại cá thể đang giải (tối đa **2 lần retry**). Nếu vẫn sập sau 2 lần retry, chương trình dừng có kiểm soát và in sẵn lệnh `--resume` thay vì đốt tiếp eval với `F = -0.5`.
- **Cache sạch, chống mất dữ liệu**:
  - Mỗi cá thể giải xong đều được xả ngay (`flush`) xuống `eval_cache.jsonl`.
  - Các kết quả lỗi COMSOL tạm thời (`F = -0.5`) **không được ghi** vào `eval_cache.jsonl` và sẽ tự động bị bỏ qua khi nạp lại bằng `--resume` để COMSOL mô phỏng lại các cá thể đó.

#### Cách `--resume` cho từng trường hợp bị ngắt (Ctrl+C, mất điện, máy tắt, sập COMSOL)

1. **Chạy tiếp GA đang chạy dở (và làm tiếp `--refine --plot` sau khi GA xong)**:
   ```bat
  mpa-ga run --resume runs\20261205-155512 --refine --plot 
   ```
   - Tự động đọc lại `runs\20261205-155512\config.json` (giữ nguyên `seed`, `pop`, `gens`, `template`, `grid_stride`...) và nạp `eval_cache.jsonl`.
   - Toàn bộ cá thể đã giải ở các thế hệ trước sẽ hit cache ngay lập tức (~0 giây), chỉ chạy COMSOL cho các cá thể mới hoặc các cá thể trước đó bị lỗi `-0.5`.

2. **Chạy tiếp GA nhưng muốn thay đổi tham số phần cứng hoặc tăng thêm thế hệ**:
   ```bat
   mpa-ga run --resume runs\20261205-155512 --workers 1 --cores 12 --gens 40 --refine --plot --set run.freq_batch=16
   ```
   *(Lưu ý: **không** nên đổi `--seed`, `--pop` hoặc `target.grid_stride` khi `--resume` nếu muốn tái sử dụng tối đa cache cũ.)*

3. **Chạy tiếp bước `refine` khi GA đã xong (`ga_best.json` đã có) nhưng `refine` bị ngắt giữa chừng**:
   ```bat
   mpa-ga refine runs\20261205-155512\ga_best.json --workers 1 --cores 10
   ```
   - `refine` tự nạp chung `runs\20261205-155512\eval_cache.jsonl`, nên các điểm Nelder–Mead đã giải thành công trước khi bị ngắt sẽ được lấy lại từ cache ngay lập tức.
   - Sau đó vẽ lại cả phổ và đường hội tụ bằng:
     ```bat
     mpa-ga plot runs\20261205-155512\refine_best.json
     ```

4. **Chạy tiếp bước `verify` khi Monte Carlo bị ngắt giữa chừng (ví dụ dừng ở mẫu 32/50)**:
   ```bat
   mpa-ga verify runs\20261205-155512\refine_best.json --workers 1 --cores 10 --samples 50
   ```
   - `verify` tự động đọc checkpoint `verify_refine_best_mc.jsonl` nằm cùng thư mục, bỏ qua 32 mẫu đã hoàn thành và chỉ chạy tiếp 18 mẫu còn lại.

---

### 4.5. Bảng tham số đầy đủ (Full CLI Options)

#### Tham số dùng chung cho `run`, `refine`, `verify`, `plot`

| Cờ CLI | Kiểu | Mô tả |
|---|---|---|
| `--config PATH` | đường dẫn | File cấu hình TOML/JSON (mặc định `configs/default.toml`, hoặc `config.json` trong thư mục run khi `--resume`/`refine`/`verify`/`plot`) |
| `--set SECTION.KEY=VALUE` | lặp lại được | Ghi đè bất kỳ khoá cấu hình nào (ưu tiên cao hơn file config; ví dụ `--set ga.pop=48 --set run.freq_batch=16`) |
| `--mock` | cờ bật | Dùng mô hình thay thế CMT, không cần COMSOL |
| `--template PATH` | đường dẫn | Đường dẫn tới file mẫu COMSOL `.mph` |
| `--workers N` | số nguyên | Số phiên COMSOL song song (`1` = chạy trong tiến trình chính, ít RAM nhất) |
| `--cores N` | số nguyên | Số nhân CPU cấp cho mỗi phiên COMSOL |
| `--seed N` | số nguyên | Hạt giống ngẫu nhiên cho GA và Monte Carlo |
| `-v`, `--verbose` | cờ bật | Bật log mức `DEBUG` chi tiết |

#### Tham số riêng của từng lệnh con

| Lệnh con | Cú pháp & tham số riêng |
|---|---|
| `build-template` | `mpa-ga build-template [--out templates/absorber_template_geom.mph] [--cores N] [-v]` |
| `run` | `mpa-ga run [tham số chung] [--gens N] [--pop N] [--out-dir DIR] [--resume RUN_DIR] [--refine] [--plot]` |
| `refine` | `mpa-ga refine <path/to/ga_best.json> [tham số chung]` |
| `verify` | `mpa-ga verify <path/to/best.json> [tham số chung] [--samples N]` |
| `plot` | `mpa-ga plot <path/to/best.json> [tham số chung]` |

#### Các khoá `--set SECTION.KEY=VALUE` hỗ trợ (theo `configs/default.toml`)

- Mặc định dùng `configs/default.toml` (dải **6–14 µm**, mục tiêu đơn **10,0 µm**).
- Muốn chạy lại bộ thông số gốc của bài báo (dải **2–6 µm**, mục tiêu **4,4 & 2,2 µm**), thêm `--config configs/paper_2_6um.toml`.

| Nhóm | Khoá & giá trị mặc định (`configs/default.toml`) | Ý nghĩa |
|---|---|---|
| `run` | `template="templates/absorber_template_geom.mph"`, `workers=1`, `cores=1`, `mock=false`, `seed=1`, `out_dir="runs"`, `freq_batch=0`, `save_plots="all"`, `save_mph="all"` | Môi trường chạy; `freq_batch=0` giải 1 lần cả lưới, `>0` chia lô in `%`; `save_plots`/`save_mph` nhận `"all" \| "best" \| "none"` |
| `comsol` | `wp_tag="wp1"`, `study="Study 1"`, `dataset="Study 1//Solution 1"`, `max_reconnects=2` | Tag COMSOL và số lần tự khởi động lại server khi mất kết nối |
| `target` | `targets=[10.0]`, `Q_ref=[20.0]`, `win_rel=0.08`, `alpha_off=0.5`, `grid_stride=1`, `lam_min=6.0`, `lam_max=14.0`, `lam_step=0.2`, `clip_grid=true`, `fine_rel=0.03`, `fine_step_rel=0.002`, `mid_rel=0.10`, `mid_step_rel=0.01`, `off_band_q_mult=3.0` | Dải khảo sát, mục tiêu và mật độ lưới bước sóng |
| `genes` | `P=[2000, 5800]`, `t_d=[20, 600]`, `t_m=[50, 200]`, `R_o=[500, 2800]`, `w_r=[100, 2800]`, `R_i=[0, 1600]`, `n1_o/n1_i=[0.5, 6]`, `n2_o/n2_i=[0.5, 12]`, `m_o_values=[0,4,8,12]`, `m_i_values=[0,4,8]`, `materials=["Al2O3","SiO2","Si"]`, `seeds=[...]` | Miền tìm kiếm 13 gen và 4 hạt giống khởi tạo |
| `geometry` | `w_min=100.0`, `g_min=100.0`, `n_theta=96`, `open_ratio_min=0.97`, `R_i_min=50.0` | Ràng buộc hình học EBL (14)–(16) |
| `ga` | `pop=32`, `gens=30`, `n_elite=2`, `p_cx=0.9`, `eta_cx=15.0`, `eta_mut=20.0`, `pm=0.0`, `tour_k=3`, `immigrant_frac=0.1`, `stall_gens=8`, `stall_tol=1e-3`, `cache_round=1`, `early_stop=true`, `log_top_k=5`, `f_infeasible=-1.0`, `f_failed=-0.5` | Siêu tham số thuật toán di truyền (Bảng 5); `pm<=0` tự tính `1/13` |
| `threshold` | `A_min=0.90`, `detune_rel_max=0.01`, `Q_min=10.0`, `A_off_max=0.15`, `balance_max=0.02`, `check_balance=false` | Ngưỡng nghiệm thu Bảng 4 (mặc định chỉ kiểm tra điều kiện 1, 2, 3, 5; bật `check_balance=true` để kiểm tra thêm cân bằng năng lượng) |
| `refine` | `max_eval=40`, `init_step=0.05`, `xatol=1e-3`, `fatol=1e-4` | Ngân sách, bước simplex và sai số hội tụ cho Nelder–Mead |
| `verify` | `mc_samples=50`, `tol_nm=10.0`, `td_rel=0.05`, `gam_scale=[1.0, 3.0]`, `pass_frac=0.90`, `cmt_ratio=[0.8, 1.25]` | Tham số kiểm chứng Monte Carlo và khớp CMT (Bảng 6) |

#### Ví dụ thay đổi tham số trực tiếp trong lệnh chạy

> **Thứ tự ưu tiên tham số**: Giá trị mặc định trong code < file `--config` (`configs/default.toml`) < cờ `--set SECTION.KEY=VALUE` < các cờ CLI riêng (`--workers`, `--cores`, `--gens`, `--pop`, `--seed`, `--template`, `--mock`, `--out-dir`).
> Mọi tham số thực tế đều được lưu lại trong `runs/<timestamp>/config.json` để dễ đối chiếu và `--resume`.

1. **Đổi chế độ lưu ảnh 2D / phổ và file COMSOL `.mph`** *(mặc định đều là `all`)*:
   ```bat
   :: Lưu ảnh mọi cá thể nhưng chỉ lưu model.mph cho cá thể tốt nhất (best/)
   mpa-ga run --workers 1 --cores 10 --refine --plot --set run.save_plots=all --set run.save_mph=best

   :: Tắt hoàn toàn lưu thư mục từng cá thể, chỉ giữ file tổng kết ở thư mục gốc
   mpa-ga run --workers 1 --cores 10 --refine --plot --set run.save_plots=none --set run.save_mph=none
   ```

2. **Đổi quy mô GA (số thế hệ, số cá thể, điều kiện dừng) và ngân sách tinh chỉnh**:
   ```bat
   mpa-ga run --workers 1 --cores 10 --gens 15 --pop 16 --refine --plot --set ga.stall_gens=5 --set refine.max_eval=20
   ```

3. **Thay đổi số điểm tần số để tăng tốc pha GA** *(trên mặc định 6–14 µm, mục tiêu đơn 10,0 µm)*:
   - **Cách nhanh nhất — dùng `target.grid_stride`** (lấy thưa đều toàn lưới nhưng luôn giữ đúng bước sóng mục tiêu `10.0 µm` và 2 đầu mút `6.0 µm`, `14.0 µm`):

     | Lệnh `--set` | Số điểm tần số | Tốc độ ước tính so với mặc định |
     |---|---:|---|
     | `target.grid_stride=1` *(mặc định)* | **75 điểm** | 1× (đầy đủ nhất) |
     | `target.grid_stride=2` | **39 điểm** | ~1,9× nhanh hơn |
     | `target.grid_stride=3` | **26 điểm** | ~2,9× nhanh hơn |
     | `target.grid_stride=4` | **20 điểm** | ~3,8× nhanh hơn |
     | `target.grid_stride=6` | **14 điểm** | ~5,4× nhanh hơn |
     | `target.grid_stride=10` | **9 điểm** | ~8,3× nhanh hơn |
     | `target.grid_stride=50` | **3 điểm** | ~25× nhanh hơn *(chỉ dùng để test)* |

     ```bat
     :: Chạy nhanh với 20 điểm tần số (grid_stride=4) và in tiến độ mỗi 5 tần số
     mpa-ga run --workers 1 --cores 10 --refine --plot --set target.grid_stride=4 --set run.freq_batch=5
     ```

   - **Cách tinh chỉnh chi tiết từng vùng bước sóng** (`lam_step`: nền ngoài dải, `fine_rel`/`fine_step_rel`: vùng siêu mịn quanh đỉnh, `mid_rel`/`mid_step_rel`: vùng chuyển tiếp):
     ```bat
     :: Giảm xuống còn 36 điểm tần số (giữ mịn vừa quanh đỉnh, thưa vùng nền)
     mpa-ga run --workers 1 --cores 10 --plot --set target.lam_step=0.4 --set target.fine_step_rel=0.005 --set target.mid_step_rel=0.02
     ```

4. **Đổi bước sóng mục tiêu và dải bước sóng khảo sát trực tiếp từ CLI** *(bọc danh sách `[...]` trong dấu ngoặc kép trên Windows)*:
   ```bat
   mpa-ga run --workers 1 --cores 10 --plot --set target.targets="[12.0,9.0]" --set target.lam_min=6.0 --set target.lam_max=14.0 --set target.lam_step=0.25
   ```

5. **Thu hẹp miền tìm kiếm kích thước hình học `P`, `R_o`, `w_r`** *(giảm kích thước lưới COMSOL khi cần)*:
   ```bat
   mpa-ga run --workers 1 --cores 10 --plot --set genes.P="[2000,4200]" --set genes.R_o="[500,2000]" --set genes.w_r="[100,1800]"
   ```

6. **Đổi ngưỡng nghiệm thu hoặc số lần tự kết nối lại COMSOL khi server sập**:
   ```bat
   mpa-ga run --workers 1 --cores 10 --plot --set threshold.A_min=0.85 --set threshold.Q_min=8.0 --set comsol.max_reconnects=5
   ```

7. **Chạy lại cấu hình gốc của bài báo (dải 2–6 µm, mục tiêu 4,4 & 2,2 µm) và ghi đè thêm tham số**:
   ```bat
   mpa-ga run --config configs/paper_2_6um.toml --workers 1 --cores 10 --refine --plot --set run.freq_batch=16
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
