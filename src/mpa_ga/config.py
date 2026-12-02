"""Định nghĩa cấu trúc cấu hình (dataclass), nạp file TOML/JSON và ghi đè từ CLI."""

from __future__ import annotations

# ast.literal_eval: phân tích an toàn chuỗi thành kiểu Python; tomllib: đọc TOML chuẩn Py3.12
import ast
import json
import tomllib

# dataclasses: tạo lớp chứa dữ liệu tự sinh __init__; asdict: đổi dataclass thành dict;
# fields: liệt kê tên các trường của dataclass
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any


# --- Nhóm tham số chạy & môi trường -----------------------------------------
@dataclass
class RunConfig:
    # Đường dẫn tới file mẫu COMSOL (.mph) đã hoàn thiện vật lý/lưới/study
    template: str = "templates/absorber_template_geom.mph"
    # Số tiến trình COMSOL chạy song song (giới hạn bởi bản quyền COMSOL)
    workers: int = 1
    # Số nhân CPU cấp cho mỗi phiên COMSOL
    cores: int = 1
    # True -> dùng mô hình giả lập CMT (không cần COMSOL); False -> chạy COMSOL thật
    mock: bool = False
    # Hạt giống ngẫu nhiên giúp tái lập kết quả GA và Monte Carlo
    seed: int = 1
    # Thư mục gốc chứa các thư mục con runs/<timestamp>/
    out_dir: str = "runs"
    # 0 = giải 1 lần cả lưới (nhanh nhất); >0 = chia lô để in tiến độ %
    freq_batch: int = 0


# --- Nhóm tham số phổ mục tiêu (Mục 6.3, 6.4) --------------------------------
@dataclass
class TargetConfig:
    # Hai bước sóng mục tiêu [µm]: λ1 = 4.4 µm, λ2 = 2.2 µm
    targets: tuple[float, ...] = (4.4, 2.2)
    # Hệ số phẩm chất tham chiếu Q_ref trong công thức (18)
    Q_ref: tuple[float, ...] = (20.0, 20.0)
    # Nửa bề rộng tương đối của cửa sổ tìm đỉnh W_k = [0.92 λ_k, 1.08 λ_k]
    win_rel: float = 0.08
    # Trọng số phạt hấp thụ ngoài dải α trong công thức (18)
    alpha_off: float = 0.5
    # Bước nhảy lấy mẫu thưa lưới bước sóng khi test nhanh (1 = đủ 129 điểm)
    grid_stride: int = 1


# --- Nhóm tham số ràng buộc hình học & chế tạo (Mục 6.2) ----------------------
@dataclass
class GeometryConfig:
    # Bề rộng chi tiết tối thiểu w_min [nm] (ràng buộc quang khắc EBL)
    w_min: float = 100.0
    # Khoảng hở tối thiểu giữa hai ô lân cận và giữa nhuỵ–tràng hoa g_min [nm]
    g_min: float = 100.0
    # Số đỉnh đa giác xấp xỉ mỗi đường cong Gielis
    n_theta: int = 96
    # Tỉ lệ diện tích tối thiểu sau phép mở hình thái (16): |O(T)| / |T| >= 0.97
    open_ratio_min: float = 0.97
    # Bán kính tối thiểu để có nhuỵ [nm]; R_i < 50 nm -> bỏ nhuỵ
    R_i_min: float = 50.0


# --- Nhóm tham số thuật toán di truyền (Bảng 5) -------------------------------
@dataclass
class GAConfig:
    # Kích thước quần thể N
    pop: int = 32
    # Số thế hệ tối đa G
    gens: int = 30
    # Số cá thể tốt nhất giữ nguyên sang thế hệ sau (elitism)
    n_elite: int = 2
    # Xác suất lai ghép SBX p_c
    p_cx: float = 0.9
    # Chỉ số phân bố lai ghép η_c (lớn -> con gần cha mẹ)
    eta_cx: float = 15.0
    # Chỉ số phân bố đột biến đa thức η_m
    eta_mut: float = 20.0
    # Kích thước giải đấu k khi chọn lọc
    tour_k: int = 3
    # Tỉ lệ cá thể di cư ngẫu nhiên mỗi thế hệ (10 %)
    immigrant_frac: float = 0.10
    # Số thế hệ liên tiếp không cải thiện trước khi dừng do trì trệ
    stall_gens: int = 8
    # Ngưỡng cải thiện tối thiểu ΔF để không bị tính là trì trệ
    stall_tol: float = 1e-3
    # Số chữ số thập phân làm tròn gen khi tạo khoá bộ nhớ đệm (cache)
    cache_round: int = 1
    # Dừng sớm ngay khi cá thể tốt nhất đạt mọi ngưỡng của Bảng 4
    early_stop: bool = True


# --- Nhóm ngưỡng nghiệm thu Bảng 4 --------------------------------------------
@dataclass
class ThresholdConfig:
    # Độ hấp thụ tối thiểu tại bước sóng mục tiêu A(λ_k) >= 0.90
    A_min: float = 0.90
    # Độ lệch đỉnh tương đối tối đa |λ_pk - λ_k| / λ_k <= 1 %
    detune_rel_max: float = 0.01
    # Hệ số phẩm chất tối thiểu Q_k >= 10
    Q_min: float = 10.0
    # Hấp thụ ngoài dải trung bình tối đa A_off <= 0.15
    A_off_max: float = 0.15
    # Sai lệch cân bằng năng lượng tối đa |A_Q - (1 - R)| <= 0.02
    balance_max: float = 0.02


# --- Nhóm tham số tinh chỉnh cục bộ Nelder–Mead (Mục 7.2) --------------------
@dataclass
class RefineConfig:
    # Ngân sách số lần đánh giá tối đa cho Nelder–Mead
    max_eval: int = 40
    # Bước khởi tạo simplex ban đầu (tính theo tỉ lệ trên miền giá trị mỗi gen)
    init_step: float = 0.05


# --- Nhóm tham số kiểm chứng sau tối ưu (Mục 9, Bảng 6) -----------------------
@dataclass
class VerifyConfig:
    # Số mẫu Monte Carlo kiểm tra dung sai chế tạo
    mc_samples: int = 50
    # Sai số chế tạo ±10 nm cho R_o, w_r, R_i
    tol_nm: float = 10.0
    # Sai số bề dày lớp đệm ±5 % cho t_d
    td_rel: float = 0.05
    # Khoảng biến thiên hệ số tăng tổn hao s_γ ∈ [1, 3] của màng Au
    gam_scale: tuple[float, float] = (1.0, 3.0)
    # Tỉ lệ mẫu Monte Carlo bắt buộc phải đạt ngưỡng (>= 90 %)
    pass_frac: float = 0.90
    # Khoảng hợp lệ cho tỉ số tốc độ suy hao γ_r / γ_a khi khớp CMT
    cmt_ratio: tuple[float, float] = (0.8, 1.25)


# --- Cấu hình tổng hợp toàn project ------------------------------------------
@dataclass
class Config:
    # field(default_factory=...): tạo instance mặc định riêng cho mỗi lần khởi tạo Config
    run: RunConfig = field(default_factory=RunConfig)
    target: TargetConfig = field(default_factory=TargetConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    ga: GAConfig = field(default_factory=GAConfig)
    threshold: ThresholdConfig = field(default_factory=ThresholdConfig)
    refine: RefineConfig = field(default_factory=RefineConfig)
    verify: VerifyConfig = field(default_factory=VerifyConfig)

    def to_dict(self) -> dict[str, Any]:
        """Chuyển toàn bộ cây cấu hình sang dict lồng nhau để lưu vào config.json."""
        # asdict(): hàm của dataclasses chuyển đệ quy dataclass -> dict
        return asdict(self)


def _coerce(value: Any, current: Any) -> Any:
    """Ép kiểu giá trị đọc từ TOML/CLI cho khớp với kiểu mặc định hiện tại."""
    if isinstance(current, tuple):
        return tuple(value)
    if isinstance(current, bool):
        return bool(value)
    # Lưu ý trong Python bool là lớp con của int nên phải loại trừ bool trước khi ép int
    if isinstance(current, int) and not isinstance(value, bool):
        return int(value)
    if isinstance(current, float):
        return float(value)
    return value


def _apply(cfg: Config, section: str, key: str, value: Any) -> None:
    """Gán một cặp ``section.key = value`` vào đối tượng ``cfg`` sau khi kiểm tra hợp lệ."""
    # getattr(): lấy thuộc tính con (vd cfg.ga) theo tên chuỗi
    sub = getattr(cfg, section, None)
    if sub is None or not is_dataclass(sub):
        raise KeyError(f"unknown config section [{section}]")
    # fields(sub): lấy danh sách trường hợp lệ của dataclass con
    names = {f.name for f in fields(sub)}
    if key not in names:
        raise KeyError(f"unknown config key {section}.{key}")
    # setattr(): gán lại giá trị thuộc tính đã ép kiểu
    setattr(sub, key, _coerce(value, getattr(sub, key)))


def _parse_literal(text: str) -> Any:
    """Chuyển chuỗi sau dấu ``=`` của ``--set`` thành kiểu Python (bool, số, list hoặc str)."""
    low = text.strip().lower()
    if low in ("true", "false"):
        return low == "true"
    try:
        # ast.literal_eval(): đánh giá an toàn số, list [25, 25], tuple... (không thực thi mã)
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def load_config(
    path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
    sets: list[str] | None = None,
) -> Config:
    """Tạo Config theo thứ tự ưu tiên: mặc định <- file TOML/JSON <- ``--set`` <- cờ CLI.

    Các mục trong ``overrides`` có giá trị ``None`` sẽ được bỏ qua để không ghi đè file.
    """
    cfg = Config()
    if path:
        path = Path(path)
        if path.suffix.lower() == ".json":
            # Trường hợp nạp lại config.json đã lưu trong thư mục runs/<timestamp>/
            data = json.loads(path.read_text(encoding="utf-8"))
        else:
            # tomllib.load() yêu cầu file mở ở chế độ nhị phân ("rb")
            with open(path, "rb") as fh:
                data = tomllib.load(fh)
        for section, table in data.items():
            for key, value in table.items():
                _apply(cfg, section, key, value)
    for item in sets or []:
        # partition("="): tách "a.b=val" thành ("a.b", "=", "val")
        dotted, _, raw = item.partition("=")
        section, _, key = dotted.strip().partition(".")
        _apply(cfg, section, key, _parse_literal(raw))
    for dotted, value in (overrides or {}).items():
        if value is None:
            continue
        section, _, key = dotted.partition(".")
        _apply(cfg, section, key, value)
    return cfg
