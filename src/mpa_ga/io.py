"""Các tiện ích quản lý thư mục chạy (run directory), đọc/ghi JSON và cấu hình logging."""

# Cho phép dùng type annotation dạng chuỗi tự động (tránh lỗi tham chiếu kiểu trước khi định nghĩa)
from __future__ import annotations

# json: đọc/ghi định dạng JSON; logging: ghi nhật ký; datetime: lấy dấu thời gian
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

# numpy: kiểm tra các kiểu số đặc thù của NumPy để chuyển sang kiểu chuẩn Python khi lưu JSON
import numpy as np


def _default(o: Any) -> Any:
    """Hàm chuyển đổi các đối tượng không mặc định (NumPy, Path) sang kiểu JSON hiểu được."""
    # isinstance(): kiểm tra đối tượng thuộc lớp chỉ định hay không
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        # .tolist(): chuyển mảng NumPy nhiều chiều thành list lồng nhau của Python
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def save_json(path: str | Path, obj: Any) -> Path:
    """Lưu đối tượng ``obj`` ra file JSON với mã hoá UTF-8 và thụt lề 2 dấu cách."""
    path = Path(path)
    # .mkdir(parents=True, exist_ok=True): tự tạo toàn bộ thư mục cha nếu chưa tồn tại
    path.parent.mkdir(parents=True, exist_ok=True)
    # open(..., encoding="utf-8"): mở file ghi văn bản UTF-8, tự đóng khi thoát khối with
    with open(path, "w", encoding="utf-8") as fh:
        # json.dump(): tuần tự hoá obj thành JSON; default=_default xử lý kiểu NumPy/Path;
        # ensure_ascii=False giữ nguyên tiếng Việt có dấu nếu có
        json.dump(obj, fh, indent=2, default=_default, ensure_ascii=False)
    return path


def load_json(path: str | Path) -> Any:
    """Đọc nội dung file JSON và trả về cấu trúc dữ liệu Python (dict/list)."""
    with open(path, encoding="utf-8") as fh:
        # json.load(): phân tích cú pháp luồng JSON từ file
        return json.load(fh)


def new_run_dir(base: str | Path, tag: str = "") -> Path:
    """Tạo thư mục con mới theo dấu thời gian ``YYYYMMDD-HHMMSS[-tag]`` trong ``base``."""
    # datetime.now().strftime(...): lấy ngày giờ hiện tại và định dạng thành chuỗi
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = Path(base) / (f"{stamp}-{tag}" if tag else stamp)
    # exist_ok=False: báo lỗi nếu trùng tên (tránh ghi đè kết quả lần chạy khác)
    path.mkdir(parents=True, exist_ok=False)
    return path


def setup_logging(log_file: Path | None = None, verbose: bool = False) -> None:
    """Cấu hình hệ thống logging ghi đồng thời ra terminal và file (nếu truyền ``log_file``)."""
    # StreamHandler(): xuất log ra stderr trên màn hình console
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file is not None:
        # FileHandler(): ghi thêm toàn bộ log vào file văn bản UTF-8
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    # logging.basicConfig(force=True): thiết lập định dạng log và ghi đè cấu hình cũ nếu có
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )
