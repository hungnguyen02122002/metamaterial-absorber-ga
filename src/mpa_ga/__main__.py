# Nhập freeze_support từ thư viện chuẩn multiprocessing để bảo vệ spawn tiến trình con trên Windows
from multiprocessing import freeze_support

# Nhập hàm main từ module cli trong cùng package
from .cli import main

# Chỉ chạy khi thực thi trực tiếp bằng `python -m mpa_ga` (không chạy khi bị worker import lại)
if __name__ == "__main__":
    # Kiểm tra nếu là worker con của bản đóng gói .exe trên Windows thì dừng sớm
    freeze_support()
    # Gọi bộ điều phối dòng lệnh chính
    main()
