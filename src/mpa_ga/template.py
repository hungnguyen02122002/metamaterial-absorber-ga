"""Tạo file mẫu COMSOL tham số hoá (Phụ lục B của đề bài).

Dựng hình học, selection, vật liệu, biến tán sắc và toán tử tích phân thông qua
MPh + COMSOL Java API. Phần vật lý, lưới và nghiên cứu được hoàn thiện trong
COMSOL GUI theo Bảng 2 rồi lưu thành ``absorber_template.mph``.
"""

from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger(__name__)

# Bảng 12 tham số toàn cục mặc định ghi vào model COMSOL
PARAMETERS: dict[str, str] = {
    "P": "2000[nm]",  # Chu kỳ ô đơn vị
    "t_d": "60[nm]",  # Bề dày lớp đệm điện môi
    "t_m": "80[nm]",  # Bề dày bộ cộng hưởng Au phía trên
    "t_g": "200[nm]",  # Bề dày gương Au đáy
    "H_air": "3000[nm]",  # Chiều cao miền không khí phía trên z = 0
    "z_port": "2500[nm]",  # Cao độ mặt đặt cổng tuần hoàn Port 1
    "t_pml": "1500[nm]",  # Bề dày lớp hấp thụ hoàn hảo PML
    "mat_id": "0",  # Chọn vật liệu lớp đệm: 0 Al2O3, 1 SiO2, 2 Si
    "P_in": "1[W]",  # Công suất sóng tới chuẩn hoá
    "wp_au": "1.37e16[1/s]",  # Tần số plasma Au (mô hình Drude)
    "gam_au": "4.05e13[1/s]",  # Tần số va chạm Au
    "gam_scale": "1",  # Hệ số nhân tổn hao s_gamma (=1 khi tối ưu, [1..3] khi verify)
}

# Các biến hằng số điện môi tán sắc (quy ước thời gian exp(+j w t) -> eps = eps' - j eps'')
VARIABLES: dict[str, str] = {
    "lam_um": "c_const/freq/1[um]",
    "om": "2*pi*freq",
    "eps_au": "1-wp_au^2/(om^2-i*gam_scale*gam_au*om)",  # Drude cho Au, công thức (11)
    "eps_al2o3": "1+1.4313493*lam_um^2/(lam_um^2-0.0726631^2)"  # Sellmeier Al2O3, (12)
    "+0.65054713*lam_um^2/(lam_um^2-0.1193242^2)"
    "+5.3414021*lam_um^2/(lam_um^2-18.028251^2)",
    "eps_sio2": "1+0.6961663*lam_um^2/(lam_um^2-0.0684043^2)"  # Sellmeier SiO2
    "+0.4079426*lam_um^2/(lam_um^2-0.1162414^2)"
    "+0.8974794*lam_um^2/(lam_um^2-9.896161^2)",
    "eps_si": "3.42^2",  # Si không tán sắc vùng MIR
    "eps_sp": "if(mat_id==0,eps_al2o3,if(mat_id==1,eps_sio2,eps_si))",
}


def build_template(
    out: str | Path = "templates/absorber_template_geom.mph", cores: int = 1
) -> Path:
    """Tạo file ``.mph`` chứa hình học, vật liệu, biến và toán tử ``intop_metal``."""
    import jpype
    import mph

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Khởi động COMSOL server cục bộ và tạo model mới
    client = mph.start(cores=cores)
    model = client.create("absorber_template")
    j = model.java

    # --- 1. Ghi các tham số toàn cục ----------------------------------------
    for k, v in PARAMETERS.items():
        j.param().set(k, v)

    # Tạo component 1 và không gian hình học 3D đơn vị nm
    comp = j.component().create("comp1", True)
    geom = comp.geom().create("geom1", 3)
    geom.lengthUnit("nm")

    def block(tag: str, sz: str, zc: str, sel: bool = False):
        """Hàm phụ trợ dựng một khối hộp chữ nhật đặt tâm tại (0, 0, zc)."""
        b = geom.create(tag, "Block")
        b.set("base", "center")
        b.set("size", ["P", "P", sz])
        b.set("pos", ["0", "0", zc])
        if sel:
            b.set("selresult", True)  # tự tạo selection miền kết quả cho khối này
        return b

    # Dựng 5 lớp từ dưới lên: gương đáy, đệm, không khí dưới/trên cổng, PML
    block("gnd", "t_g", "-t_d-t_g/2", sel=True)
    block("spc", "t_d", "-t_d/2", sel=True)
    block("air1", "z_port", "z_port/2")
    block("air2", "H_air-z_port", "(H_air+z_port)/2")
    block("pml", "t_pml", "H_air+t_pml/2", sel=True)

    # Bộ cộng hưởng phía trên: mặt phẳng làm việc wp1 ở z=0 (GA sẽ ghi đè đa giác)
    wp = geom.create("wp1", "WorkPlane")
    wp.set("quickz", "0")
    sq = wp.geom().create("pe0", "Square")
    sq.set("base", "center")
    sq.set("size", "1000")
    # Đùn (Extrude) mặt phẳng wp1 lên độ cao t_m
    ext = geom.create("ext1", "Extrude")
    ext.selection("input").set(["wp1"])
    ext.setIndex("distance", "t_m", 0)
    ext.set("selresult", True)
    geom.run()

    # --- 2. Tạo các Selection -----------------------------------------------
    # s_metal: hợp miền gương đáy và bộ cộng hưởng phía trên
    u = comp.selection().create("s_metal", "Union")
    u.set("input", ["geom1_gnd_dom", "geom1_ext1_dom"])
    # s_port: hộp chọn mặt biên 2D tại z = z_port cho Port 1
    s = comp.selection().create("s_port", "Box")
    # jpype.JInt(2): chọn tường minh overload set(String, int) trong Java
    s.set("entitydim", jpype.JInt(2))
    for k, v in {
        "xmin": "-P",
        "xmax": "P",
        "ymin": "-P",
        "ymax": "P",
        "zmin": "z_port-1",
        "zmax": "z_port+1",
    }.items():
        s.set(k, v)
    s.set("condition", "inside")

    # --- 3. Khai báo biến vật liệu ------------------------------------------
    var = comp.variable().create("var1")
    for k, v in VARIABLES.items():
        var.set(k, v)

    # --- 4. Gán vật liệu ----------------------------------------------------
    def material(tag: str, eps: str, sel: str) -> None:
        m = comp.material().create(tag, "Common")
        m.selection().named(sel)
        g = m.propertyGroup("def")
        g.set("relpermittivity", [eps])
        g.set("relpermeability", ["1"])
        g.set("electricconductivity", ["0"])

    material("mat_air", "1", "geom1_pml_dom")
    # Gán mat_air cho toàn miền trước; vật liệu lớp đệm và Au sẽ ghi đè lên miền riêng
    comp.material("mat_air").selection().all()
    material("mat_sp", "eps_sp", "geom1_spc_dom")
    material("mat_au", "eps_au", "s_metal")

    # --- 5. Toán tử tích phân trên miền kim loại ----------------------------
    op = comp.cpl().create("intop_metal", "Integration")
    op.selection().geom("geom1", jpype.JInt(3))
    op.selection().named("s_metal")

    # Lưu file mẫu hình học/vật liệu ra đĩa
    model.save(str(out))
    log.info("Saved %s. Complete physics, mesh and study in the GUI (Table 2).", out)
    return out
