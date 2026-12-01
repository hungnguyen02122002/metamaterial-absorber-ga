"""Create the parametric COMSOL template (Appendix B of the paper).

Builds geometry, selections, materials, variables and the integration operator through
MPh + the COMSOL Java API. Physics, mesh and study must then be completed in the GUI
following Table 2 of the paper, and the file saved as ``absorber_template.mph``.
"""

from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger(__name__)

PARAMETERS: dict[str, str] = {
    "P": "2000[nm]",
    "t_d": "60[nm]",
    "t_m": "80[nm]",
    "t_g": "200[nm]",
    "H_air": "3000[nm]",
    "z_port": "2500[nm]",
    "t_pml": "1500[nm]",
    "mat_id": "0",
    "P_in": "1[W]",
    "wp_au": "1.37e16[1/s]",
    "gam_au": "4.05e13[1/s]",
    "gam_scale": "1",
}

# dispersive permittivities, COMSOL time convention exp(+j w t) -> eps = eps' - j eps''
VARIABLES: dict[str, str] = {
    "lam_um": "c_const/freq/1[um]",
    "om": "2*pi*freq",
    "eps_au": "1-wp_au^2/(om^2-i*gam_scale*gam_au*om)",  # Drude, Eq. (11)
    "eps_al2o3": "1+1.4313493*lam_um^2/(lam_um^2-0.0726631^2)"  # Sellmeier, Eq. (12)
    "+0.65054713*lam_um^2/(lam_um^2-0.1193242^2)"
    "+5.3414021*lam_um^2/(lam_um^2-18.028251^2)",
    "eps_sio2": "1+0.6961663*lam_um^2/(lam_um^2-0.0684043^2)"
    "+0.4079426*lam_um^2/(lam_um^2-0.1162414^2)"
    "+0.8974794*lam_um^2/(lam_um^2-9.896161^2)",
    "eps_si": "3.42^2",
    "eps_sp": "if(mat_id==0,eps_al2o3,if(mat_id==1,eps_sio2,eps_si))",
}


def build_template(
    out: str | Path = "templates/absorber_template_geom.mph", cores: int = 1
) -> Path:
    import jpype
    import mph

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    client = mph.start(cores=cores)
    model = client.create("absorber_template")
    j = model.java

    # --- global parameters -----------------------------------------------------
    for k, v in PARAMETERS.items():
        j.param().set(k, v)

    comp = j.component().create("comp1", True)
    geom = comp.geom().create("geom1", 3)
    geom.lengthUnit("nm")

    def block(tag: str, sz: str, zc: str, sel: bool = False):
        b = geom.create(tag, "Block")
        b.set("base", "center")
        b.set("size", ["P", "P", sz])
        b.set("pos", ["0", "0", zc])
        if sel:
            b.set("selresult", True)
        return b

    block("gnd", "t_g", "-t_d-t_g/2", sel=True)
    block("spc", "t_d", "-t_d/2", sel=True)
    block("air1", "z_port", "z_port/2")
    block("air2", "H_air-z_port", "(H_air+z_port)/2")
    block("pml", "t_pml", "H_air+t_pml/2", sel=True)

    # top resonator: work plane at z = 0 (polygons are rewritten by the GA)
    wp = geom.create("wp1", "WorkPlane")
    wp.set("quickz", "0")
    sq = wp.geom().create("pe0", "Square")
    sq.set("base", "center")
    sq.set("size", "1000")
    ext = geom.create("ext1", "Extrude")
    ext.selection("input").set(["wp1"])
    ext.setIndex("distance", "t_m", 0)
    ext.set("selresult", True)
    geom.run()

    # --- selections --------------------------------------------------------------
    u = comp.selection().create("s_metal", "Union")
    u.set("input", ["geom1_gnd_dom", "geom1_ext1_dom"])
    s = comp.selection().create("s_port", "Box")
    s.set("entitydim", jpype.JInt(2))  # disambiguate set(String, int) vs set(String, boolean)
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

    # --- variables -----------------------------------------------------------------
    var = comp.variable().create("var1")
    for k, v in VARIABLES.items():
        var.set(k, v)

    # --- materials -----------------------------------------------------------------
    def material(tag: str, eps: str, sel: str) -> None:
        m = comp.material().create(tag, "Common")
        m.selection().named(sel)
        g = m.propertyGroup("def")
        g.set("relpermittivity", [eps])
        g.set("relpermeability", ["1"])
        g.set("electricconductivity", ["0"])

    material("mat_air", "1", "geom1_pml_dom")
    comp.material("mat_air").selection().all()  # re-assigned to all air (lower priority)
    material("mat_sp", "eps_sp", "geom1_spc_dom")
    material("mat_au", "eps_au", "s_metal")

    # --- integration operator over metal domains ----------------------------------
    op = comp.cpl().create("intop_metal", "Integration")
    op.selection().geom("geom1", jpype.JInt(3))
    op.selection().named("s_metal")

    model.save(str(out))
    log.info("Saved %s. Complete physics, mesh and study in the GUI (Table 2).", out)
    return out
