"""
wing_structural_sizing.py

Initial structural sizing tool converted from the Summer 2024 wing stress
analysis spreadsheet.

Purpose:
    - Estimate aerodynamic strip loads from spanwise CL/CD/chord data.
    - Integrate shear, bending moment, and torsion along a half wing.
    - Compare simple spar concepts: circular carbon-fiber tube and I-beam + tube.
    - Estimate safety factors for preliminary component sizing.

Important:
    This is an initial sizing / trade-study script. It is not a replacement for
    detailed FEA, physical testing, buckling checks, joint checks, or material
    allowables validation.
"""

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Unit helpers
# ---------------------------------------------------------------------------

IN2_TO_FT2 = 1.0 / 144.0
PSI_PER_LBF_IN2 = 1.0


@dataclass
class Material:
    name: str
    yield_strength_psi: float
    density_lbf_per_in3: float | None = None


@dataclass
class FlightCondition:
    rho_slug_ft3: float = 0.002373      # sea-level-ish air density used in sheet
    velocity_ft_s: float = 75.0
    load_factor: float = 1.5


@dataclass
class TubeSection:
    outer_diameter_in: float
    inner_diameter_in: float

    @property
    def area_in2(self) -> float:
        return np.pi / 4.0 * (self.outer_diameter_in**2 - self.inner_diameter_in**2)

    @property
    def i_in4(self) -> float:
        return np.pi / 64.0 * (self.outer_diameter_in**4 - self.inner_diameter_in**4)

    @property
    def j_in4(self) -> float:
        # Polar moment for a circular tube.
        return np.pi / 32.0 * (self.outer_diameter_in**4 - self.inner_diameter_in**4)

    @property
    def c_in(self) -> float:
        return self.outer_diameter_in / 2.0


@dataclass
class IBeamSection:
    """
    Simple three-rectangle I-beam model:
        top flange:    b_top x t_top
        web:           t_web x h_web
        bottom flange: b_bottom x t_bottom

    Coordinates are measured from the bottom of the section upward.
    """
    flange_width_top_in: float
    flange_width_bottom_in: float
    web_thickness_in: float
    flange_thickness_top_in: float
    flange_thickness_bottom_in: float
    web_height_in: float

    def _rectangles(self):
        # (area, centroid_y, local_Ix)
        A_bottom = self.flange_width_bottom_in * self.flange_thickness_bottom_in
        y_bottom = self.flange_thickness_bottom_in / 2.0
        I_bottom = self.flange_width_bottom_in * self.flange_thickness_bottom_in**3 / 12.0

        A_web = self.web_thickness_in * self.web_height_in
        y_web = self.flange_thickness_bottom_in + self.web_height_in / 2.0
        I_web = self.web_thickness_in * self.web_height_in**3 / 12.0

        A_top = self.flange_width_top_in * self.flange_thickness_top_in
        y_top = self.flange_thickness_bottom_in + self.web_height_in + self.flange_thickness_top_in / 2.0
        I_top = self.flange_width_top_in * self.flange_thickness_top_in**3 / 12.0

        return [(A_bottom, y_bottom, I_bottom), (A_web, y_web, I_web), (A_top, y_top, I_top)]

    @property
    def area_in2(self) -> float:
        return sum(A for A, _, _ in self._rectangles())

    @property
    def centroid_y_in(self) -> float:
        return sum(A * y for A, y, _ in self._rectangles()) / self.area_in2

    @property
    def height_in(self) -> float:
        return self.flange_thickness_bottom_in + self.web_height_in + self.flange_thickness_top_in

    @property
    def i_in4(self) -> float:
        yc = self.centroid_y_in
        return sum(I + A * (y - yc)**2 for A, y, I in self._rectangles())

    @property
    def approximate_j_in4(self) -> float:
        # Thin rectangular approximation: J ≈ sum(b*t^3/3), using smaller dimension as t.
        parts = [
            (self.flange_width_bottom_in, self.flange_thickness_bottom_in),
            (self.web_height_in, self.web_thickness_in),
            (self.flange_width_top_in, self.flange_thickness_top_in),
        ]
        return sum(b * t**3 / 3.0 for b, t in parts)

    @property
    def c_in(self) -> float:
        return max(self.centroid_y_in, self.height_in - self.centroid_y_in)


@dataclass
class StructuralResult:
    name: str
    max_lift_shear_lbf: float
    max_drag_shear_lbf: float
    max_lift_moment_lbf_in: float
    max_drag_moment_lbf_in: float
    max_torque_lbf_in: float
    bending_stress_psi: float
    direct_shear_psi: float
    torsional_shear_psi: float
    von_mises_psi: float
    safety_factor: float
    estimated_weight_lbf: float | None = None


# Spanwise aerodynamic input from the spreadsheet.
# Columns are: span [in], CD [-], CL [-], CP as chord fraction [-], chord [in].
AIRFOIL_DATA = np.array([(0.059055118, 0.140713, 0.281426, 0.1799, 9.5), (0.275590551, 0.1406935, 0.281387, 0.1799, 9.5), (0.625984252, 0.140587, 0.281174, 0.1803, 9.5), (0.972440945, 0.140385, 0.28077, 0.1811, 9.5), (1.188976378, 0.1402025, 0.280405, 0.1818, 9.5), (1.311023622, 0.140393, 0.280786, 0.1819, 9.5), (1.527559055, 0.1401735, 0.280347, 0.1828, 9.5), (1.874015748, 0.139771, 0.279542, 0.1848, 9.5), (2.224409449, 0.1393005, 0.278601, 0.1876, 9.5), (2.440944882, 0.138988, 0.277976, 0.1899, 9.5), (2.559055118, 0.139881, 0.279762, 0.1911, 9.440944882), (2.775590551, 0.1428975, 0.285795, 0.1921, 9.224409449), (3.125984252, 0.14806, 0.29612, 0.194, 8.874015748), (3.472440945, 0.1535115, 0.307023, 0.1967, 8.527559055), (3.688976378, 0.1570135, 0.314027, 0.1988, 8.311023622), (3.811023622, 0.158506, 0.317012, 0.2009, 8.188976378), (4.027559055, 0.1622385, 0.324477, 0.2032, 7.972440945), (4.374015748, 0.1686845, 0.337369, 0.2072, 7.625984252), (4.724409449, 0.1756265, 0.351253, 0.2115, 7.275590551), (4.940944882, 0.1800025, 0.360005, 0.2137, 7.059055118), (5.295275591, 0.1805215, 0.361043, 0.2126, 6.968503937), (5.88976378, 0.17994, 0.35988, 0.2069, 6.901574803), (6.484251969, 0.179554, 0.359108, 0.2026, 6.838582677), (7.078740157, 0.17929, 0.35858, 0.1994, 6.771653543), (7.673228346, 0.1790725, 0.358145, 0.197, 6.708661417), (8.263779528, 0.178843, 0.357686, 0.1952, 6.641732283), (8.858267717, 0.178557, 0.357114, 0.1936, 6.578740157), (9.452755906, 0.178178, 0.356356, 0.1922, 6.511811024), (10.04724409, 0.1776795, 0.355359, 0.1909, 6.448818898), (10.64173228, 0.1770635, 0.354127, 0.1895, 6.381889764), (11.02362205, 0.1765105, 0.353021, 0.1886, 6.342519685), (11.32283465, 0.175797, 0.351594, 0.1877, 6.307086614), (11.74015748, 0.174904, 0.349808, 0.1865, 6.263779528), (12.03937008, 0.173954, 0.347908, 0.1854, 6.228346457), (12.42125984, 0.1730315, 0.346063, 0.1843, 6.188976378), (13.01574803, 0.171283, 0.342566, 0.1823, 6.122047244), (13.61023622, 0.168996, 0.337992, 0.1798, 6.059055118), (14.20472441, 0.16613, 0.33226, 0.1768, 5.992125984), (14.70472441, 0.162795, 0.32559, 0.1738, 5.937007874), (15.11023622, 0.159278, 0.318556, 0.171, 5.893700787), (15.51574803, 0.155412, 0.310824, 0.168, 5.850393701), (15.92125984, 0.151152, 0.302304, 0.1645, 5.807086614), (16.32677165, 0.146473, 0.292946, 0.1604, 5.75984252), (16.73622047, 0.141338, 0.282676, 0.1556, 5.716535433), (17.14173228, 0.135702, 0.271404, 0.1498, 5.673228346), (17.54724409, 0.1294975, 0.258995, 0.1427, 5.625984252), (17.95275591, 0.1226415, 0.245283, 0.1342, 5.582677165), (18.35826772, 0.115019, 0.230038, 0.1235, 5.539370079), (18.76377953, 0.106482, 0.212964, 0.1102, 5.496062992), (19.17322835, 0.0968275, 0.193655, 0.0934, 5.448818898), (19.57874016, 0.085775, 0.17155, 0.0717, 5.405511811), (19.98425197, 0.072893, 0.145786, 0.0434, 5.362204724), (20.38976378, 0.0574055, 0.114811, 0.0063, 5.31496063), (20.79527559, 0.037313, 0.074626, -0.0423, 5.271653543)], dtype=float)


def compute_strip_loads(airfoil_data: np.ndarray, condition: FlightCondition):
    """
    Compute strip lift and drag from local CL/CD data.

    Uses:
        q = 0.5 rho V^2
        strip_area = local_chord * local_delta_span
        L_i = q * CL_i * A_i
        D_i = q * CD_i * A_i
    """
    y = airfoil_data[:, 0]
    cd = airfoil_data[:, 1]
    cl = airfoil_data[:, 2]
    cp = airfoil_data[:, 3]
    chord = airfoil_data[:, 4]

    # Approximate strip widths using centered differences.
    dy = np.empty_like(y)
    dy[0] = y[1] - y[0]
    dy[-1] = y[-1] - y[-2]
    dy[1:-1] = 0.5 * (y[2:] - y[:-2])

    area_ft2 = chord * dy * IN2_TO_FT2
    q = 0.5 * condition.rho_slug_ft3 * condition.velocity_ft_s**2

    lift = q * cl * area_ft2 * condition.load_factor
    drag = q * cd * area_ft2 * condition.load_factor

    # Aerodynamic center relative to leading edge.
    cp_location_from_le = cp * chord

    return {
        "y_in": y,
        "dy_in": dy,
        "chord_in": chord,
        "cp_fraction": cp,
        "cp_location_from_le_in": cp_location_from_le,
        "lift_lbf": lift,
        "drag_lbf": drag,
    }


def integrate_root_shear_and_moment(y_in: np.ndarray, loads_lbf: np.ndarray):
    """
    For a cantilever half-wing fixed at the root:
        root shear = sum(loads)
        root moment = sum(load * distance_from_root)
    Also returns internal shear/moment distributions from tip-to-root style.
    """
    root_shear = float(np.sum(loads_lbf))
    root_moment = float(np.sum(loads_lbf * y_in))

    shear = np.array([np.sum(loads_lbf[i:]) for i in range(len(loads_lbf))])
    moment = np.array([np.sum(loads_lbf[i:] * (y_in[i:] - y_in[i])) for i in range(len(loads_lbf))])

    return root_shear, root_moment, shear, moment


def estimate_torque(loads_lbf: np.ndarray, cp_from_le_in: np.ndarray, spar_x_from_le_in: float):
    """
    Torsion estimate from lift acting at CP offset from spar axis.
    """
    moment_arm = cp_from_le_in - spar_x_from_le_in
    strip_torque = loads_lbf * moment_arm
    total_torque = float(np.sum(strip_torque))
    return total_torque, strip_torque


def analyze_tube_spar(
    name: str,
    tube: TubeSection,
    material: Material,
    span_in: float,
    y_in: np.ndarray,
    lift_lbf: np.ndarray,
    drag_lbf: np.ndarray,
    torque_lbf_in: float,
):
    lift_shear, lift_moment, _, _ = integrate_root_shear_and_moment(y_in, lift_lbf)
    drag_shear, drag_moment, _, _ = integrate_root_shear_and_moment(y_in, drag_lbf)

    resultant_moment = np.hypot(lift_moment, drag_moment)
    bending_stress = resultant_moment * tube.c_in / tube.i_in4
    direct_shear = 4.0 / 3.0 * np.hypot(lift_shear, drag_shear) / tube.area_in2
    torsional_shear = abs(torque_lbf_in) * tube.c_in / tube.j_in4
    von_mises = np.sqrt(bending_stress**2 + 3.0 * (direct_shear + torsional_shear)**2)

    weight = None
    if material.density_lbf_per_in3 is not None:
        weight = tube.area_in2 * span_in * material.density_lbf_per_in3

    return StructuralResult(
        name=name,
        max_lift_shear_lbf=abs(lift_shear),
        max_drag_shear_lbf=abs(drag_shear),
        max_lift_moment_lbf_in=abs(lift_moment),
        max_drag_moment_lbf_in=abs(drag_moment),
        max_torque_lbf_in=abs(torque_lbf_in),
        bending_stress_psi=float(abs(bending_stress)),
        direct_shear_psi=float(abs(direct_shear)),
        torsional_shear_psi=float(abs(torsional_shear)),
        von_mises_psi=float(abs(von_mises)),
        safety_factor=float(material.yield_strength_psi / von_mises),
        estimated_weight_lbf=weight,
    )


def analyze_ibeam_spar(
    name: str,
    ibeam: IBeamSection,
    material: Material,
    span_in: float,
    y_in: np.ndarray,
    lift_lbf: np.ndarray,
    drag_lbf: np.ndarray,
    torque_lbf_in: float,
):
    lift_shear, lift_moment, _, _ = integrate_root_shear_and_moment(y_in, lift_lbf)
    drag_shear, drag_moment, _, _ = integrate_root_shear_and_moment(y_in, drag_lbf)

    resultant_moment = np.hypot(lift_moment, drag_moment)
    bending_stress = resultant_moment * ibeam.c_in / ibeam.i_in4
    direct_shear = np.hypot(lift_shear, drag_shear) / ibeam.area_in2
    torsional_shear = abs(torque_lbf_in) * ibeam.c_in / max(ibeam.approximate_j_in4, 1e-12)
    von_mises = np.sqrt(bending_stress**2 + 3.0 * (direct_shear + torsional_shear)**2)

    weight = None
    if material.density_lbf_per_in3 is not None:
        weight = ibeam.area_in2 * span_in * material.density_lbf_per_in3

    return StructuralResult(
        name=name,
        max_lift_shear_lbf=abs(lift_shear),
        max_drag_shear_lbf=abs(drag_shear),
        max_lift_moment_lbf_in=abs(lift_moment),
        max_drag_moment_lbf_in=abs(drag_moment),
        max_torque_lbf_in=abs(torque_lbf_in),
        bending_stress_psi=float(abs(bending_stress)),
        direct_shear_psi=float(abs(direct_shear)),
        torsional_shear_psi=float(abs(torsional_shear)),
        von_mises_psi=float(abs(von_mises)),
        safety_factor=float(material.yield_strength_psi / von_mises),
        estimated_weight_lbf=weight,
    )


def gust_load_factor(
    weight_lbf: float = 3.5,
    wing_area_in2: float = 284.75,
    mean_aero_chord_in: float = 7.03,
    rho_slug_ft3: float = 0.002373,
    lift_curve_slope_per_deg: float = 0.095,
    velocity_ft_s: float = 75.0,
    gust_velocity_ft_s: float = 30.0,
    g_ft_s2: float = 32.2,
):
    """
    Spreadsheet-style gust load factor estimate.
    This keeps the same essence as the workbook's load-factor tab.
    """
    wing_loading_lbf_ft2 = weight_lbf * 144.0 / wing_area_in2
    mu = 2.0 * wing_loading_lbf_ft2 / (
        rho_slug_ft3 * (mean_aero_chord_in / 12.0) * lift_curve_slope_per_deg * g_ft_s2
    )
    kg = 0.88 * mu / (5.3 + mu)
    n_gust = 1.0 + (kg * gust_velocity_ft_s * velocity_ft_s * lift_curve_slope_per_deg) / (
        2.0 * wing_loading_lbf_ft2
    )
    return {
        "wing_loading_lbf_ft2": wing_loading_lbf_ft2,
        "mass_ratio_mu": mu,
        "gust_alleviation_factor_kg": kg,
        "gust_load_factor": n_gust,
    }


def point_load_beam_sizing(
    name: str,
    force_lbf: float = 2.5,
    length_in: float = 15.0,
    material_yield_psi: float = 700_000.0,
    tube_outer_diameter_in: float = 0.039,
    wall_thickness_in: float = 0.010,
    spar_spacing_in: float = 0.17,
):
    """
    Simple two-spar holder/tail-boom sizing model from a central point load.
    The spreadsheet model approximated two small CF tubes separated from the centroid.
    """
    reaction = -force_lbf / 2.0
    x = np.linspace(0.0, length_in, 101)
    loads = np.zeros_like(x)
    loads[0] += reaction
    loads[-1] += reaction
    loads[np.argmin(abs(x - length_in / 2.0))] += force_lbf

    shear = np.cumsum(loads)
    dx = x[1] - x[0]
    moment = np.cumsum(shear) * dx
    max_moment = np.max(np.abs(moment))

    tube = TubeSection(tube_outer_diameter_in, tube_outer_diameter_in - wall_thickness_in)
    # parallel-axis theorem for two separated tubes
    total_i = 2.0 * (tube.i_in4 + tube.area_in2 * (spar_spacing_in / 2.0) ** 2)
    c = spar_spacing_in / 2.0
    stress = max_moment * c / total_i
    sf = material_yield_psi / stress

    return {
        "name": name,
        "x_in": x,
        "shear_lbf": shear,
        "moment_lbf_in": moment,
        "max_moment_lbf_in": max_moment,
        "bending_stress_psi": stress,
        "safety_factor": sf,
    }


def make_plots(loads, results, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    y = loads["y_in"]

    plt.figure()
    plt.plot(y, loads["lift_lbf"], marker="o", label="Lift strip load")
    plt.plot(y, loads["drag_lbf"], marker="s", label="Drag strip load")
    plt.xlabel("Spanwise position from root [in]")
    plt.ylabel("Strip load [lbf]")
    plt.title("Spanwise Aerodynamic Strip Loads")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "spanwise_loads.png", dpi=200)

    lift_shear, lift_moment, shear_dist, moment_dist = integrate_root_shear_and_moment(y, loads["lift_lbf"])
    plt.figure()
    plt.plot(y, shear_dist)
    plt.xlabel("Spanwise position from root [in]")
    plt.ylabel("Internal shear from lift [lbf]")
    plt.title("Lift Shear Distribution")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / "lift_shear_distribution.png", dpi=200)

    plt.figure()
    plt.plot(y, moment_dist)
    plt.xlabel("Spanwise position from root [in]")
    plt.ylabel("Internal bending moment from lift [lbf-in]")
    plt.title("Lift Bending Moment Distribution")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / "lift_bending_moment_distribution.png", dpi=200)

    names = [r.name for r in results]
    safety = [r.safety_factor for r in results]
    plt.figure()
    plt.bar(names, safety)
    plt.ylabel("Safety factor [-]")
    plt.title("Preliminary Spar Safety Factor Comparison")
    plt.xticks(rotation=20, ha="right")
    plt.grid(True, axis="y")
    plt.tight_layout()
    plt.savefig(output_dir / "safety_factor_comparison.png", dpi=200)


def print_summary(results, gust):
    print("\nGUST / LOAD FACTOR ESTIMATE")
    for k, v in gust.items():
        print(f"  {k:30s} = {v:.4g}")

    print("\nPRELIMINARY STRUCTURAL SIZING SUMMARY")
    headers = [
        "Concept", "M_lift [lbf-in]", "M_drag [lbf-in]", "T [lbf-in]",
        "sigma_b [psi]", "tau_dir [psi]", "tau_tor [psi]",
        "VM [psi]", "SF"
    ]
    print(" | ".join(f"{h:>16s}" for h in headers))
    print("-" * 160)
    for r in results:
        print(
            f"{r.name:>16s} | "
            f"{r.max_lift_moment_lbf_in:16.3f} | "
            f"{r.max_drag_moment_lbf_in:16.3f} | "
            f"{r.max_torque_lbf_in:16.3f} | "
            f"{r.bending_stress_psi:16.1f} | "
            f"{r.direct_shear_psi:16.1f} | "
            f"{r.torsional_shear_psi:16.1f} | "
            f"{r.von_mises_psi:16.1f} | "
            f"{r.safety_factor:16.2f}"
        )


def main():
    output_dir = Path("wing_sizing_outputs")

    material_cf = Material(
        name="Carbon fiber preliminary allowable",
        yield_strength_psi=700_000.0,
        density_lbf_per_in3=0.059 / 12.0**3,  # rough placeholder converted from lbf/ft^3 if used
    )

    condition = FlightCondition(
        rho_slug_ft3=0.002373,
        velocity_ft_s=75.0,
        load_factor=1.5,
    )

    loads = compute_strip_loads(AIRFOIL_DATA, condition)

    # Initial geometry assumptions based on the spreadsheet.
    span_in = float(loads["y_in"][-1])
    spar_x_from_le_in = 3.75

    total_torque, _ = estimate_torque(
        loads_lbf=loads["lift_lbf"],
        cp_from_le_in=loads["cp_location_from_le_in"],
        spar_x_from_le_in=spar_x_from_le_in,
    )

    tube_spar = TubeSection(outer_diameter_in=0.039, inner_diameter_in=0.029)

    ibeam_spar = IBeamSection(
        flange_width_top_in=5.0 / 8.0,
        flange_width_bottom_in=5.0 / 8.0,
        web_thickness_in=0.15625,
        flange_thickness_top_in=3.0 * 0.03937008,
        flange_thickness_bottom_in=3.0 * 0.03937008,
        web_height_in=0.625,
    )

    results = [
        analyze_tube_spar(
            "CF tube",
            tube_spar,
            material_cf,
            span_in,
            loads["y_in"],
            loads["lift_lbf"],
            loads["drag_lbf"],
            total_torque,
        ),
        analyze_ibeam_spar(
            "PA-CF I-beam",
            ibeam_spar,
            material_cf,
            span_in,
            loads["y_in"],
            loads["lift_lbf"],
            loads["drag_lbf"],
            total_torque,
        ),
    ]

    gust = gust_load_factor(
        velocity_ft_s=condition.velocity_ft_s,
        rho_slug_ft3=condition.rho_slug_ft3,
    )

    print_summary(results, gust)
    make_plots(loads, results, output_dir)

    tail_boom = point_load_beam_sizing("Tail boom / payload holder")
    print("\nPOINT-LOAD BEAM CHECK")
    print(f"  Max moment           = {tail_boom['max_moment_lbf_in']:.3f} lbf-in")
    print(f"  Bending stress       = {tail_boom['bending_stress_psi']:.1f} psi")
    print(f"  Safety factor        = {tail_boom['safety_factor']:.2f}")

    # Save summary CSV.
    csv_path = output_dir / "structural_sizing_summary.csv"
    with csv_path.open("w", encoding="utf-8") as f:
        f.write("concept,max_lift_shear_lbf,max_drag_shear_lbf,max_lift_moment_lbf_in,max_drag_moment_lbf_in,max_torque_lbf_in,bending_stress_psi,direct_shear_psi,torsional_shear_psi,von_mises_psi,safety_factor\n")
        for r in results:
            f.write(
                f"{r.name},{r.max_lift_shear_lbf},{r.max_drag_shear_lbf},"
                f"{r.max_lift_moment_lbf_in},{r.max_drag_moment_lbf_in},"
                f"{r.max_torque_lbf_in},{r.bending_stress_psi},"
                f"{r.direct_shear_psi},{r.torsional_shear_psi},"
                f"{r.von_mises_psi},{r.safety_factor}\n"
            )

    print(f"\nSaved plots and CSV to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
