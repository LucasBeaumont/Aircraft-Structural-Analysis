"""
Keel Beam Initial Structural Sizing
-----------------------------------

This script is meant for early RC-aircraft keel-beam component sizing.
It replaces the spreadsheet workflow with a clearer, editable Python model.

What it does:
    - Defines a keel beam as a rectangular hollow tube.
    - Places aircraft components along the beam.
    - Builds load cases: flight, pitch-up, landing, banking, yaw.
    - Calculates reactions, shear, bending moment, torque, stresses, and safety factors.
    - Sweeps candidate tube sizes/thicknesses to find light options that meet safety-factor targets.
    - Saves CSV files and plots to ./outputs.

Units:
    - inches, pounds-force, psi.
    - weight density in lb/in^3.

Assumptions:
    - Initial sizing model, not a replacement for final FEA/testing.
    - Beam is treated as simply supported between two support/attachment stations.
    - Point loads represent component/inertial loads.
    - Optional distributed self-weight is included.
    - Torsion is estimated from point torques and side/eccentric loads.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# -----------------------------------------------------------------------------
# Data classes
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class Material:
    name: str
    yield_strength_psi: float
    shear_strength_psi: float
    density_lb_in3: float
    elastic_modulus_psi: float = 10_000_000.0


@dataclass(frozen=True)
class RectTube:
    width_in: float
    height_in: float
    thickness_in: float

    @property
    def inner_width_in(self) -> float:
        return self.width_in - 2.0 * self.thickness_in

    @property
    def inner_height_in(self) -> float:
        return self.height_in - 2.0 * self.thickness_in

    @property
    def is_valid(self) -> bool:
        return self.inner_width_in > 0.0 and self.inner_height_in > 0.0

    @property
    def area_in2(self) -> float:
        if not self.is_valid:
            return np.nan
        return self.width_in * self.height_in - self.inner_width_in * self.inner_height_in

    @property
    def ixx_in4(self) -> float:
        """Second moment of area for vertical bending about the x-axis."""
        if not self.is_valid:
            return np.nan
        outer = self.width_in * self.height_in**3 / 12.0
        inner = self.inner_width_in * self.inner_height_in**3 / 12.0
        return outer - inner

    @property
    def iyy_in4(self) -> float:
        """Second moment of area for horizontal bending about the y-axis."""
        if not self.is_valid:
            return np.nan
        outer = self.height_in * self.width_in**3 / 12.0
        inner = self.inner_height_in * self.inner_width_in**3 / 12.0
        return outer - inner

    @property
    def c_vertical_in(self) -> float:
        return self.height_in / 2.0

    @property
    def c_horizontal_in(self) -> float:
        return self.width_in / 2.0

    @property
    def polar_j_approx_in4(self) -> float:
        """
        Thin-wall closed rectangular tube torsion constant approximation.
        J = 4 A_m^2 / sum(s/t), where A_m is median-line enclosed area.
        """
        if not self.is_valid:
            return np.nan
        wm = self.width_in - self.thickness_in
        hm = self.height_in - self.thickness_in
        enclosed = wm * hm
        perimeter_over_t = 2.0 * (wm + hm) / self.thickness_in
        return 4.0 * enclosed**2 / perimeter_over_t

    def weight_lb(self, length_in: float, material: Material) -> float:
        return self.area_in2 * length_in * material.density_lb_in3


@dataclass(frozen=True)
class Component:
    name: str
    x_in: float
    weight_lb: float
    vertical_offset_in: float = 0.0    # for torque from vertical loads, if eccentric
    lateral_offset_in: float = 0.0     # for torque from side loads, if eccentric


@dataclass(frozen=True)
class LoadCase:
    name: str
    vertical_g: float = 1.0
    landing_g: float = 0.0
    bank_angle_deg: float = 0.0
    yaw_side_load_lb: float = 0.0
    payload_factor: float = 1.0
    applied_torque_lb_in: float = 0.0


# -----------------------------------------------------------------------------
# Default project inputs
# -----------------------------------------------------------------------------

ALUMINUM_6061_T6 = Material(
    name="Aluminum 6061-T6",
    yield_strength_psi=35_000.0,
    shear_strength_psi=30_000.0,
    density_lb_in3=0.0975,
)

# Approximate component list based on the original keel-beam sizing spreadsheet.
# Update this list as the aircraft layout changes.
DEFAULT_COMPONENTS = [
    Component("Motor assembly", 1.0, 2.16),
    Component("Nose landing gear", 2.0, 0.395),
    Component("Systems bay distributed node", 3.0, 0.128),
    Component("Systems bay distributed node", 6.0, 0.128),
    Component("Systems bay distributed node", 9.0, 0.128),
    Component("Systems bay distributed node", 12.0, 0.128),
    Component("Systems bay distributed node", 15.0, 0.128),
    Component("Front payload", 16.0, 14.3),
    Component("Wing attachment / lift input", 22.0, 3.68),
    Component("Rear payload", 26.0, 14.3),
    Component("Systems bay distributed node", 30.0, 0.128),
    Component("Main landing gear", 34.0, 0.80),
    Component("Tail boom attachment", 43.0, 2.30),
]

DEFAULT_CASES = [
    LoadCase("flight_1g", vertical_g=1.0),
    LoadCase("pitch_up_1p3g", vertical_g=1.3),
    LoadCase("landing_3g", vertical_g=1.0, landing_g=3.0),
    LoadCase("banking_60deg", vertical_g=1.0, bank_angle_deg=60.0),
    LoadCase("yaw_side_load", vertical_g=1.0, yaw_side_load_lb=7.0),
]


# -----------------------------------------------------------------------------
# Beam loading and stress functions
# -----------------------------------------------------------------------------

def build_grid(length_in: float, dx_in: float = 0.25) -> np.ndarray:
    n = int(round(length_in / dx_in)) + 1
    return np.linspace(0.0, length_in, n)


def point_load_to_grid(x: np.ndarray, x_load: float, magnitude_lb: float) -> np.ndarray:
    loads = np.zeros_like(x)
    idx = int(np.argmin(np.abs(x - x_load)))
    loads[idx] += magnitude_lb
    return loads


def simply_supported_reactions(x: np.ndarray, loads_lb: np.ndarray, left_support_in: float, right_support_in: float) -> tuple[float, float]:
    """Positive loads are downward. Positive reactions are upward."""
    total_load = float(np.sum(loads_lb))
    total_moment_about_left = float(np.sum(loads_lb * (x - left_support_in)))
    span = right_support_in - left_support_in
    if span <= 0:
        raise ValueError("right_support_in must be greater than left_support_in")
    r_right = total_moment_about_left / span
    r_left = total_load - r_right
    return r_left, r_right


def shear_and_moment(x: np.ndarray, loads_down_lb: np.ndarray, left_support_in: float, right_support_in: float) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    r_left, r_right = simply_supported_reactions(x, loads_down_lb, left_support_in, right_support_in)
    net_down = loads_down_lb.copy()
    net_down += point_load_to_grid(x, left_support_in, -r_left)
    net_down += point_load_to_grid(x, right_support_in, -r_right)

    dx = x[1] - x[0]
    shear = -np.cumsum(net_down)
    moment = np.cumsum(shear) * dx
    return shear, moment, (r_left, r_right)


def case_loads(
    x: np.ndarray,
    components: Iterable[Component],
    case: LoadCase,
    beam: RectTube,
    material: Material,
    length_in: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns vertical loads, side loads, and torque distribution.
    Vertical/side loads are positive downward/sideward for internal-force bookkeeping.
    """
    vertical = np.zeros_like(x)
    side = np.zeros_like(x)
    torque = np.zeros_like(x)

    beam_self_weight = beam.weight_lb(length_in, material)
    vertical += beam_self_weight / len(x)

    bank_multiplier = 1.0 / max(np.cos(np.deg2rad(case.bank_angle_deg)), 1e-6) if case.bank_angle_deg else 1.0
    normal_factor = max(case.vertical_g, case.landing_g, 1.0) * bank_multiplier

    for comp in components:
        load = comp.weight_lb * normal_factor
        if "payload" in comp.name.lower():
            load *= case.payload_factor
        vertical += point_load_to_grid(x, comp.x_in, load)
        torque += point_load_to_grid(x, comp.x_in, load * comp.vertical_offset_in)

    if case.yaw_side_load_lb:
        # Apply yaw side load near the wing/fuselage station by default.
        yaw_x = 22.0
        side += point_load_to_grid(x, yaw_x, case.yaw_side_load_lb)
        torque += point_load_to_grid(x, yaw_x, case.yaw_side_load_lb * 0.75)

    if case.applied_torque_lb_in:
        torque += point_load_to_grid(x, length_in / 2.0, case.applied_torque_lb_in)

    return vertical, side, torque


def analyze_case(
    beam: RectTube,
    material: Material,
    case: LoadCase,
    components: Iterable[Component] = DEFAULT_COMPONENTS,
    length_in: float = 48.0,
    left_support_in: float = 0.0,
    right_support_in: float = 48.0,
    dx_in: float = 0.25,
) -> pd.DataFrame:
    if not beam.is_valid:
        raise ValueError("Invalid tube dimensions. Thickness is too large for the selected size.")

    x = build_grid(length_in, dx_in)
    vertical_loads, side_loads, torque_loads = case_loads(x, components, case, beam, material, length_in)

    shear_y, moment_z, reactions_y = shear_and_moment(x, vertical_loads, left_support_in, right_support_in)
    shear_z, moment_y, reactions_z = shear_and_moment(x, side_loads, left_support_in, right_support_in)

    torque_internal = np.cumsum(torque_loads)

    sigma_bending_y = moment_z * beam.c_vertical_in / beam.ixx_in4
    sigma_bending_z = moment_y * beam.c_horizontal_in / beam.iyy_in4
    sigma_total = sigma_bending_y + sigma_bending_z

    # Average transverse shear estimate for initial sizing.
    tau_shear_y = np.abs(shear_y) / beam.area_in2
    tau_shear_z = np.abs(shear_z) / beam.area_in2
    tau_torsion = np.abs(torque_internal) * max(beam.c_vertical_in, beam.c_horizontal_in) / beam.polar_j_approx_in4
    tau_total = np.sqrt(tau_shear_y**2 + tau_shear_z**2) + tau_torsion

    von_mises = np.sqrt(sigma_total**2 + 3.0 * tau_total**2)
    fs_yield = material.yield_strength_psi / np.maximum(np.abs(von_mises), 1e-9)
    fs_shear = material.shear_strength_psi / np.maximum(np.abs(tau_total), 1e-9)

    df = pd.DataFrame(
        {
            "x_in": x,
            "vertical_load_down_lb": vertical_loads,
            "side_load_lb": side_loads,
            "shear_vertical_lb": shear_y,
            "bending_moment_vertical_lb_in": moment_z,
            "shear_side_lb": shear_z,
            "bending_moment_side_lb_in": moment_y,
            "torque_lb_in": torque_internal,
            "sigma_bending_psi": sigma_total,
            "tau_total_psi": tau_total,
            "von_mises_psi": von_mises,
            "fs_yield": fs_yield,
            "fs_shear": fs_shear,
        }
    )
    df.attrs["case"] = case.name
    df.attrs["reactions_vertical_lb"] = reactions_y
    df.attrs["reactions_side_lb"] = reactions_z
    return df


def summarize_case(df: pd.DataFrame, beam: RectTube, material: Material, length_in: float) -> dict[str, float | str]:
    idx_vm = int(df["von_mises_psi"].idxmax())
    idx_m = int(df["bending_moment_vertical_lb_in"].abs().idxmax())
    return {
        "case": df.attrs.get("case", "unknown"),
        "tube_width_in": beam.width_in,
        "tube_height_in": beam.height_in,
        "tube_thickness_in": beam.thickness_in,
        "area_in2": beam.area_in2,
        "beam_weight_lb": beam.weight_lb(length_in, material),
        "max_abs_moment_lb_in": float(df.loc[idx_m, "bending_moment_vertical_lb_in"]),
        "max_von_mises_psi": float(df.loc[idx_vm, "von_mises_psi"]),
        "critical_x_in": float(df.loc[idx_vm, "x_in"]),
        "min_fs_yield": float(df["fs_yield"].min()),
        "min_fs_shear": float(df["fs_shear"].min()),
    }


def sweep_tube_sizes(
    width_options: Iterable[float],
    height_options: Iterable[float],
    thickness_options: Iterable[float],
    cases: Iterable[LoadCase] = DEFAULT_CASES,
    material: Material = ALUMINUM_6061_T6,
    length_in: float = 48.0,
    target_fs: float = 2.0,
) -> pd.DataFrame:
    rows = []
    for w in width_options:
        for h in height_options:
            for t in thickness_options:
                beam = RectTube(w, h, t)
                if not beam.is_valid:
                    continue
                summaries = []
                for case in cases:
                    df = analyze_case(beam, material, case, length_in=length_in)
                    summaries.append(summarize_case(df, beam, material, length_in))
                worst_yield = min(s["min_fs_yield"] for s in summaries)
                worst_shear = min(s["min_fs_shear"] for s in summaries)
                controlling = min(summaries, key=lambda s: s["min_fs_yield"])
                rows.append(
                    {
                        "width_in": w,
                        "height_in": h,
                        "thickness_in": t,
                        "area_in2": beam.area_in2,
                        "weight_lb": beam.weight_lb(length_in, material),
                        "worst_fs_yield": worst_yield,
                        "worst_fs_shear": worst_shear,
                        "controlling_case": controlling["case"],
                        "critical_x_in": controlling["critical_x_in"],
                        "passes_target_fs": worst_yield >= target_fs and worst_shear >= target_fs,
                    }
                )
    return pd.DataFrame(rows).sort_values(["passes_target_fs", "weight_lb"], ascending=[False, True])


# -----------------------------------------------------------------------------
# Plotting and command-line run
# -----------------------------------------------------------------------------

def plot_case(df: pd.DataFrame, output_dir: Path) -> None:
    case_name = df.attrs.get("case", "case")
    output_dir.mkdir(parents=True, exist_ok=True)

    plots = [
        ("shear_vertical_lb", "Vertical shear [lb]"),
        ("bending_moment_vertical_lb_in", "Vertical bending moment [lb-in]"),
        ("torque_lb_in", "Torque [lb-in]"),
        ("von_mises_psi", "Von Mises stress [psi]"),
        ("fs_yield", "Yield safety factor [-]"),
    ]

    for column, ylabel in plots:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(df["x_in"], df[column], linewidth=2)
        ax.set_xlabel("Keel beam station, x [in]")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{case_name}: {ylabel}")
        ax.grid(True)
        fig.tight_layout()
        fig.savefig(output_dir / f"{case_name}_{column}.png", dpi=200)
        plt.close(fig)


def main() -> None:
    output_dir = Path(__file__).resolve().parent / "outputs"
    output_dir.mkdir(exist_ok=True)

    material = ALUMINUM_6061_T6
    baseline_beam = RectTube(width_in=0.75, height_in=0.75, thickness_in=0.125)
    length_in = 48.0

    all_summaries = []
    for case in DEFAULT_CASES:
        df = analyze_case(baseline_beam, material, case, length_in=length_in)
        df.to_csv(output_dir / f"{case.name}_spanwise_results.csv", index=False)
        plot_case(df, output_dir)
        all_summaries.append(summarize_case(df, baseline_beam, material, length_in))

    summary_df = pd.DataFrame(all_summaries)
    summary_df.to_csv(output_dir / "baseline_case_summary.csv", index=False)

    sweep_df = sweep_tube_sizes(
        width_options=np.arange(0.50, 1.51, 0.125),
        height_options=np.arange(0.50, 1.51, 0.125),
        thickness_options=[0.035, 0.049, 0.065, 0.083, 0.095, 0.125],
        material=material,
        length_in=length_in,
        target_fs=2.0,
    )
    sweep_df.to_csv(output_dir / "tube_size_sweep.csv", index=False)

    passing = sweep_df[sweep_df["passes_target_fs"]]
    if not passing.empty:
        print("Lightest passing tube option:")
        print(passing.head(1).to_string(index=False))
    else:
        print("No passing tube found in the current sweep range. Increase tube size/thickness or reduce loads.")

    print("\nBaseline summary:")
    print(summary_df.to_string(index=False))
    print(f"\nOutputs saved in: {output_dir}")


if __name__ == "__main__":
    main()
