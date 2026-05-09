# Keel Beam Initial Structural Sizing

Python-based initial structural sizing tool for an RC aircraft keel beam.  
This project converts a spreadsheet-based sizing workflow into a reusable engineering analysis script.

## Project Overview

The script evaluates a hollow rectangular keel beam subjected to multiple aircraft loading conditions such as:

- Flight loading
- Pitch-up maneuvers
- Landing loads
- Banking loads
- Yaw side loads

The goal is to rapidly estimate:

- Reaction forces
- Shear force diagrams
- Bending moment diagrams
- Torsional loading
- Bending stress
- Shear stress
- Von Mises stress
- Safety factors
- Candidate beam sizing options

This tool is intended for early-stage aircraft structural design and trade studies, not certification-level structural analysis.

---

## Features

### Structural Analysis
- Simply supported beam analysis
- Point-load based aircraft mass distribution
- Vertical and side loading cases
- Torque estimation from eccentric loads
- Self-weight estimation

### Stress Calculations
- Bending stress
- Direct shear stress
- Torsional shear stress
- Von Mises stress
- Yield and shear safety factors

### Beam Optimization
- Sweeps multiple rectangular tube geometries
- Compares weight vs structural performance
- Automatically identifies passing designs

### Outputs
- CSV spanwise results
- Tube sizing summary tables
- Shear force plots
- Bending moment plots
- Stress distribution plots
- Safety factor plots

---

## Engineering Assumptions

This model uses several simplifying assumptions:

- Beam treated as simply supported
- Loads modeled as discrete point masses
- Thin-wall torsion approximation
- Initial sizing only
- No buckling analysis
- No fatigue analysis
- No joint or fastener modeling
- No detailed composite layup modeling
- No dynamic aeroelastic effects

Final designs should always be validated using:
- Detailed FEA
- Experimental testing
- Flight testing

---

## Load Cases Included

| Load Case | Description |
|---|---|
| flight_1g | Straight-and-level flight |
| pitch_up_1p3g | Moderate pull-up maneuver |
| landing_3g | Landing impact loading |
| banking_60deg | High-bank turning condition |
| yaw_side_load | Lateral/yaw loading |

---

## Beam Model

The keel beam is modeled as a hollow rectangular tube with:

- Width
- Height
- Wall thickness

The script computes:
- Cross-sectional area
- Second moments of area
- Polar torsion constant
- Beam weight

---

## Material Model

Current default material:

- Aluminum 6061-T6

Properties included:
- Yield strength
- Shear strength
- Density
- Elastic modulus

Additional materials can easily be added using the `Material` dataclass.

---

## Example Applications

This type of analysis is useful for:

- RC aircraft fuselage sizing
- Payload bay structural design
- Conceptual aerospace structures
- Preliminary airframe optimization
- Educational beam analysis projects
- Rapid structural trade studies

---

## Running the Script

Install required packages:

```bash
pip install numpy pandas matplotlib
```

Run:

```bash
python keel_beam_sizing.py
```

---

## Output Files

Generated files are saved in:

```text
outputs/
```

Typical outputs include:

```text
baseline_case_summary.csv
tube_size_sweep.csv
flight_1g_von_mises_psi.png
landing_3g_bending_moment_vertical_lb_in.png
```

---

## Future Improvements

Potential future additions:

- Beam deflection calculations
- Curve fitting and numerical integration
- Fatigue estimation
- Composite laminate support
- Buckling analysis
- Aerodynamic load importing
- Automatic optimization routines
- ANSYS/FEA validation comparison
- GUI interface

---

## Portfolio Context

This project was developed as part of an RC aircraft structural sizing workflow for rapid conceptual design iterations. The original spreadsheet methodology was reorganized into a more scalable Python engineering tool with reusable functions and automated plotting capabilities.

---

## License

This project is intended for educational and portfolio purposes.
