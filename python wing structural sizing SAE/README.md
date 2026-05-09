# Wing Structural Sizing Python Conversion

This folder contains a cleaned-up Python version of the Summer 2024 wing stress analysis spreadsheet.

The script is meant for **initial structural component sizing**, not final certification-quality design.

## What it does

- Uses spanwise airfoil/aerodynamic data from the spreadsheet.
- Calculates strip lift and drag loads.
- Integrates root shear force and bending moment.
- Estimates torsion from center-of-pressure offset relative to spar position.
- Compares a carbon-fiber tube spar and a simplified PA-CF I-beam spar.
- Estimates bending stress, direct shear stress, torsional shear stress, Von Mises stress, and safety factor.
- Includes a simple tail-boom / payload-holder point-load check.
- Saves plots and a CSV summary.

## Run

```bash
pip install -r requirements.txt
python wing_structural_sizing.py
```

Outputs are saved in:

```text
wing_sizing_outputs/
```

## Notes

This is a portfolio-style engineering script. The spreadsheet-style formulas were reorganized into reusable Python functions and dataclasses. Major assumptions should be checked before using it for design decisions:

- material allowables
- load factor
- airspeed
- spar location
- buckling
- joints and mounts
- actual laminate/print direction properties
- experimental validation
