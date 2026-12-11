"""
heat_sources.py -- Step 2: how much heat each component puts into the plate.

Uses the mesh and footprints from board_map.py. Each component's power is spread
uniformly over its footprint as a heat flux q'' [W/m^2]. The flux uses each node's
area coverage, so the mesh always adds up to exactly the power you asked for,
at any grid spacing.

Also holds the temperature limits the results are compared against.
"""
import numpy as np

from board_map import BoardMesh, COMPONENTS

# Heat loads [W]
POWER = {
    "cpu": 120.0,   # Ryzen 7 9800X3D TDP; default socket power (PPT) is 162 W
    "vrm": 15.0,    # estimate: ~10 % conversion loss at 162 W -> ~18 W
    "m2": 20.0,     # estimate: Gen5 SSD <= 11.6 W + Gen4 SSD ~6 W + chipset ~7 W, not all reaches the plate
}
POWER_RANGE = {"cpu": (120.0, 162.0), "vrm": (10.0, 20.0), "m2": (12.0, 25.0)}

# Temperature limits [degC]
LIMITS = {
    "cpu": 95.0,    # CPU junction, TjMax
    "vrm": 125.0,   # power stage, maximum operating junction temperature
    "m2": 81.0,     # Gen5 SSD controller, thermal throttling starts
}


def footprint_area(name):
    """Footprint area in m^2."""
    x0, x1, y0, y1 = COMPONENTS[name]
    return (x1 - x0) * (y1 - y0) * 1e-6


def flux_map(mesh, name, power=None):
    """Heat flux q''(x, y) [W/m^2] of one component, uniform over its footprint."""
    P = POWER[name] if power is None else power
    return P / footprint_area(name) * mesh.coverage(name)


def total_flux(mesh, powers=None):
    """Sum of the three flux maps [W/m^2]."""
    powers = POWER if powers is None else powers
    return sum(flux_map(mesh, name, P) for name, P in powers.items())


def total_power(mesh, q):
    """Integrate a flux map over the board [W] (check: equals the input power)."""
    return float(np.sum(q * mesh.cell_area() * 1e-6))


def load_step(t, t_on=1.0, idle=0.2):
    """Q1 power profile, as a fraction of POWER: idle until t_on, then full load.
    For Q2 (pump failure) the load is held constant at 1.0."""
    return np.where(np.asarray(t) < t_on, idle, 1.0)


if __name__ == "__main__":
    mesh = BoardMesh(dx=1.0)
    print(f"{'part':5s}{'power':>9s}{'range':>14s}{'area':>12s}{'flux':>14s}{'mesh sum':>11s}{'limit':>9s}")
    for name in COMPONENTS:
        q = flux_map(mesh, name)
        lo, hi = POWER_RANGE[name]
        print(f"{name:5s}{POWER[name]:7.0f} W{lo:7.0f}-{hi:.0f} W"
              f"{footprint_area(name) * 1e6:9.0f} mm2{POWER[name] / footprint_area(name) / 1e4:9.2f} W/cm2"
              f"{total_power(mesh, q):9.2f} W{LIMITS[name]:7.0f} C")
