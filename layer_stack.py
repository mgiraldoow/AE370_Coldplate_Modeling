"""
layer_stack.py -- Step 3: the layers between each component and the cold-plate base.

How the stack enters the model:
  * Cold-plate base (copper): the main 2D field on the whole board mesh.
  * IHS (copper, 3.42 mm): a second 2D field on the CPU nodes only. It spreads
    heat sideways before it reaches the base.
  * Thin layers (die, solder, PTM7950, thermal pads) store little heat, so each
    is an area resistance R'' = t/k [m^2 K/W] instead of its own field.
  * IHS and base are coupled at each CPU node by a conductance G = 1/R'' through
    the PTM7950 (plus half of each plate's thickness).
  * VRM and M.2 heat goes straight into the base. Their temperature is read back
    as T_component = T_base + q'' * R''_below.
The coolant model (the team's channel design) adds the wetted-face sink to the base field.
"""
import numpy as np

from board_map import BoardMesh
from heat_sources import flux_map

# Material properties: k [W/(m K)], rho [kg/m^3], cp [J/(kg K)]
MATERIALS = {
    "copper":  (391.0, 8940.0, 385.0),   # C101; also used for the Ni-plated IHS
    "silicon": (130.0, 2329.0, 700.0),
    "indium":  (86.0, 7310.0, 233.0),
    "ptm7950": (8.5, 2800.0, 1000.0),    # cp not published (assumed); layer is too thin to matter
    "pad":     (12.0, 2800.0, 1000.0),   # 12 W/(m K) thermal pad; cp assumed
}

BASE_THICKNESS = 4.0e-3   # m, nominal cold-plate base
IHS_THICKNESS = 3.42e-3   # m, IHS top plate

# Thin layers below each source: (name, material, thickness [m]) or (name, None, R'' [m^2 K/W])
STACKS = {
    "cpu": [("die (CCD on V-cache)", "silicon", 0.70e-3),   # thickness assumed
            ("indium solder TIM", "indium", 0.20e-3)],      # thickness assumed
    "cpu_to_base": [("PTM7950", "ptm7950", 0.04e-3)],       # between IHS and base
    "vrm": [("thermal pad", "pad", 1.0e-3)],
    "m2": [("riser + heatsink path (lumped)", None, 0.3e-4),  # estimate, 0.1-0.5 K cm^2/W
           ("thermal pad", "pad", 1.0e-3)],
}


def layer_R(layer):
    """Area resistance of one layer [m^2 K/W]."""
    _, mat, val = layer
    return val if mat is None else val / MATERIALS[mat][0]


def stack_R(name):
    """Sum of the layer resistances of one stack [m^2 K/W]."""
    return sum(layer_R(layer) for layer in STACKS[name])


def plate_fields(mesh, thickness, mask=None):
    """In-plane conductance k*t [W/K] and heat capacity rho*c*t [J/(m^2 K)] of a
    copper plate. With a mask, the fields are zero outside it (used for the IHS)."""
    k, rho, cp = MATERIALS["copper"]
    kt = np.full(mesh.shape, k * thickness)
    rhoct = np.full(mesh.shape, rho * cp * thickness)
    if mask is not None:
        kt[~mask] = 0.0
        rhoct[~mask] = 0.0
    return kt, rhoct


def base_fields(mesh):
    return plate_fields(mesh, BASE_THICKNESS)


def ihs_fields(mesh):
    return plate_fields(mesh, IHS_THICKNESS, mesh.mask("cpu"))


def ihs_base_coupling(mesh):
    """G [W/(m^2 K)] between the IHS and base fields, on CPU nodes (0 elsewhere).
    Path: half the IHS, the PTM7950, half the base."""
    k_cu = MATERIALS["copper"][0]
    R = IHS_THICKNESS / (2 * k_cu) + stack_R("cpu_to_base") + BASE_THICKNESS / (2 * k_cu)
    return np.where(mesh.mask("cpu"), 1.0 / R, 0.0)


def component_temperature(name, T_field, mesh):
    """Temperature of each component's hottest point from the solved fields.
    cpu: T_field is the IHS field (die heat crosses the die and solder, then half the IHS).
         This 1D estimate is a lower bound: the CCD is much smaller than the IHS.
    vrm, m2: T_field is the base field."""
    q = flux_map(mesh, name)
    R = stack_R(name)
    if name == "cpu":
        R += IHS_THICKNESS / (2 * MATERIALS["copper"][0])
    m = mesh.mask(name)
    return float(np.max(T_field[m] + q[m] * R))


if __name__ == "__main__":
    mesh = BoardMesh(dx=1.0)
    for name in ("cpu", "cpu_to_base", "vrm", "m2"):
        print(f"{name}:")
        for layer in STACKS[name]:
            print(f"   {layer[0]:32s} R'' = {layer_R(layer) * 1e4:.3f} K cm^2/W")
        print(f"   {'total':32s} R'' = {stack_R(name) * 1e4:.3f} K cm^2/W")
    kt, rhoct = base_fields(mesh)
    print(f"base: k*t = {kt[0, 0]:.3f} W/K, rho*c*t = {rhoct[0, 0]:.0f} J/(m^2 K)")
    G = ihs_base_coupling(mesh)
    print(f"IHS -> base coupling G = {G.max():.3e} W/(m^2 K) on {int((G > 0).sum())} CPU nodes")
