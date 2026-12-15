"""
layer_stack.py -- Step 3: the layers between each component and the copper base.

Thin layers are resistances; the IHS hands the CPU power to the base as a
uniform flux. Every contact on the lower face adds the base half-thickness
t_b/2k.
"""
import numpy as np

from board_map import IHS_SIDE

K_CU = 390.0            # W/(m K), copper
RHOC_CU = 3.45e6        # J/(m^3 K)
T_BASE = 3.0e-3         # m, base thickness t_b
T_IHS = 3.42e-3         # m, IHS thickness t_i
A_IHS = (IHS_SIDE * 1e-3) ** 2           # m^2
A_CCD = 7.4e-3 * 11.26e-3                # m^2
A_STAGE = 5e-3 * 6e-3                    # m^2, one VRM power stage

R_PASTE = 8e-6          # m^2 K/W, IHS -> base
R_PAD = 1.7e-4          # m^2 K/W, VRM and M.2 pads
R_DIE = 1.2e-5          # m^2 K/W, solder + silicon

G12, G2C = 0.33, 0.50              # W/K, M.2 risers
C_M2 = {"d1": 10.0, "d2": 30.0, "c": 5.0}   # J/K

H_FIN = 6e4             # W/(m^2 K), fin field over the CPU (coolant side)

# Same values under the names the stiffness notebook uses: (k, rho, c_p)
RHO_CU = 8940.0
MATERIALS = {"copper": (K_CU, RHO_CU, RHOC_CU / RHO_CU)}
BASE_THICKNESS, IHS_THICKNESS = T_BASE, T_IHS

HALF_BASE = T_BASE / (2 * K_CU)
G_V = 1.0 / (R_PASTE + T_IHS / (2 * K_CU) + HALF_BASE)   # base <-> IHS, per unit area
G_N = 1.0 / (R_PAD + HALF_BASE)                          # base <-> M.2 top drive


def h_eff(h):
    """Coolant coefficient seen by the base mid-plane: h' = (1/h + t_b/2k)^-1."""
    return 0.0 if h <= 0 else 1.0 / (1.0 / h + HALF_BASE)


def die_temperature(u_hot, p_ccd, p_iod):
    """Die temperature from the hottest base cell under the IHS."""
    u_ihs = u_hot + (p_ccd + p_iod) / A_IHS / G_V
    return u_ihs + p_ccd * (R_DIE + T_IHS / (2 * K_CU)) / A_CCD


def ccd_power(u_hot, p_dyn, p_iod, p_leak, beta, u_ref, t_throttle, p_ppt):
    """Compute-die power with leakage, throttle and PPT. The die temperature is linear in P_ccd,
    u_die = a + b P_ccd, so leakage is solved by a scalar fixed-point iteration."""
    a = die_temperature(u_hot, 0.0, p_iod)
    b = die_temperature(u_hot, 1.0, p_iod) - a
    P = p_dyn
    for _ in range(100):
        P_new = p_dyn + p_leak * np.exp(beta * (a + b * P - u_ref))
        if abs(P_new - P) < 1e-10:
            break
        P = min(P_new, 1e4)
    p_th = (t_throttle - a) / b
    p_cap = p_ppt - p_iod
    P_ccd = max(0.0, min(P, p_th, p_cap))
    mode = "leakage" if P_ccd == P else ("throttle" if P_ccd == max(0.0, p_th) else "PPT")
    return P_ccd, a + b * P_ccd, mode


def stage_temperature(u_cell, p_stage):
    """VRM power-stage temperature from the base temperature under it."""
    return u_cell + p_stage / A_STAGE * (R_PAD + HALF_BASE)


if __name__ == "__main__":
    print(f"g''_v = {G_V:.4g} W/m2K, g''_n = {G_N:.4g} W/m2K, h' (fin) = {h_eff(H_FIN):.4g} W/m2K")
    print(f"Coolant conductance h' A_IHS = {h_eff(H_FIN) * A_IHS:.1f} W/K")
    print(f"Base heat capacity under the IHS = {RHOC_CU * T_BASE * A_IHS:.1f} J/K")
