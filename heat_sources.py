"""
heat_sources.py -- Step 2: how much heat each component puts out, and its limit.

Uses the mesh and footprints from board_map.py. Values marked ASSUMED are
engineering estimates.
"""
import numpy as np

from board_map import BoardMesh, IHS, VRM_STAGES

# Coolant and load step (team's BDF2 notebook)
U_COOLANT = 35.0      # degC, coolant temperature u_w
T_ON = 1.0            # s, load-step time
IDLE_FRACTION = 0.2   # CPU runs at 20 % of its load before T_ON
P_CPU_LOAD = 120.0    # W, prescribed CPU power at full load, P_dyn + P_iod (before leakage)

# CPU power: P_ccd = min{P_dyn + P_L exp(beta (u_die - u_ref)), P_th, P_PPT - P_iod}
P_IOD = 15.0          # W, ASSUMED
P_DYN_LOAD = P_CPU_LOAD - P_IOD                    # 105 W
P_DYN_IDLE = IDLE_FRACTION * P_CPU_LOAD - P_IOD    # 9 W, so the idle CPU gets 24 W before leakage
P_LEAK, BETA, U_REF = 20.0, 0.03, 70.0             # W, 1/K, degC
T_THROTTLE = 95.0     # degC
P_PPT = 162.0         # W

# VRM: 12 power stages x 1 W
N_STAGES = len(VRM_STAGES)
P_STAGE = 1.0

# M.2 stack lumped nodes: top drive, lower drive, chipset
P_M2 = {"d1": 2.0, "d2": 2.0, "c": 7.0}

# Full-load powers by component [W] (CPU before leakage)
POWER = {"cpu": P_CPU_LOAD, "vrm": N_STAGES * P_STAGE, "m2": sum(P_M2.values())}

# Temperature limits [degC]: CPU die, VRM power stage, M.2 SSD (throttle)
LIMITS = {"cpu": 95.0, "vrm": 125.0, "m2": 81.0}


def load_step(t):
    """CPU load fraction: IDLE_FRACTION up to and including T_ON, then 1.
    At T_ON the load takes its left (idle) value, so the step ending at T_ON
    is still idle."""
    return IDLE_FRACTION if t <= T_ON + 1e-12 else 1.0


def p_dyn(t):
    """Prescribed compute-die load P_dyn(t)."""
    return P_DYN_IDLE if t <= T_ON + 1e-12 else P_DYN_LOAD


def ihs_weights(mesh):
    """e_c: spreads 1 W uniformly over the IHS footprint (sums to 1), shape (n, n)."""
    c = mesh.coverage(IHS)
    return c / c.sum()


def vrm_power(mesh):
    """Watts of VRM heat in every cell (12 stages, each spread over its 5 x 6 mm pad)."""
    P = np.zeros(mesh.shape)
    for s in VRM_STAGES:
        c = mesh.coverage(s)
        P += P_STAGE * c / c.sum()
    return P


if __name__ == "__main__":
    mesh = BoardMesh(1.0)
    print(f"CPU: P_dyn {P_DYN_IDLE:.0f} -> {P_DYN_LOAD:.0f} W at t = {T_ON} s, P_iod {P_IOD:.0f} W")
    print(f"e_c sums to {ihs_weights(mesh).sum():.6f}; VRM {vrm_power(mesh).sum():.2f} W; M.2 {P_M2}")
    print("Limits", LIMITS, "; coolant", U_COOLANT, "C")
