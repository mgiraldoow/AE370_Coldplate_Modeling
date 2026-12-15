"""
matrix_assembly.py -- assemble the semi-discrete system

    M u' = -K u + f(t) + P_ccd(t, u) e_c,        A = -M^-1 K

Unknowns: the n x n base cells (cell (j, l) -> k = l*n + j),
then the M.2 top drive, lower drive and chipset. For the pump-failure case one
more unknown holds the trapped coolant.

Each row is the energy balance of one cell: conduction k t_b to the four neighbours
(an insulated edge simply has no link), the coolant conductance G_w = h' dx^2,
the M.2 pad conductance G_n = g''_n dx^2 on the M.2 footprint, and the sources.
"""
import numpy as np
from scipy.sparse import coo_matrix, diags

import board_map as bm
import heat_sources as hs
import layer_stack as ls


def coolant_map(mesh, h=None):
    """Coolant-side h [W/(m^2 K)] on every cell. Default: the fin field over the
    CPU only. h may also be a number, an (n, n) array, or a list of
    (rectangle or component name, h) pairs (later pairs overwrite earlier ones)."""
    if h is None:
        h = [("cpu", ls.H_FIN)]
    if isinstance(h, list):
        out = np.zeros(mesh.shape)
        for rect, value in h:
            cov = mesh.coverage(rect)
            out = out * (1 - cov) + value * cov
        return out
    return np.broadcast_to(np.asarray(h, dtype=float), mesh.shape).copy()


def build_system(dx, h=None, water_capacity=None):
    """Assemble M (vector of heat capacities), K (sparse), f, e_c and the
    bookkeeping the solver and read-back need.

    water_capacity: None -> the coolant is held at U_COOLANT (pump running);
                    a number [J/K] -> the trapped coolant becomes one more
                    unknown that only exchanges heat with the base (pump failed).
    """
    mesh = bm.BoardMesh(dx)
    n, Nb = mesh.n, mesh.n_nodes
    area = mesh.cell_area() * 1e-6                     # m^2
    d1, d2, c = Nb, Nb + 1, Nb + 2
    water = water_capacity is not None
    N = Nb + 3 + (1 if water else 0)
    w = Nb + 3 if water else None

    # Heat capacities [J/K]
    C = np.empty(N)
    C[:Nb] = (ls.RHOC_CU * ls.T_BASE * area).ravel()
    C[d1], C[d2], C[c] = ls.C_M2["d1"], ls.C_M2["d2"], ls.C_M2["c"]
    if water:
        C[w] = water_capacity

    rows, cols, vals = [], [], []

    def add_link(p, q, G):
        rows.extend([p, q, p, q]); cols.extend([p, q, q, p]); vals.extend([G, G, -G, -G])

    # Conduction between neighbouring cells: k t_b (face width / spacing = 1)
    G_lat = ls.K_CU * ls.T_BASE
    idx = np.arange(Nb).reshape(n, n)
    for p, q in zip(idx[:, :-1].ravel(), idx[:, 1:].ravel()):
        add_link(p, q, G_lat)
    for p, q in zip(idx[:-1, :].ravel(), idx[1:, :].ravel()):
        add_link(p, q, G_lat)

    # Coolant: G_w = h' dx^2, with h' = (1/h + t_b/2k)^-1
    h_map = coolant_map(mesh, h)
    G_w = np.array([ls.h_eff(v) for v in h_map.ravel()]) * area.ravel()
    f = np.zeros(N)
    for p in np.nonzero(G_w)[0]:
        if water:
            add_link(p, w, G_w[p])
        else:
            rows.append(p); cols.append(p); vals.append(G_w[p])
            f[p] += G_w[p] * hs.U_COOLANT

    # M.2 stack: pad from each base cell under the footprint to the top drive, then the risers
    G_n = (mesh.coverage("m2") * ls.G_N * area).ravel()
    for p in np.nonzero(G_n)[0]:
        add_link(p, d1, G_n[p])
    add_link(d1, d2, ls.G12)
    add_link(d2, c, ls.G2C)

    # Fixed sources: VRM stages, I/O-die power over the IHS, M.2 powers
    e_c = np.zeros(N)
    e_c[:Nb] = hs.ihs_weights(mesh).ravel()
    f[:Nb] += hs.vrm_power(mesh).ravel() + hs.P_IOD * e_c[:Nb]
    f[d1] += hs.P_M2["d1"]; f[d2] += hs.P_M2["d2"]; f[c] += hs.P_M2["c"]

    K = coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsc()
    M = diags(C, format="csc")
    return {
        "mesh": mesh, "M": M, "C": C, "K": K, "f": f, "e_c": e_c, "N": N, "Nb": Nb,
        "d1": d1, "d2": d2, "c": c, "w": w, "G_w": G_w, "h": h_map,
        "hot": np.nonzero(mesh.mask("cpu").ravel())[0],
        "stage_cells": [np.nonzero(mesh.coverage(s).ravel() > 0)[0] for s in bm.VRM_STAGES],
    }


def build_A(dx, h=None):
    """M, K and A = -M^-1 K for the stiffness evaluation. Returns A, M, K."""
    S = build_system(dx, h)
    A = -diags(1.0 / S["C"]) @ S["K"]
    return A.tocsc(), S["M"], S["K"]
