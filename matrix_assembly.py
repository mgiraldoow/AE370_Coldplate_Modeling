import numpy as np

from scipy.sparse import diags, coo_matrix

from board_map import BoardMesh

from layer_stack import (
    MATERIALS,
    BASE_THICKNESS,
    IHS_THICKNESS,
    ihs_base_coupling
)

# Material properties
K_COND, RHO, CP = MATERIALS["copper"]

RHO_C = RHO * CP
KAPPA = K_COND / RHO_C


def build_A(dx, h=0.0):
    """
    Constructs the matrices for the semi-discrete system:

        M*u' = -K*u + f(t)

        A = -M^(-1)*K

    dx: grid spacing [mm]
    h: coolant heat transfer coefficient [W/(m^2 K)]

    Returns A, M, and K.
    """

    # Create the mesh
    mesh = BoardMesh(dx)
    n = mesh.n + 1
    Nb = mesh.n_nodes

    # Identify IHS nodes
    cpu_mask = mesh.mask("cpu")
    Ni = cpu_mask.sum()
    N = Nb + Ni

    # Assign indices to the base plate and IHS
    base_idx = np.arange(Nb).reshape(mesh.shape)

    ihs_idx = np.full(mesh.shape, -1, dtype=int)
    ihs_idx[cpu_mask] = np.arange(Nb, N)

    # Convert control-volume areas to m^2
    area = mesh.cell_area() * 1e-6

    # Heat capacities [J/K]
    Cb = RHO_C * BASE_THICKNESS * area
    Ci = RHO_C * IHS_THICKNESS * area[cpu_mask]

    C = np.concatenate((Cb.ravel(), Ci))

    # Heat capacity matrix
    M = diags(C, format="csc")

    rows = []
    cols = []
    vals = []

    # Add conduction between two nodes
    def add_link(p, q, G):

        rows.extend([p, q, p, q])
        cols.extend([p, q, q, p])
        vals.extend([G, G, -G, -G])

    # Control-volume widths [m]
    lo, hi = mesh._cell_edges()
    widths = (hi - lo) * 1e-3
    ds = dx * 1e-3

    # Conduction within the base plate and IHS
    for idx, thickness in [
        (base_idx, BASE_THICKNESS),
        (ihs_idx, IHS_THICKNESS)
    ]:

        for j in range(n):
            for i in range(n):

                p = idx[j, i]

                if p == -1:
                    continue

                # Conduction in the x direction
                if i < n - 1:

                    q = idx[j, i + 1]

                    if q != -1:

                        G = (
                            K_COND * thickness
                            * widths[j] / ds
                        )

                        add_link(p, q, G)

                # Conduction in the y direction
                if j < n - 1:

                    q = idx[j + 1, i]

                    if q != -1:

                        G = (
                            K_COND * thickness
                            * widths[i] / ds
                        )

                        add_link(p, q, G)

    # Conduction between the IHS and base plate
    G_coupling = ihs_base_coupling(mesh)

    for j, i in np.argwhere(cpu_mask):

        p = base_idx[j, i]
        q = ihs_idx[j, i]

        G = G_coupling[j, i] * area[j, i]

        add_link(p, q, G)

    # Coolant heat transfer coefficient
    h = np.broadcast_to(
        np.asarray(h, dtype=float), mesh.shape
    )

    # Account for half of the base plate thickness
    h_eff = h / (
        1 + h * BASE_THICKNESS / (2 * K_COND)
    )

    # Coolant conductance [W/K]
    G_coolant = (h_eff * area).ravel()

    for p in range(Nb):

        rows.append(p)
        cols.append(p)
        vals.append(G_coolant[p])

    # Thermal conductance matrix
    K = coo_matrix(
        (vals, (rows, cols)),
        shape=(N, N)
    ).tocsc()

    # Construct matrix A
    A = -diags(1 / C) @ K

    return A.tocsc(), M, K