"""
board_map.py -- Step 1: where the components are.

Cell-centred mesh of the 170 x 170 mm copper base, which covers the whole
ASUS ROG Strix X870-I (Mini-ITX) board, and the footprints of the parts that
touch it. No physics in this file.

Coordinates in mm, board viewed from the component side:
    origin (0, 0) = bottom-left corner of the board
    x to the right  (rear I/O edge at x = 0, DIMM / 24-pin edge at x = 170)
    y upward        (PCIe slot edge at y = 0, top edge at y = 170)

Cell (j, l) covers [j*dx, (j+1)*dx] x [l*dx, (l+1)*dx]; its centre is
((j + 1/2) dx, (l + 1/2) dx). Cells are numbered k = l*n + j (x runs fastest).
Rectangles are (x_min, x_max, y_min, y_max). Positions come from ASUS's
top-down render, about +/-3 mm.
"""
import numpy as np

BOARD_SIZE = 170.0   # mm, copper base = whole board

CPU_CENTRE = (89.0, 100.0)
IHS_SIDE = 35.0      # mm; 35 x 35 mm puts 12.7 J/K of base under the IHS

IHS = (CPU_CENTRE[0] - IHS_SIDE / 2, CPU_CENTRE[0] + IHS_SIDE / 2,
       CPU_CENTRE[1] - IHS_SIDE / 2, CPU_CENTRE[1] + IHS_SIDE / 2)
# 12 VRM power stages, 5 x 6 mm each, in a column left of the socket
VRM_STAGES = [(38.5, 43.5, 63.0 + 8 * i, 69.0 + 8 * i) for i in range(12)]
VRM = (32.0, 50.0, 60.0, 160.0)          # outline of the VRM area (for plots)
M2 = (35.0, 128.0, 18.0, 42.0)           # M.2 stack footprint (thermal pad on the top drive)

# Coolant: the 60 x 80 mm coolant plate sits over the CPU; only the fin field
# over the IHS removes heat. Position of the coolant plate is for plots only.
COOLANT_PLATE = (CPU_CENTRE[0] - 30, CPU_CENTRE[0] + 30, CPU_CENTRE[1] - 40, CPU_CENTRE[1] + 40)
FIN_FIELD = IHS

# Footprints by name; coverage() and mask() accept a name or a rectangle
COMPONENTS = {"cpu": IHS, "vrm": VRM, "m2": M2}


def _rect(r):
    return COMPONENTS[r] if isinstance(r, str) else r


class BoardMesh:
    """Uniform cell-centred mesh of the copper base, spacing dx [mm]."""

    def __init__(self, dx=1.0):
        n = int(round(BOARD_SIZE / dx))
        if not np.isclose(n * dx, BOARD_SIZE):
            raise ValueError("dx must divide 170 mm evenly (5, 2, 1, 0.5 mm, ...)")
        self.dx, self.n = dx, n
        self.xc = (np.arange(n) + 0.5) * dx          # cell-centre coordinates
        self.yc = (np.arange(n) + 0.5) * dx
        self.X, self.Y = np.meshgrid(self.xc, self.yc)

    @property
    def shape(self):
        return (self.n, self.n)

    @property
    def n_cells(self):
        return self.n * self.n

    @property
    def n_nodes(self):
        """Number of base-plate unknowns (one per cell)."""
        return self.n_cells

    def cell_area(self):
        """Area of every cell [mm^2], shape (n, n)."""
        return np.full(self.shape, self.dx ** 2)

    @property
    def extent(self):
        return [0.0, BOARD_SIZE, 0.0, BOARD_SIZE]

    def index(self, j, l):
        return l * self.n + j

    def coverage(self, rect):
        """Fraction (0 to 1) of every cell inside a rectangle or named component,
        shape (n, n) indexed [l, j]."""
        x0, x1, y0, y1 = _rect(rect)
        lo = np.arange(self.n) * self.dx
        hi = lo + self.dx
        ox = np.clip(np.minimum(hi, x1) - np.maximum(lo, x0), 0.0, None)
        oy = np.clip(np.minimum(hi, y1) - np.maximum(lo, y0), 0.0, None)
        return np.outer(oy, ox) / self.dx ** 2

    def mask(self, rect):
        """True where at least half of the cell is inside the rectangle or component."""
        return self.coverage(rect) >= 0.5


def plot_map(mesh):
    """Draw the board map in the output."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    ax.add_patch(Rectangle((0, 0), BOARD_SIZE, BOARD_SIZE, fill=False, lw=2, color="k"))
    box = lambda r, **kw: ax.add_patch(Rectangle((r[0], r[2]), r[1] - r[0], r[3] - r[2], **kw))
    box(COOLANT_PLATE, fill=False, ls="--", ec="#1e88c8", lw=1.5)
    box(IHS, fc="#d1495b", alpha=0.45, ec="#d1495b")
    for s in VRM_STAGES:
        box(s, fc="#edae49", alpha=0.8, ec="#b07d1a")
    box(M2, fc="#00798c", alpha=0.45, ec="#00798c")
    ax.text(*CPU_CENTRE, "CPU (IHS)\nfin field", ha="center", va="center", fontsize=9, weight="bold")
    ax.text(41, 162, "VRM (12 stages)", ha="center", fontsize=9, weight="bold")
    ax.text(81.5, 30, "M.2 stack", ha="center", va="center", fontsize=9, weight="bold")
    ax.text(CPU_CENTRE[0], COOLANT_PLATE[3] + 3, "60 x 80 mm coolant plate", ha="center",
            fontsize=8, color="#1e88c8")
    ax.plot(0, 0, "ko")
    ax.annotate("(0, 0)", (0, 0), (3, -9), fontsize=9)
    ax.set_xlim(-6, 176); ax.set_ylim(-12, 176); ax.set_aspect("equal")
    # Grid lines every 20 mm (labelled) and 10 mm
    ax.set_xticks(np.arange(0, BOARD_SIZE + 1, 20)); ax.set_yticks(np.arange(0, BOARD_SIZE + 1, 20))
    ax.set_xticks(np.arange(0, BOARD_SIZE + 1, 10), minor=True)
    ax.set_yticks(np.arange(0, BOARD_SIZE + 1, 10), minor=True)
    ax.grid(which="major", color="0.75", lw=0.6)
    ax.grid(which="minor", color="0.88", lw=0.4)
    ax.set_axisbelow(True)
    ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
    ax.set_title(f"Copper base, dx = {mesh.dx:g} mm, {mesh.n_cells:,} cells")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    mesh = BoardMesh(1.0)
    print(f"{mesh.n} x {mesh.n} cells, dx = {mesh.dx} mm")
    print("IHS cells:", int(mesh.mask(IHS).sum()), " M.2 cells:", int(mesh.mask(M2).sum()))
    plot_map(mesh)
