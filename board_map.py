"""
board_map.py -- Step 1: where the components are.

Mesh of the ASUS ROG Strix X870-I (Mini-ITX, 170 x 170 mm) board footprint and
the footprints of the three heat sources. No physics in this file.

Coordinates in mm, board viewed from the component side:
    origin (0, 0) = bottom-left corner of the board
    x to the right  (rear I/O edge at x = 0, DIMM / 24-pin edge at x = 170)
    y upward        (PCIe slot edge at y = 0, top edge at y = 170)

Each footprint is a rectangle (x_min, x_max, y_min, y_max). Positions were scaled
from ASUS's top-down product render; expect about +/-3 mm error.
"""
import numpy as np

BOARD_SIZE = 170.0  # mm

COMPONENTS = {
    # CPU: IHS contact area (~910 mm^2) as an equal-area square centred at (89, 100)
    "cpu": (73.9, 104.1, 84.9, 115.1),
    # VRM: column of power stages and chokes left of the socket
    "vrm": (32.0, 50.0, 60.0, 160.0),
    # M.2 stack: two stacked SSDs over the chipset, between socket and PCIe slot
    "m2": (35.0, 128.0, 18.0, 42.0),
}


class BoardMesh:
    """Uniform node mesh. Node (i, j) sits at (x_i, y_j) = (i*dx, j*dx).

    2D arrays are indexed [j, i] (row = y, column = x), so
    plt.imshow(field, origin="lower", extent=mesh.extent) draws the board upright.
    """

    def __init__(self, dx=1.0):
        n = int(round(BOARD_SIZE / dx))
        if not np.isclose(n * dx, BOARD_SIZE):
            raise ValueError("dx must divide 170 mm evenly (2, 1, 0.5, 0.25 mm, ...)")
        self.dx = dx
        self.n = n                                   # intervals per side
        self.x = np.linspace(0.0, BOARD_SIZE, n + 1)
        self.y = np.linspace(0.0, BOARD_SIZE, n + 1)
        self.X, self.Y = np.meshgrid(self.x, self.y)

    @property
    def shape(self):
        return (self.n + 1, self.n + 1)

    @property
    def n_nodes(self):
        return (self.n + 1) ** 2

    @property
    def extent(self):
        return [0.0, BOARD_SIZE, 0.0, BOARD_SIZE]

    def index(self, i, j):
        """Flatten node (i, j) to k = j*(n+1) + i (x runs fastest)."""
        return j * (self.n + 1) + i

    def _cell_edges(self):
        """Edges of each node's control volume (half cells on the board edge)."""
        lo = np.clip(self.x - self.dx / 2, 0.0, BOARD_SIZE)
        hi = np.clip(self.x + self.dx / 2, 0.0, BOARD_SIZE)
        return lo, hi

    def cell_area(self):
        """Control-volume area of every node [mm^2]."""
        lo, hi = self._cell_edges()
        return np.outer(hi - lo, hi - lo)

    def coverage(self, name):
        """Fraction (0 to 1) of each node's control volume inside a component."""
        x0, x1, y0, y1 = COMPONENTS[name]
        lo, hi = self._cell_edges()
        ox = np.clip(np.minimum(hi, x1) - np.maximum(lo, x0), 0.0, None)
        oy = np.clip(np.minimum(hi, y1) - np.maximum(lo, y0), 0.0, None)
        return np.outer(oy, ox) / self.cell_area()

    def mask(self, name):
        """True at nodes whose control volume is at least half inside the component."""
        return self.coverage(name) >= 0.5

    def region_map(self):
        """0 = plate only, 1 = CPU, 2 = VRM, 3 = M.2 stack."""
        rid = np.zeros(self.shape, dtype=int)
        for code, name in ((1, "cpu"), (2, "vrm"), (3, "m2")):
            rid[self.mask(name)] = code
        return rid


def plot_map(mesh):
    """Draw the board map in the output (nothing is saved)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    colors = {"cpu": "#d1495b", "vrm": "#edae49", "m2": "#00798c"}
    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    ax.add_patch(Rectangle((0, 0), BOARD_SIZE, BOARD_SIZE, fill=False, lw=2, color="k"))
    step = max(1, int(round(10 / mesh.dx)))           # grid line every 10 mm
    for v in mesh.x[::step]:
        ax.axvline(v, color="0.88", lw=0.5, zorder=0)
        ax.axhline(v, color="0.88", lw=0.5, zorder=0)
    for name, (x0, x1, y0, y1) in COMPONENTS.items():
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=colors[name], ec=colors[name],
                               alpha=0.45, lw=1.5))
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, name.upper(), ha="center", va="center",
                fontsize=10, weight="bold")
    ax.plot(0, 0, "ko")
    ax.annotate("(0, 0)", (0, 0), (3, -9), fontsize=9)
    ax.set_xlim(-6, 176); ax.set_ylim(-12, 176); ax.set_aspect("equal")
    ax.set_xlabel("x [mm]  (rear I/O  ->  DIMM / 24-pin)")
    ax.set_ylabel("y [mm]  (PCIe slot  ->  top edge)")
    ax.set_title(f"Board map, dx = {mesh.dx:g} mm, {mesh.n_nodes:,} nodes")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    mesh = BoardMesh(dx=1.0)
    print(f"Mesh: {mesh.n + 1} x {mesh.n + 1} nodes, dx = {mesh.dx} mm")
    for name, (x0, x1, y0, y1) in COMPONENTS.items():
        print(f"  {name:4s} x {x0:6.1f}-{x1:6.1f}  y {y0:6.1f}-{y1:6.1f} mm"
              f"  ({x1 - x0:.1f} x {y1 - y0:.1f} mm, {mesh.mask(name).sum()} nodes)")
    plot_map(mesh)
