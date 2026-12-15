# AE370_Coldplate_Modeling

Code for AE 370 Group Project 2 (Fall 2026, UIUC). We model a copper monoblock cold plate on an ASUS ROG Strix X870-I (Mini-ITX) board with a Ryzen 7 9800X3D. The cold plate covers the CPU, the VRM and a stacked M.2 assembly. The base is a 170 x 170 mm, 3 mm thick copper plate, treated as a 2D transient heat equation with insulated edges. Only the fin field over the CPU is cooled. The VRM and M.2 reach the coolant by conduction through the base.

The model answers two questions:

1. After a CPU load step, how does heat spread across the cold plate, and how long until it raises the temperature over the VRM and M.2? Which of them need their own water channels, and which can rely on conduction to the CPU fin field?
2. After a pump failure, which component reaches its temperature limit first, how long does that take, and does the hottest location on the plate move as the water channels stop removing heat?

## Method

The plate is discretized with the method of lines on a cell-centred grid (five-point stencil), with the M.2 drives and chipset as three lumped nodes. That gives

    M du/dt = -K u + f + P_ccd(t, u) e_c

where the CPU compute-die power P_ccd includes leakage, the 95 °C throttle and the 162 W package power limit. The time integrator is BDF2, written from scratch. Both system matrices are LU-factored once, the first step and the first step after the load change use backward Euler, and the CPU power is evaluated at the extrapolated state 2u^n - u^(n-1) so each step stays linear. The results use a 1 mm grid (28,903 unknowns) and a 0.125 s time step.

## Running it

You need Python 3 with numpy 2.0 or newer (the energy check uses `np.trapezoid`), scipy and matplotlib.

    pip install "numpy>=2.0" scipy matplotlib jupyter
    jupyter notebook AE370_Project2_Combined.ipynb

Run all cells. The combined notebook is self-contained and does not import the `.py` files. It takes about 7 minutes on a laptop and writes the report figures to a `figures/` folder.

## Files

`AE370_Project2_Combined.ipynb` reproduces everything in the report, in the order of the report: the method, the correctness checks, and the results.

The same code is also split by step. The three part notebooks import the `.py` files, so keep them in the same folder.

| File | What it does |
|---|---|
| `board_map.py` | Cell-centred grid over the 170 x 170 mm base and the footprints of the IHS, the 12 VRM power stages and the M.2 stack. Plots the board map. |
| `heat_sources.py` | Load step (20 % to 100 % of 120 W at t = 1 s), leakage and throttle inputs, VRM and M.2 powers, temperature limits. |
| `layer_stack.py` | Copper, IHS, paste, pad and die properties. Coolant-side coefficient, die and VRM-stage temperatures, and the CPU power solve. |
| `matrix_assembly.py` | Builds M, K, f and e_c. Can add the trapped coolant as an extra unknown for the pump-failure case. |
| `setup_for_solver_compiled.ipynb` | Runs the board map, heat sources and layer stack with notes on each. |
| `StiffnessEvaluation.ipynb` | Eigenvalues of A = -M⁻¹K at 2, 1 and 0.5 mm, the stiffness ratio and the forward Euler limit. |
| `BDF2_Solver.ipynb` | The BDF2 time marcher, the exact-solution test, time and space convergence, the time step choice, the energy balance and a 120 s load-step run. |

The `.png` and `.pdf` files in the repo are the figures used in the report.

## Checks

- An exact solution of a linearized case (5 mm grid) converges at second order in time, run through the same solver code as the full model.
- The full model converges at second order in time away from the load step, against a Δt = 1/128 s reference on the 1 mm grid.
- The full-load steady state on 2, 1, 0.5 and 0.25 mm grids sets the spatial error at 1 mm to about 0.19 K at the die and 0.05 K at the VRM and M.2.
- At steady state, the heat leaving through the coolant matches the 160.11 W input to a relative difference of 1.3e-13.

## Results in brief

After the load step, the die rises 23.7 K, almost entirely across the paste, IHS and die. The rest of the base warms almost evenly by about 1.74 K, which is the extra power divided by the 60 W/K coolant conductance. The VRM peaks at 49 °C and the M.2 lower drive at 72 °C, so neither needs its own channel for this load.

After a pump failure, the die reaches 95 °C first, after about 28 s. The lower M.2 drive reaches 81 °C at 104 s, the top drive at 147 s and the VRM reaches 125 °C at 506 s. The hottest point on the base moves from under the M.2 to the CPU, then to the VRM once throttling cuts the CPU power. The amount of trapped water sets these times far more than the fin-field coefficient does.
