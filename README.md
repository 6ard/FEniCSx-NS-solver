# FEniCSx Navier–Stokes solver

A solver for the incompressible Navier–Stokes equations in 2D and 3D, written with [DOLFINx](https://github.com/FEniCS/dolfinx) 0.11. It is verified on two exact solutions, compared with the DFG cylinder benchmarks, and used for oscillating flow like that of cerebrospinal fluid in the spinal canal.

- **Space:** Taylor–Hood elements, P2 velocity and P1 pressure.
- **Time:** BDF1 or BDF2. The convecting velocity is extrapolated from earlier steps, so each step is one linear system, solved directly with MUMPS.
- **Convection:** skew-symmetric form, with optional backflow stabilization on open boundaries and optional grad-div stabilization.
- **Boundary conditions:** Dirichlet, do-nothing (`DoNothing`) and traction-free (`TrueDoNothing`).

## Installation

Run from this folder, since the last step installs the package `fenicsx_ns` from `src/`:

```bash
conda env create -f environment.yml
conda activate fenicsx
```

## Usage

Run the scripts from this folder, in serial, with the environment activated.

| Script | What it does | Output |
|---|---|---|
| `convergence_studies.py` | Errors and convergence rates in space and time for the exact solutions | `convergence/` |
| `DFG_comparison.py` | Drag, lift and pressure difference compared with the published DFG values | `output_cylinder/` |
| `make_figures.py` | All other figures: fields, meshes, the oscillating cylinder and the annulus | `output_figures/` |
| `taylor_green_gif.py` | Animation of the exact Taylor–Green vortex | `taylor_green.gif` |

The first three run everything by default, or only the parts you name:

```bash
python convergence_studies.py tg-h-bdf2 es-dt-bdf2
python DFG_comparison.py 2D-2
python make_figures.py oscillating annulus --backflow 0
```

- Studies: `tg-h-bdf1`, `tg-h-bdf2`, `tg-dt-bdf1`, `tg-dt-bdf2`, `es-h-bdf2`, `es-dt-bdf2`
- Benchmarks: `2D-1`, `2D-2`, `2D-3`
- Figures: `taylor-green`, `ethier-steinman`, `dfg-2D-1`, `dfg-2D-2`, `dfg-2D-3`, `oscillating`, `annulus`, `annulus-profiles`, `meshes`

**Saved results are reused.** After changing the solver or the parameters of a case, delete the saved files to run it again: `convergence/*.json`, `output_cylinder/*.npz` and `output_figures/cache/*.npz`.

## Test cases

### Taylor–Green vortex (2D, exact) [1]

On the unit square, with $k = 2\pi$:

$$
\begin{aligned}
u &= U_0 \sin(kx)\cos(ky)\,e^{-2\nu k^2 t}, \qquad v = -U_0 \cos(kx)\sin(ky)\,e^{-2\nu k^2 t}, \\
p &= \frac{\rho U_0^2}{4}\left(\cos(2kx) + \cos(2ky)\right)e^{-4\nu k^2 t}.
\end{aligned}
$$

### Ethier–Steinman flow (3D, exact) [2]

On the cube $[-1, 1]^3$, with $a = \pi/4$ and $d = \pi/2$:

$$
\begin{aligned}
u &= -a\left[e^{ax}\sin(ay + dz) + e^{az}\cos(ax + dy)\right]e^{-\nu d^2 t}, \\
v &= -a\left[e^{ay}\sin(az + dx) + e^{ax}\cos(ay + dz)\right]e^{-\nu d^2 t}, \\
w &= -a\left[e^{az}\sin(ax + dy) + e^{ay}\cos(az + dx)\right]e^{-\nu d^2 t}.
\end{aligned}
$$

The pressure is in `src/fenicsx_ns/cases/ethier_steinman.py`. In both exact cases the velocity is prescribed on the whole boundary except one side, which is an open boundary.

### DFG flow past a cylinder (2D) [3]

Steady flow at Re = 20 (2D-1), periodic vortex shedding at Re = 100 (2D-2), and an inflow that rises and falls (2D-3). The reference curves are in `reference/`.

### Oscillating flow past a cylinder (2D)

The DFG channel with the inflow $U_\text{max}\sin(2\pi t/8)$. In the second half of the period the fluid comes back in through the open boundary, which is what the backflow stabilization is for.

### Oscillating flow in an annulus (3D)

A simple model of the spinal canal: the fluid between the cord (radius 5 mm) and the dura (radius 8 mm), over a length of 50 mm and with a period of 0.8 s. The velocity profile is compared with Womersley flow. The mesh is `annulus.msh`.

## Code structure

```
src/fenicsx_ns/
  solvers/                Navier–Stokes and Stokes solvers
  cases/                  The test cases and their meshes
  boundary_conditions.py  Dirichlet and open boundaries
  time_schemes.py         BDF1 and BDF2
  parameters.py           Fluid, time and stabilization parameters
  observers.py            What is recorded during a run: errors, forces, snapshots, ParaView files
  verification.py         Convergence studies
  plotting.py, style.py   Figures and their common style
```

## References

1. [Taylor–Green vortex](https://en.wikipedia.org/wiki/Taylor%E2%80%93Green_vortex), Wikipedia.
2. C. R. Ethier and D. A. Steinman, [Exact fully 3D Navier–Stokes solutions for benchmarking](https://onlinelibrary.wiley.com/doi/abs/10.1002/fld.1650190502), *Int. J. Numer. Methods Fluids* 19 (1994).
3. FeatFlow, [DFG benchmarks 2D-1](https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark1_re20.html), [2D-2](https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark2_re100.html) and [2D-3](https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark3_re100.html).
