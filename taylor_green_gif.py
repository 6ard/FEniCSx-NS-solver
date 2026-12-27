# taylor_green_gif.py
#
# Animates the speed of the exact Taylor-Green vortex as it decays, and writes taylor_green.gif.
#
# Usage: python taylor_green_gif.py

import numpy as np
import pyvista as pv
from dolfinx import fem, mesh

from fenicsx_ns import FluidParameters
from fenicsx_ns import plotting as fp
from fenicsx_ns.cases.taylor_green import TaylorGreenCase

N, NU, RHO, U0 = 32, 0.01, 1.0, 1.0
K = 2 * np.pi # One period of the vortex on the unit square
TIMES = np.arange(0, 7, 0.25)
OUTPUT = "taylor_green.gif"


def main():
    case = TaylorGreenCase(N=N, fluid_params=FluidParameters(nu=NU, rho=RHO), U0=U0, wave_number=K,
                           cell_type=mesh.CellType.quadrilateral)
    msh, _ = case.create_mesh()
    u = fem.Function(fem.functionspace(msh, ("Lagrange", 2, (2,))), name="Velocity")

    u.interpolate(case.exact.u_np(TIMES[0]))
    grid = fp.to_grid(u)

    plotter = pv.Plotter(off_screen=True)
    plotter.add_mesh(grid, scalars="|Velocity|", show_edges=True, cmap="plasma", clim=(0, U0),
                     scalar_bar_args=dict(title="speed", vertical=False, width=0.5, position_x=0.25, position_y=0.075))
    plotter.add_text(f"Params: nu={NU:.2f}, k={K:.2f}, rho={RHO:.2f}, N={N}", position="lower_edge")
    plotter.enable_2d_style()
    plotter.view_xy()

    plotter.open_gif(OUTPUT)
    for t in TIMES:
        u.interpolate(case.exact.u_np(t))
        grid["|Velocity|"] = fp.to_grid(u)["|Velocity|"]
        plotter.add_text(f"Time: {t:.2f}", name="time_label", position="upper_edge")
        plotter.write_frame()
    plotter.close()


if __name__ == "__main__":
    main()
