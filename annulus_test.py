# annulus_test.py

import os
import sys

import numpy as np

from fenicsx_ns import (NavierStokesSolver, Progress, Snapshots, StabilizationParameters, TimeParameters, TimeScheme,
                        VTXOutput, style)
from fenicsx_ns import plotting as fp
from fenicsx_ns.cases.annulus import AnnulusCase
from make_figures import fields_at # Also applies the project style and renders off screen

OUTPUT = "output_annulus"


def axial_section(grid):
    section = grid.slice(normal="y", origin=(0, 1e-9 * grid.length, 0))
    section.points = section.points[:, [2, 0, 1]]
    section.point_data["Velocity"] = section.point_data["Velocity"][:, [2, 0, 1]]
    return section


def section_series(snapshots, times, name, kind, title, path, *, clim=None, **options):
    # As time_series_figure in make_figures.py, but on the axial section of the 3D annulus
    grids = [axial_section(fields_at(snapshots, t)) for t in times]
    if clim is None:
        values = np.concatenate([g[fp._scalars(g, name)] for g in grids])
        clim = style.clim(kind, values)
    renders = [fp.render_2d(g, name, kind, clim=clim, **options) for g in grids]
    fig = fp.field_figure(renders, ncols=1, titles=[f"$t = {snapshots.time(t):.2f}$" for t in times], suptitle=title)
    turned = {"$x$": "$z$", "$y$": "$x$"} # render_2d labels the axes x and y; here they are z and x
    for ax in fig.axes:
        ax.set_xlabel(turned.get(ax.get_xlabel(), ax.get_xlabel()))
        ax.set_ylabel(turned.get(ax.get_ylabel(), ax.get_ylabel()))
        if ax.images: # The panels (the colour bar has no image)
            # The cord is not part of the mesh, so the render leaves it empty; draw it like the cylinder in the DFG figures
            ax.axhspan(-AnnulusCase.Ri, AnnulusCase.Ri, color=style.GEOMETRY, zorder=0, linewidth=0)
            ax.text(np.mean(ax.get_xlim()), 0, "spinal cord", ha="center", va="center", fontsize="small",
                    color=style.OUTLINE)
    style.save(fig, path)


if __name__ == "__main__":
    backflow = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    os.makedirs(OUTPUT, exist_ok=True)

    case = AnnulusCase()
    time_params = TimeParameters(t0=0.0, dt=case.period / 160, T=case.period)

    snapshots = Snapshots(every=20)
    solver = NavierStokesSolver(case=case, time_params=time_params, scheme=TimeScheme.bdf2(),
                                stabilization=StabilizationParameters(backflow=backflow),
                                observers=[Progress(), snapshots, VTXOutput(OUTPUT, every=20)])
    solver.run()

    # The same simulation at different times: three during outflow through the open boundary, three during inflow
    times = case.period * np.array([1, 2, 3, 5, 6, 7]) / 8
    title = f"Oscillating flow in an annulus, backflow stabilization {backflow:g}"
    section_series(snapshots, times, "Velocity", "speed", f"{title}: speed", f"{OUTPUT}/velocity",
                   clim=(0, 1.5 * case.U_max))
    section_series(snapshots, times, "Pressure", "pressure", f"{title}: pressure", f"{OUTPUT}/pressure")
