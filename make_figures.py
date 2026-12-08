# make_figures.py
#
# The report figures of every case, in one style (src/fenicsx_ns/style.py), as PNG and PDF in output_figures/.
#
# Usage: python make_figures.py [case ...]     cases: taylor-green ethier-steinman dfg-2D-1 dfg-2D-2 dfg-2D-3 oscillating
# Each simulation is stored in output_figures/cache/ and reused, so changing a figure only redraws it; delete the
# .npz file to run the simulation again. Run in serial (the cache is in the dof ordering of one process).

import os
import sys

import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt

from fenicsx_ns import (FluidParameters, NavierStokesSolver, Progress, Snapshots, StabilizationParameters,
                        TimeParameters, TimeScheme, style)
from fenicsx_ns import plotting as fp
from fenicsx_ns.cases.dfg_cylinder import DFGCylinderCase, OscillatingCylinderCase
from fenicsx_ns.cases.ethier_steinman import EthierSteinmanCase
from fenicsx_ns.cases.taylor_green import TaylorGreenCase
from fenicsx_ns.solvers.navier_stokes import t_h_space

OUTPUT = "output_figures"
CACHE = f"{OUTPUT}/cache"
pv.OFF_SCREEN = True
style.use()


def simulate(name, case, time_params, *, every=10, start=None, stabilization=StabilizationParameters()):
    # The snapshots of a run of case, from the cache if it is there
    path = f"{CACHE}/{name}.npz"
    if os.path.exists(path):
        msh, _ = case.create_mesh()
        return Snapshots.load(path, *t_h_space(msh))

    snapshots = Snapshots(every=every, start=start)
    solver = NavierStokesSolver(case=case, time_params=time_params, scheme=TimeScheme.bdf2(),
                                stabilization=stabilization, observers=[Progress(), snapshots])
    solver.run()
    os.makedirs(CACHE, exist_ok=True)
    snapshots.save(path)
    return snapshots


def fields_at(snapshots, t, exact=None):
    # The velocity and pressure closest to time t on one grid; with an exact solution also "Exact Velocity",
    # "Exact Pressure" and "Velocity Error" (the magnitude of the difference)
    u, p = snapshots.velocity(t), snapshots.pressure(t)
    functions = [u, p]
    if exact is not None:
        t_ = snapshots.time(t)
        u_ex = type(u)(u.function_space, name="Exact Velocity")
        u_ex.interpolate(exact.u_np(t_))
        p_ex = type(p)(p.function_space, name="Exact Pressure")
        p_ex.interpolate(exact.p_np(t_))
        functions += [u_ex, p_ex, fp.difference(u, u_ex, name="Velocity Error")]
    return fp.to_grid(*functions)


# ---------------------------------------------------------------------------------------------------------------------
# Cases with an exact solution
# ---------------------------------------------------------------------------------------------------------------------

def taylor_green():
    fluid = FluidParameters(nu=0.1, rho=1.0)
    case = TaylorGreenCase(N=32, fluid_params=fluid, U0=1.0, wave_number=2 * np.pi)
    T = 0.1
    snapshots = simulate("taylor_green", case, TimeParameters(t0=0.0, dt=1e-3, T=T), every=100)
    grid = fields_at(snapshots, T, exact=case.exact)
    t = snapshots.time(T)

    renders = [fp.render_2d(grid, "Velocity", "speed", width=900, streamlines="Velocity", density=1.2),
               fp.render_2d(grid, "Pressure", "pressure", width=900, contours=8)]
    fig = fp.field_figure(renders, ncols=2, shared_colorbar=False, titles=["Velocity", "Pressure"], width=0.75 * style.TEXT_WIDTH,
                          suptitle=f"Taylor–Green vortex, $t = {t:.2f}$")
    style.save(fig, f"{OUTPUT}/taylor_green_fields")

    clim = style.clim("speed", grid["|Exact Velocity|"])
    renders = [fp.render_2d(grid, "Velocity", "speed", clim=clim, width=900),
               fp.render_2d(grid, "Exact Velocity", "speed", clim=clim, width=900),
               fp.render_2d(grid, "Velocity Error", "error", width=900)]
    fig = fp.field_figure(renders, ncols=3, shared_colorbar=False,
                          titles=["Computed $|\\mathbf{u}_h|$", "Exact $|\\mathbf{u}|$", "Error $|\\mathbf{u}_h - \\mathbf{u}|$"],
                          suptitle=f"Taylor–Green vortex: computed and exact velocity, $t = {t:.2f}$")
    style.save(fig, f"{OUTPUT}/taylor_green_error")


def ethier_steinman():
    fluid = FluidParameters(nu=1.0, rho=1.0)
    case = EthierSteinmanCase(N=12, fluid_params=fluid, a=np.pi / 4, d=np.pi / 2)
    T = 0.05
    snapshots = simulate("ethier_steinman", case, TimeParameters(t0=0.0, dt=5e-3, T=T), every=10)
    grid = fields_at(snapshots, T, exact=case.exact)
    t = snapshots.time(T)
    showcase_3d(grid, f"Ethier–Steinman flow, $t = {t:.2f}$", "ethier_steinman")

    # Computed, exact and error on the same three planes
    clim = style.clim("speed", grid["|Exact Velocity|"])
    renders = []
    for name, kind, c in (("Velocity", "speed", clim), ("Exact Velocity", "speed", clim), ("Velocity Error", "error", None)):
        layers, c = fp.cutaway(grid, name, kind, clim=c)
        renders.append(fp.render_3d(layers + fp.outline(grid), kind, c, size=(900, 800), ticks=2))
    fig = fp.field_figure(renders, ncols=3, shared_colorbar=False,
                          titles=["Computed $|\\mathbf{u}_h|$", "Exact $|\\mathbf{u}|$", "Error $|\\mathbf{u}_h - \\mathbf{u}|$"],
                          suptitle=f"Ethier–Steinman flow: computed and exact velocity, $t = {t:.2f}$")
    style.save(fig, f"{OUTPUT}/ethier_steinman_error")


def showcase_3d(grid, title, name, *, points=None, n=6, camera="iso", cut=None):
    # A 3D flow in two views: the speed on a cut-away view, and arrows along the velocity coloured by the speed.
    # Nothing here depends on the geometry, so the annulus can use it as it is: pass cut for the part to cut away
    # (default: the octant facing the camera), points for where the arrows go (default: a lattice of about n points
    # along the longest side; e.g. a few pv.Disc cross-sections for an annulus), and camera.
    size = (1000, 900)
    frame = fp.outline(grid)
    solid, clim = fp.cutaway(grid, "Velocity", "speed", cut=cut)
    arrows, _ = fp.glyphs(grid, "Velocity", "speed", points=points, n=n, clim=clim)

    renders = [fp.render_3d(solid + frame, "speed", clim, size=size, camera=camera),
               fp.render_3d(arrows + frame, "speed", clim, size=size, camera=camera)]
    fig = fp.field_figure(renders, ncols=2, suptitle=title, titles=["Speed", "Velocity"])
    style.save(fig, f"{OUTPUT}/{name}_fields")
    return fig


# ---------------------------------------------------------------------------------------------------------------------
# Flow past a cylinder
# ---------------------------------------------------------------------------------------------------------------------

def channel_figure(grid, panels, title, path):
    # Full-width panels of the channel stacked on top of each other, one colour bar each.
    # panels: list of (array name, kind, panel title, render_2d options)
    renders = [fp.render_2d(grid, name, kind, **options) for name, kind, _, options in panels]
    fig = fp.field_figure(renders, ncols=1, shared_colorbar=False, titles=[t for _, _, t, _ in panels], suptitle=title)
    style.save(fig, path)


def time_series_figure(snapshots, times, name, kind, title, path, *, clim=None, **options):
    # The same field of one simulation at several times, one colour scale for all of them
    grids = [fields_at(snapshots, t) for t in times]
    if clim is None:
        values = np.concatenate([g[fp._scalars(g, name)] for g in grids])
        clim = style.clim(kind, values)
    renders = [fp.render_2d(g, name, kind, clim=clim, **options) for g in grids]
    fig = fp.field_figure(renders, ncols=1, titles=[f"$t = {snapshots.time(t):.2f}$" for t in times], suptitle=title)
    style.save(fig, path)


def dfg(variant):
    case = DFGCylinderCase(variant)
    name = f"dfg_{variant}"
    if variant == "2D-1":
        snapshots = simulate(name, case, TimeParameters(t0=0.0, dt=1 / 50, T=10.0), every=50, start=10.0)
        grid = fields_at(snapshots, 10.0)
        channel_figure(grid, [("Velocity", "speed", "Velocity", {"streamlines": "Velocity", "density": 1.0}),
                              ("Pressure", "pressure", "Pressure", {"contours": 12})],
                       "DFG 2D-1: steady flow past a cylinder, Re = 20", f"{OUTPUT}/{name}_fields")

    elif variant == "2D-2":
        T = 10.0
        snapshots = simulate(name, case, TimeParameters(t0=0.0, dt=1 / 400, T=T), every=10, start=T - 0.5)
        grid = fields_at(snapshots, T)
        channel_figure(grid, [("Velocity", "speed", "Speed", {}),
                              ("Pressure", "pressure", "Pressure", {})],
                       f"DFG 2D-2: vortex shedding behind a cylinder, Re = 100, $t = {snapshots.time(T):.2f}$",
                       f"{OUTPUT}/{name}_fields")
        # One shedding period (St = D f / U_mean = 0.3 gives a period of about 0.33) in four steps
        period = case.D / (0.3 * case.U_mean)
        times = T - period + period * np.arange(4) / 4
        time_series_figure(snapshots, times, "Velocity", "speed", "DFG 2D-2: speed over one shedding period",
                           f"{OUTPUT}/{name}_cycle")

    else:
        snapshots = simulate(name, case, TimeParameters(t0=0.0, dt=1 / 400, T=8.0), every=40)
        times = [2, 4, 5, 6, 7, 8]
        time_series_figure(snapshots, times, "Velocity", "speed",
                           "DFG 2D-3: speed as the inflow rises and falls, $U(t) \\propto \\sin(\\pi t / 8)$",
                           f"{OUTPUT}/{name}_speed")


def oscillating():
    case = OscillatingCylinderCase(U_max=1.5, period=8.0)
    snapshots = simulate("oscillating", case, TimeParameters(t0=0.0, dt=1 / 200, T=case.period), every=20,
                         stabilization=StabilizationParameters(backflow=1.0))
    # Three times during outflow through the open boundary, three during inflow through it
    times = case.period * np.array([1, 2, 3, 5, 6, 7]) / 8
    time_series_figure(snapshots, times, "Velocity", "speed",
                       "Oscillating flow past a cylinder: speed and streamlines (the flow reverses at $t = 4$)",
                       f"{OUTPUT}/oscillating_speed", streamlines="Velocity", density=1.0)
    time_series_figure(snapshots, times, "Pressure", "pressure", "Oscillating flow past a cylinder: pressure",
                       f"{OUTPUT}/oscillating_pressure")


# ---------------------------------------------------------------------------------------------------------------------
# Meshes
# ---------------------------------------------------------------------------------------------------------------------

def meshes():
    # The mesh of every case, as used in the simulations above
    fluid = FluidParameters(nu=1.0, rho=1.0)

    # Taylor-Green: 32 x 32 quadrilaterals
    msh, _ = TaylorGreenCase(N=32, fluid_params=fluid, U0=1.0, wave_number=2 * np.pi).create_mesh()
    render = fp.render_mesh_2d(fp.mesh_grid(msh), width=1200)
    fig = fp.field_figure([render], width=0.45 * style.TEXT_WIDTH,
                          suptitle=f"Taylor–Green mesh")
 #                         suptitle=f"Taylor–Green mesh\n{fp.mesh_info(msh, *t_h_space(msh))}")
    style.save(fig, f"{OUTPUT}/taylor_green_mesh")

    # DFG channel (all of 2D-1, 2D-2, 2D-3 and the oscillating case): the whole channel and the cylinder close up
    msh, _ = DFGCylinderCase("2D-1").create_mesh()
    grid = fp.mesh_grid(msh)
    zoom = (0.05, 0.55, 0.0, 0.41)
    renders = [fp.render_mesh_2d(grid, width=2400), fp.render_mesh_2d(grid, bounds=zoom, width=1600)]
    fig = fp.field_figure(renders, share=False, titles=["Whole channel", "Around the cylinder"],
                          suptitle=f"DFG channel mesh")
#                          suptitle=f"DFG channel mesh, second order (curved) triangles\n{fp.mesh_info(msh, *t_h_space(msh))}")
    x0, x1, y0, y1 = zoom
    fig.axes[0].add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=style.PUBLISHED,
                                        linewidth=1.2))
    style.save(fig, f"{OUTPUT}/dfg_mesh")

    # Ethier-Steinman: 12 x 12 x 12 hexahedra, with a corner cut away
    msh, _ = EthierSteinmanCase(N=12, fluid_params=fluid, a=np.pi / 4, d=np.pi / 2).create_mesh()
    grid = fp.mesh_grid(msh)
    render = fp.render_3d(fp.mesh_3d(grid) + fp.outline(grid), None, None, size=(1000, 900))
    fig = fp.field_figure([render], width=0.5 * style.TEXT_WIDTH,
                          suptitle=f"Ethier–Steinman mesh")
#                          suptitle=f"Ethier–Steinman mesh\n{fp.mesh_info(msh, *t_h_space(msh))}")
    style.save(fig, f"{OUTPUT}/ethier_steinman_mesh")


CASES = {"taylor-green": taylor_green, "ethier-steinman": ethier_steinman,
         "dfg-2D-1": lambda: dfg("2D-1"), "dfg-2D-2": lambda: dfg("2D-2"), "dfg-2D-3": lambda: dfg("2D-3"),
         "oscillating": oscillating, "meshes": meshes}

if __name__ == "__main__":
    for name in sys.argv[1:] or CASES:
        if name not in CASES:
            raise SystemExit(f"Unknown case {name!r}, expected one of {', '.join(CASES)}")
        print(f"{name} ...", flush=True)
        CASES[name]()
        plt.close("all")
