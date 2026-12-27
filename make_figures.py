# make_figures.py
#
# The report figures of every case, in one style (src/fenicsx_ns/style.py), as PNG and PDF in output_figures/.
#
# Usage: python make_figures.py [case ...] [--backflow B]
# cases: taylor-green ethier-steinman dfg-2D-1 dfg-2D-2 dfg-2D-3 oscillating annulus annulus-profiles meshes (default: all)
# --backflow is the backflow stabilization of the oscillating and annulus cases (default 1, 0 turns it off); other
# values than 1 get their own files. These two cases also write ParaView files to output_figures/paraview/.
#
# Each simulation is stored in output_figures/cache/ and reused, so changing a figure only redraws it; delete the
# .npz file to run the simulation again. Run in serial (the cache is in the dof ordering of one process).

import argparse
import os
from fractions import Fraction

import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt

from fenicsx_ns import (FluidParameters, NavierStokesSolver, Progress, Snapshots, StabilizationParameters,
                        TimeParameters, TimeScheme, VTXOutput, style)
from fenicsx_ns import plotting as fp
from fenicsx_ns.cases.dfg_cylinder import CYLINDER, DFGCylinderCase, OscillatingCylinderCase
from fenicsx_ns.cases.ethier_steinman import EthierSteinmanCase
from fenicsx_ns.cases.taylor_green import TaylorGreenCase
from fenicsx_ns.cases.annulus import AnnulusCase
from fenicsx_ns.observers import DragLift, PressureDifference
from fenicsx_ns.solvers.navier_stokes import t_h_space
from dolfinx import geometry

OUTPUT = "output_figures"
CACHE = f"{OUTPUT}/cache"
pv.OFF_SCREEN = True
style.use()


def simulate(name, case, time_params, *, every=10, start=None, stabilization=StabilizationParameters(), observers=()):
    # The snapshots of a run of case, from the cache if it is there (then the extra observers are not run)
    path = f"{CACHE}/{name}.npz"
    if os.path.exists(path):
        msh, _ = case.create_mesh()
        return Snapshots.load(path, *t_h_space(msh))

    snapshots = Snapshots(every=every, start=start)
    solver = NavierStokesSolver(case=case, time_params=time_params, scheme=TimeScheme.bdf2(),
                                stabilization=stabilization, observers=[Progress(), snapshots, *observers])
    solver.run()
    os.makedirs(CACHE, exist_ok=True)
    snapshots.save(path)
    return snapshots


def with_backflow(name, backflow):
    # The file name of a run with this backflow stabilization, so other values do not overwrite the report figures
    return name if backflow == 1 else f"{name}_backflow_{backflow:g}"


def paraview(name, every):
    directory = f"{OUTPUT}/paraview/{name}"
    os.makedirs(directory, exist_ok=True)
    return VTXOutput(directory, every=every)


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


def showcase_3d(grid, title, name, *, points=None, n=6, camera="iso", cut=None, cells=False, solids=()):
    # A 3D flow in two views: the speed on a cut-away view, and arrows along the velocity coloured by the speed.
    # cut: the part to cut away (default: the octant facing the camera); cells: cut whole cells instead of
    # resampling, for curved walls (see fp.cutaway); points: where the arrows go (default: a lattice of about n points
    # along the longest side; e.g. a few pv.Disc cross-sections for an annulus); solids: extra layers drawn in both
    # views, e.g. a solid obstacle that is not part of the mesh.
    size = (1000, 900)
    frame = fp.outline(grid) + list(solids)
    solid, clim = fp.cutaway(grid, "Velocity", "speed", cut=cut, cells=cells)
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


def time_series_figure(snapshots, times, name, kind, title, path, *, clim=None, view=None, decorate=None, **options):
    # The same field of one simulation at several times, one colour scale for all of them.
    # view: turns the grid into the 2D grid to draw (default: the grid itself); decorate: called with the finished figure
    grids = [fields_at(snapshots, t) for t in times]
    if view:
        grids = [view(g) for g in grids]
    if clim is None:
        values = np.concatenate([g[fp._scalars(g, name)] for g in grids])
        clim = style.clim(kind, values)
    renders = [fp.render_2d(g, name, kind, clim=clim, **options) for g in grids]
    fig = fp.field_figure(renders, ncols=1, titles=[f"$t = {snapshots.time(t):.2f}$" for t in times], suptitle=title)
    if decorate:
        decorate(fig)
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


def oscillating(backflow=1.0):
    # The inflow is U_max sin(2 pi t / period): the fluid leaves through the open boundary in the first half of the
    # period and comes back in through it in the second half, as CSF does over a cardiac cycle.
    case = OscillatingCylinderCase(U_max=1.5, period=8.0)
    name = with_backflow("oscillating", backflow)
    forces, pressure = DragLift(CYLINDER, case.U_mean, case.D), PressureDifference(*case.pressure_points)
    snapshots = simulate(name, case, TimeParameters(t0=0.0, dt=1 / 200, T=case.period), every=20,
                         stabilization=StabilizationParameters(backflow=backflow),
                         observers=[forces, pressure, paraview(name, every=20)])
    # Three times during outflow through the open boundary, three during inflow through it
    times = case.period * np.array([1, 2, 3, 5, 6, 7]) / 8
    time_series_figure(snapshots, times, "Velocity", "speed",
                       "Oscillating flow past a cylinder: speed and streamlines (the flow reverses at $t = 4$)",
                       f"{OUTPUT}/{name}_speed", streamlines="Velocity", density=1.0)
    time_series_figure(snapshots, times, "Pressure", "pressure", "Oscillating flow past a cylinder: pressure",
                       f"{OUTPUT}/{name}_pressure")

    # The forces on the cylinder have their own cache file; hasattr is true if the simulation ran just now
    path = f"{CACHE}/{name}_forces.npz"
    if hasattr(forces, "history"):
        np.savez(path, **(forces.history | pressure.history))
    history = np.load(path)
    t = history["t"]
    series = [("Inflow velocity $U(t)$", case.inflow_amplitude(t)), ("Drag coefficient $C_D$", history["C_D"]),
              ("Lift coefficient $C_L$", history["C_L"]), ("Pressure difference $\\Delta p$", history["dp"])]

    fig, axes = plt.subplots(len(series), 1, figsize=(style.TEXT_WIDTH, 6.5), sharex=True, layout="constrained")
    fig.suptitle(f"Oscillating flow past a cylinder, backflow stabilization {backflow:g}", x=0.01, ha="left")
    for ax, (label, values) in zip(axes, series):
        ax.plot(t, values, color=style.SOLVER)
        ax.axvline(case.period / 2, color=style.MUTED, linestyle="--", linewidth=1) # The flow reverses here
        ax.set_ylabel(label)
    axes[-1].set_xlabel("Time $t$")
    axes[-1].set_xlim(t[0], t[-1])
    style.save(fig, f"{OUTPUT}/{name}_forces")


# ---------------------------------------------------------------------------------------------------------------------
# CSF in the spinal canal
# ---------------------------------------------------------------------------------------------------------------------

def axial_section(grid):
    # The cut through the axis of the annulus, with z along the figure and x up
    section = grid.slice(normal="y", origin=(0, 1e-9 * grid.length, 0))
    section.points = section.points[:, [2, 0, 1]]
    section.point_data["Velocity"] = section.point_data["Velocity"][:, [2, 0, 1]]
    return section


def label_section(fig):
    turned = {"$x$": "$z$", "$y$": "$x$"} # render_2d labels the axes x and y; here they are z and x
    for ax in fig.axes:
        ax.set_xlabel(turned.get(ax.get_xlabel(), ax.get_xlabel()))
        ax.set_ylabel(turned.get(ax.get_ylabel(), ax.get_ylabel()))
        if ax.images: # The panels (the colour bar has no image)
            # The cord is not part of the mesh, so the render leaves it empty; draw it like the cylinder in the DFG figures
            ax.axhspan(-AnnulusCase.Ri, AnnulusCase.Ri, color=style.GEOMETRY, zorder=0, linewidth=0)
            ax.text(np.mean(ax.get_xlim()), 0, "spinal cord", ha="center", va="center", fontsize="small",
                    color=style.OUTLINE)


def annulus(backflow=1.0):
    case = AnnulusCase()
    name = with_backflow("annulus", backflow)
    snapshots = simulate(name, case, TimeParameters(t0=0.0, dt=case.period / 160, T=case.period), every=20,
                         stabilization=StabilizationParameters(backflow=backflow), observers=[paraview(name, every=20)])

    # The axial section at three times during outflow through the open boundary, three during inflow through it
    times = case.period * np.array([1, 2, 3, 5, 6, 7]) / 8
    title = f"Oscillating flow in an annulus, backflow stabilization {backflow:g}"
    time_series_figure(snapshots, times, "Velocity", "speed", f"{title}: speed", f"{OUTPUT}/{name}_speed",
                       clim=(0, 1.5 * case.U_max), view=axial_section, decorate=label_section)
    time_series_figure(snapshots, times, "Pressure", "pressure", f"{title}: pressure", f"{OUTPUT}/{name}_pressure",
                       view=axial_section, decorate=label_section)

    # The views of the Ethier-Steinman flow (showcase_3d), at the peak of the inflow. There is no exact solution here.
    grid = fields_at(snapshots, case.period / 4)
    t = snapshots.time(case.period / 4)

    # Cut away the quarter facing the camera along the whole length, so the flow across the gap shows on two planes.
    # x = 0 and y = 0 lie on cell faces of the O-grid, so whole cells can be cut and the curved walls stay exact.
    b, pad = grid.bounds, 1e-6 * grid.length
    cut = (0, b[1] + pad, 0, b[3] + pad, b[4] - pad, b[5] + pad)
    # Arrows on three cross-sections, rings between the cord and the dura
    L = b[5] - b[4]
    rings = [pv.Disc(center=(0, 0, b[4] + f * L), inner=case.Ri, outer=case.Ro, normal=(0, 0, 1), r_res=5, c_res=24)
             for f in (0.2, 0.5, 0.8)]
    # The cord is not part of the mesh; draw it like the cylinder in the DFG figures. The faint bounding box keeps the
    # edges the axes are drawn along in the picture (for the cube of Ethier-Steinman they are part of the domain).
    cord = pv.Cylinder(center=(0, 0, b[4] + L / 2), direction=(0, 0, 1), radius=0.995 * case.Ri, height=L,
                       resolution=120)
    solids = [(cord, dict(color=style.GEOMETRY, ambient=0.5, diffuse=0.6, specular=0.0)),
              (grid.outline(), dict(color=style.GEOMETRY, line_width=1.0, lighting=False))]
    showcase_3d(grid, f"CSF flow in the spinal canal at peak inflow, $t = {t:.2f}$", name,
                points=rings[0].merge(rings[1:]), cut=cut, cells=True, solids=solids)


def womersley_annulus(Ri, Ro, nu, omega, n=1000):
    # Fully developed oscillating flow between two cylinders: the complex amplitude w(r) of the axial velocity for a
    # unit forcing, i omega w - nu (w'' + w'/r) = 1 with w(Ri) = w(Ro) = 0, so that -dp/dz / rho = Re(G e^{i omega t})
    # gives u_z = Re(G w e^{i omega t}). The exact w needs Bessel functions of complex argument (and scipy), so it is
    # solved with second order finite differences on n interior points instead. Returns the radii and w.
    s = np.linspace(Ri, Ro, n + 2)
    h, r = s[1] - s[0], s[1:-1]
    A = (np.diag(np.full(n, 2 * nu / h**2 + 1j * omega))
         + np.diag(-nu * (1 / h**2 + 1 / (2 * h * r[:-1])), 1)
         + np.diag(-nu * (1 / h**2 - 1 / (2 * h * r[1:])), -1))
    return s, np.concatenate(([0], np.linalg.solve(A, np.ones(n)), [0]))


def line_probe(msh, points):
    # A function that evaluates a function on msh at the points (n, 3), in serial
    tree = geometry.bb_tree(msh, msh.topology.dim)
    colliding = geometry.compute_colliding_cells(msh, geometry.compute_collisions_points(tree, points), points)
    cells = np.array([c[0] if len(c) else -1 for c in (colliding.links(i) for i in range(len(points)))], dtype=np.int32)
    if np.any(cells < 0):
        raise ValueError(f"Points outside the mesh: {points[cells < 0]}")
    return lambda f: f.eval(points, cells)


def of_period(k, n=8):
    # k/n of a period as a multiple of T, for labels: "0", "T/8", "T/4", "3T/8", ...
    f = Fraction(k, n)
    return "0" if f == 0 else f"{'1' if f.numerator == 1 else f.numerator}/{f.denominator}"


def annulus_profiles():
    # The axial velocity across the gap, from the cord to the dura, at mid-length and four phases of the third period
    # (the flow starts at rest, so the first period is not periodic yet). Compared with fully developed Womersley flow
    # with the same flow rate, and with quasi-steady (Poiseuille) flow, the profile for alpha -> 0. The phases of the
    # second half of the period give the same profiles with the opposite sign. A second figure shows the computed
    # profiles alone, at eight phases.
    case = AnnulusCase()
    T, nu = case.period, case.fluid_params.nu
    omega, Ri, Ro = 2 * np.pi / T, case.Ri, case.Ro
    alpha, delta = (Ro - Ri) * np.sqrt(omega / nu), np.sqrt(2 * nu / omega) # alpha = (D_h / 2) sqrt(omega / nu)
    snapshots = simulate("annulus_periodic", case, TimeParameters(t0=0.0, dt=T / 160, T=3 * T), every=20, start=T,
                         stabilization=StabilizationParameters(backflow=1.0))

    # A radial line at mid-length, between the radial planes of the O-grid, just inside both walls
    msh = snapshots.velocity(T).function_space.mesh
    r = np.linspace(Ri, Ro, 61)
    r[[0, -1]] += np.array([1, -1]) * 1e-6 * (Ro - Ri)
    theta, z = np.pi / 8, msh.geometry.x[:, 2].max() / 2
    probe = line_probe(msh, np.column_stack((r * np.cos(theta), r * np.sin(theta), np.full_like(r, z))))
    u_z = lambda t: probe(snapshots.velocity(t))[:, 2] / case.U_max

    # Womersley flow with the flow rate of the inflow, Q(t) = Q_max sin(omega t) = Re(-i Q_max e^{i omega t})
    s, w = womersley_annulus(Ri, Ro, nu, omega)
    flux = lambda f: np.trapezoid(f * 2 * np.pi * s, s)
    G = -1j * case.U_max * flux(case.profile(s)) / flux(w)
    w = np.interp(r, s, w.real) + 1j * np.interp(r, s, w.imag)
    womersley = lambda t: np.real(G * w * np.exp(1j * omega * t)) / case.U_max

    fig, axes = plt.subplots(2, 2, figsize=(style.TEXT_WIDTH, 0.62 * style.TEXT_WIDTH), sharex=True, sharey=True,
                             layout="constrained")
    fig.suptitle(f"Axial velocity across the annulus at $z = {1e3 * z:g}$ mm, third period",
                 x=0.01, ha="left")
    for k, ax in enumerate(axes.flat):
        t = snapshots.time(2 * T + k * T / 8)
        computed = u_z(t)
        print(f"  t = 2T + {of_period(k):4s}: |computed - Womersley| <= {np.abs(computed - womersley(t)).max():.3f} U_max,"
              f" change from the period before <= {np.abs(computed - u_z(t - T)).max():.3f} U_max")
        for a, b in ((Ri, Ri + delta), (Ro - delta, Ro)):
            ax.axvspan(1e3 * a, 1e3 * b, color=style.GRID, alpha=0.7, linewidth=0, zorder=0)
        ax.axhline(0, color=style.MUTED, linewidth=0.6)
        ax.plot(1e3 * r, np.sin(omega * t) * case.profile(r), color=style.MUTED, linestyle=":", linewidth=1.3)
        ax.plot(1e3 * r, womersley(t), color=style.PUBLISHED)
        ax.plot(1e3 * r, computed, color=style.SOLVER, linestyle=(0, (4, 2)))
        ax.set_title(f"$t = 2T + {of_period(k)}$" if k else "$t = 2T$")
    axes[0, 0].set_xlim(1e3 * Ri, 1e3 * Ro)
    fig.supxlabel("Radius $r$ (mm)", color=style.MUTED,
                  fontsize="medium")
    fig.supylabel("Axial velocity $u_z / U_{\\max}$", color=style.MUTED, fontsize="medium")
    handles = [plt.Line2D([], [], color=style.PUBLISHED), plt.Line2D([], [], color=style.SOLVER, linestyle=(0, (4, 2))),
               plt.Line2D([], [], color=style.MUTED, linestyle=":", linewidth=1.3),
               plt.Rectangle((0, 0), 1, 1, color=style.GRID, alpha=0.7, linewidth=0)]

    axes[0, 0].legend(handles, [f"Womersley, $\\alpha = {alpha:.0f}$", "fenicsx_ns", "Quasi-steady (Poiseuille)",
                                f"Stokes layer $\\delta = \\sqrt{{2\\nu/\\omega}}$ = {1e3 * delta:.2f} mm"],
                      loc="upper center")
    style.save(fig, f"{OUTPUT}/annulus_profiles")

    fig, ax = plt.subplots(figsize=(style.TEXT_WIDTH, 0.5 * style.TEXT_WIDTH), layout="constrained")
    fig.suptitle(f"Axial velocity across the annulus at $z = {1e3 * z:g}$ mm, third period",
                 x=0.01, ha="left")
    colours = plt.get_cmap("Blues")(np.linspace(0.5, 1.0, 4))
    ax.axhline(0, color=style.MUTED, linewidth=0.6)
    lines = [ax.plot(1e3 * r, u_z(snapshots.time(2 * T + k * T / 8)), color=colours[k % 4],
                     linestyle="-" if k < 4 else (0, (4, 2)), label=f"${of_period(k)}$")[0] for k in range(8)]
    ax.set_xlim(1e3 * Ri, 1e3 * Ro)
    ax.set_xlabel("Radius $r$ (mm)")
    ax.set_ylabel("Axial velocity $u_z / U_{\\max}$")

    order = [0, 4, 1, 5, 2, 6, 3, 7]
    ax.legend([lines[i] for i in order], [lines[i].get_label() for i in order], title="Progress in period", ncols=4,
              loc="upper right")
    style.save(fig, f"{OUTPUT}/annulus_profiles_fenicsx")


# ---------------------------------------------------------------------------------------------------------------------
# Meshes
# ---------------------------------------------------------------------------------------------------------------------

def meshes():
    # The mesh of every case, as used in the simulations above
    fluid = FluidParameters(nu=1.0, rho=1.0)

    # Taylor-Green: 32 x 32 squares, each split into two triangles
    msh, _ = TaylorGreenCase(N=32, fluid_params=fluid, U0=1.0, wave_number=2 * np.pi).create_mesh()
    render = fp.render_mesh_2d(fp.mesh_grid(msh), width=1200)
    fig = fp.field_figure([render], width=0.45 * style.TEXT_WIDTH,
                          suptitle="Taylor–Green mesh")
    style.save(fig, f"{OUTPUT}/taylor_green_mesh")

    # DFG channel (all of 2D-1, 2D-2, 2D-3 and the oscillating case): the whole channel and the cylinder close up
    msh, _ = DFGCylinderCase("2D-1").create_mesh()
    grid = fp.mesh_grid(msh)
    zoom = (0.05, 0.55, 0.0, 0.41)
    renders = [fp.render_mesh_2d(grid, width=2400), fp.render_mesh_2d(grid, bounds=zoom, width=1600)]
    fig = fp.field_figure(renders, share=False, titles=["Whole channel", "Around the cylinder"],
                          suptitle="DFG channel mesh")
    x0, x1, y0, y1 = zoom
    fig.axes[0].add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=style.PUBLISHED,
                                        linewidth=1.2))
    style.save(fig, f"{OUTPUT}/dfg_mesh")

    # Ethier-Steinman: 12 x 12 x 12 cubes, each split into six tetrahedra, with a corner cut away
    msh, _ = EthierSteinmanCase(N=12, fluid_params=fluid, a=np.pi / 4, d=np.pi / 2).create_mesh()
    grid = fp.mesh_grid(msh)
    render = fp.render_3d(fp.mesh_3d(grid) + fp.outline(grid), None, None, size=(1000, 900))
    fig = fp.field_figure([render], width=0.5 * style.TEXT_WIDTH,
                          suptitle="Ethier–Steinman mesh")
    style.save(fig, f"{OUTPUT}/ethier_steinman_mesh")

    # Annulus: the annulus between the cord (r = Ri) and the dura (r = Ro)
    msh, _ = AnnulusCase().create_mesh()
    grid = fp.mesh_grid(msh)
    render = fp.render_3d(fp.mesh_3d(grid) + fp.outline(grid), None, None, size=(1000, 900))
    fig = fp.field_figure([render], width=0.5 * style.TEXT_WIDTH,
                          suptitle="Annulus mesh")
    style.save(fig, f"{OUTPUT}/annulus_mesh")


CASES = {"taylor-green": taylor_green, "ethier-steinman": ethier_steinman,
         "dfg-2D-1": lambda: dfg("2D-1"), "dfg-2D-2": lambda: dfg("2D-2"), "dfg-2D-3": lambda: dfg("2D-3"),
         "oscillating": oscillating, "annulus": annulus, "annulus-profiles": annulus_profiles, "meshes": meshes}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Make the report figures")
    parser.add_argument("cases", nargs="*", metavar="case", help=f"one of {', '.join(CASES)} (default: all)")
    parser.add_argument("--backflow", type=float, default=1.0, help="for oscillating and annulus (default: 1)")
    args = parser.parse_args()

    for name in args.cases or CASES:
        if name not in CASES:
            raise SystemExit(f"Unknown case {name!r}, expected one of {', '.join(CASES)}")
        print(f"{name} ...", flush=True)
        if name in ("oscillating", "annulus"):
            CASES[name](args.backflow)
        else:
            CASES[name]()
        plt.close("all")
