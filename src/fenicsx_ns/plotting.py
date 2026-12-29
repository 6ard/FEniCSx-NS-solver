# fenics_ns/plotting.py
#
# Field visualization in three layers, so every case (2D or 3D, box, channel or annulus) is drawn the same way:
#   1. Data:    to_grid() puts dolfinx functions on one PyVista grid.
#   2. Render:  render_2d() and render_3d() draw a field with PyVista and return a picture without any text.
#               The 3D layers (cutaway, slices, glyphs, outline) work on any mesh, since they resample the
#               field on planes and boxes and mask out the points outside the domain.
#   3. Figure:  field_figure() places the pictures in a matplotlib figure with titles and colour bars from style.py.
# The interactive helpers at the end (plot_field, plot_vector, ...) open a PyVista window, as before.

import os

import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt
import ufl
from dolfinx import plot, fem
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from vtkmodules.vtkRenderingCore import vtkCoordinate, vtkMapper

from fenicsx_ns import style


# ---------------------------------------------------------------------------------------------------------------------
# 1. Data
# ---------------------------------------------------------------------------------------------------------------------

def _num_components(f):
    return int(np.prod(f.ufl_shape)) if f.ufl_shape else 1


def _degree(f):
    return f.function_space.ufl_element().embedded_superdegree


def _as_linear(f):
    shape = f.ufl_shape
    element = ("Lagrange", 1, shape) if shape else ("Lagrange", 1)
    f1 = fem.Function(fem.functionspace(f.function_space.mesh, element))
    f1.interpolate(f)
    return f1


def _put(grid, name, values, n_comp):
    if n_comp == 1:
        grid.point_data[name] = values[:, 0]
    else:
        vectors = np.zeros((grid.n_points, 3))
        vectors[:, :n_comp] = values
        grid.point_data[name] = vectors
        grid.point_data[f"|{name}|"] = np.linalg.norm(vectors, axis=1)


def to_grid(*functions, degree=None):
    # One grid with every function as point data, on the continuous Lagrange space of the given degree (default:
    # the highest degree among the functions and the mesh geometry, at most 2). The functions must share a mesh.
    # A vector function "Velocity" gives the arrays "Velocity" and "|Velocity|".
    msh = functions[0].function_space.mesh
    degree = degree or min(2, max([msh.geometry.cmap.degree] + [_degree(f) for f in functions]))
    grid, spaces = None, {}

    for f in functions:
        shape = f.ufl_shape
        if shape not in spaces:
            spaces[shape] = fem.functionspace(msh, ("Lagrange", degree, shape) if shape else ("Lagrange", degree))
        target = fem.Function(spaces[shape])
        target.interpolate(f)
        if grid is None:
            grid = pv.UnstructuredGrid(*plot.vtk_mesh(spaces[shape]))
        n_comp = _num_components(f)
        _put(grid, f.name, target.x.array.real.reshape(-1, n_comp), n_comp)

    return grid


def to_pyvista(f):
    # The function on a P1 grid; vectors also get a "magnitude" array. Kept for the interactive helpers below.
    f1 = _as_linear(f)
    grid = pv.UnstructuredGrid(*plot.vtk_mesh(f1.function_space))
    n_comp = _num_components(f1)
    values = f1.x.array.real.reshape(-1, n_comp)
    _put(grid, f.name, values, n_comp)
    if n_comp > 1:
        grid.point_data["magnitude"] = grid.point_data.pop(f"|{f.name}|")
    return grid


def difference(a, b, name="Difference"):
    # a - b for two functions in the same space
    d = fem.Function(a.function_space, name=name)
    d.x.array[:] = a.x.array - b.x.array
    return d


# ---------------------------------------------------------------------------------------------------------------------
# 2. Render
# ---------------------------------------------------------------------------------------------------------------------

class Render:
    # A picture of a field without text: image (RGBA array), the colour map and limits it was drawn with, and for 2D
    # renders the extent (xmin, xmax, ymin, ymax) it covers, so it can be shown on physical axes. flow holds the
    # sampled velocity (x, y, u, v) when show() should draw streamlines over the picture. axes3d holds the x, y and z
    # axes of a 3D render, projected into the picture (see _project_axes), for show() to draw in matplotlib.
    def __init__(self, image, kind, clim, extent=None, flow=None, density=1.0, axes3d=None):
        self.image, self.kind, self.clim, self.extent = image, kind, clim, extent
        self.flow, self.density, self.axes3d = flow, density, axes3d


def _plotter(size):
    return pv.Plotter(off_screen=True, window_size=[int(size[0]), int(size[1])])


def _crop(image, pad=4):
    # Remove the empty (transparent) margin around a 3D render; also returns the (row, column) of the cut-off corner
    alpha = image[..., 3] > 0
    rows, cols = np.flatnonzero(alpha.any(axis=1)), np.flatnonzero(alpha.any(axis=0))
    if rows.size == 0:
        return image, (0, 0)
    r0, r1 = max(rows[0] - pad, 0), min(rows[-1] + pad + 1, image.shape[0])
    c0, c1 = max(cols[0] - pad, 0), min(cols[-1] + pad + 1, image.shape[1])
    return image[r0:r1, c0:c1], (r0, c0)


def _scalars(grid, name):
    # The array to colour by: name itself, or |name| for a vector
    return name if grid.point_data[name].ndim == 1 else f"|{name}|"


def render_2d(grid, name, kind, *, clim=None, width=1600, streamlines=None, density=1.0, contours=None,
              boundary=True):
    # The field name of a 2D grid, seen from above with parallel projection, covering exactly the bounds of the grid.
    #   streamlines: name of a vector array (e.g. "Velocity") to draw streamlines of; density as in plt.streamplot
    #   contours:    number of contour lines of the field, or None
    #   boundary:    draw the domain boundary (walls, obstacles) as a thin line
    style_ = style.field(kind)
    scalars = _scalars(grid, name)
    clim = style.clim(kind, grid.point_data[scalars], clim)

    xmin, xmax, ymin, ymax = grid.bounds[:4]
    height = int(round(width * (ymax - ymin) / (xmax - xmin)))
    surface = grid.extract_surface(nonlinear_subdivision=3, algorithm="dataset_surface")

    p = _plotter((width, height))
    p.add_mesh(surface, scalars=scalars, cmap=style_["cmap"], clim=clim, lighting=False, show_scalar_bar=False)
    if contours:
        lines = surface.contour(np.linspace(*clim, contours + 2)[1:-1], scalars=scalars)
        if lines.n_points:
            p.add_mesh(lines, color="white", opacity=0.55, line_width=1.2, lighting=False)
    if boundary:
        edges = surface.extract_feature_edges(boundary_edges=True, feature_edges=False, manifold_edges=False,
                                              non_manifold_edges=False)
        p.add_mesh(edges, color=style.MUTED, line_width=1.5, lighting=False)

    p.view_xy()
    p.enable_parallel_projection()
    p.camera.focal_point = ((xmin + xmax) / 2, (ymin + ymax) / 2, 0)
    p.camera.position = ((xmin + xmax) / 2, (ymin + ymax) / 2, 1)
    p.camera.parallel_scale = (ymax - ymin) / 2
    image = p.screenshot(transparent_background=True, return_img=True)
    p.close()
    flow = sample_2d(grid, streamlines) if streamlines else None
    return Render(image, kind, clim, extent=(xmin, xmax, ymin, ymax), flow=flow, density=density)


def sample_2d(grid, vectors="Velocity", n=300):
    # The vector field on a regular grid of n points along the longer side: (x, y, u, v), masked outside the mesh
    xmin, xmax, ymin, ymax = grid.bounds[:4]
    scale = n / max(xmax - xmin, ymax - ymin)
    nx, ny = max(int((xmax - xmin) * scale), 2), max(int((ymax - ymin) * scale), 2)
    image = pv.ImageData(dimensions=(nx, ny, 1), spacing=((xmax - xmin) / (nx - 1), (ymax - ymin) / (ny - 1), 1),
                         origin=(xmin, ymin, 0)).sample(grid)
    inside = image["vtkValidPointMask"].reshape(ny, nx) > 0
    values = image[vectors].reshape(ny, nx, 3)
    u = np.ma.masked_where(~inside, values[..., 0])
    v = np.ma.masked_where(~inside, values[..., 1])
    return np.linspace(xmin, xmax, nx), np.linspace(ymin, ymax, ny), u, v


# --- 3D layers: each takes the grid of to_grid() and returns a list of (mesh, add_mesh options) --------------------

def _box(grid, resolution):
    # A box image around the grid with the field resampled on it; points outside the mesh have vtkValidPointMask 0
    xmin, xmax, ymin, ymax, zmin, zmax = grid.bounds
    # Points exactly on the boundary are sometimes not found in any cell, which leaves holes along
    # the walls; so the box is pulled in by a tiny margin
    margin = 1e-4 * grid.length
    lower = np.array([xmin, ymin, zmin]) + margin
    lengths = np.array([xmax - xmin, ymax - ymin, zmax - zmin]) - 2 * margin
    spacing = lengths.max() / (resolution - 1)
    dims = np.maximum(np.ceil(lengths / spacing).astype(int) + 1, 2)
    image = pv.ImageData(dimensions=dims, spacing=lengths / (dims - 1), origin=lower)
    return image.sample(grid)


def _inside(dataset):
    # The part of a resampled dataset that lies in the mesh
    if "vtkValidPointMask" not in dataset.point_data:
        return dataset
    return dataset.threshold(0.5, scalars="vtkValidPointMask", all_scalars=True)


SURFACE_LOOK = dict(smooth_shading=True, ambient=0.25, diffuse=0.75, specular=0.3, specular_power=20)


def _remove_cells(grid, cut):
    # The grid without the whole cells whose centres lie in the box cut = (xmin, xmax, ymin, ymax, zmin, zmax)
    centres = grid.cell_centers().points
    lower, upper = np.array(cut[::2]), np.array(cut[1::2])
    removed = np.all((centres > lower) & (centres < upper), axis=1)
    return grid.extract_cells(np.flatnonzero(~removed))


def cutaway(grid, name, kind, *, cut=None, clim=None, resolution=100, cells=False):
    # The field on the surface of the domain with a box cut out of it, so the inside can be seen.
    # cut: (xmin, xmax, ymin, ymax, zmin, zmax) of the part to remove; default: the octant facing the "iso" camera.
    # cells=False resamples the field on a box of voxels, which gives clean cuts anywhere but stair-stepped curved
    # walls. cells=True removes whole cells instead, which keeps the curved walls (and their values) exact; the cut is
    # clean only where its planes lie on cell faces (e.g. x = 0 and y = 0 in the O-grid of the annulus).
    scalars = _scalars(grid, name)
    style_ = style.field(kind)
    clim = style.clim(kind, grid.point_data[scalars], clim)
    if cut is None:
        (cx, cy, cz), b = grid.center, grid.bounds
        pad = 1e-6 * grid.length
        cut = (cx, b[1] + pad, cy, b[3] + pad, cz, b[5] + pad)
    if cells:
        surface = _remove_cells(grid, cut).extract_surface(nonlinear_subdivision=2, algorithm="dataset_surface")
    else:
        solid = _inside(_box(grid, resolution)).clip_box(cut, invert=True)
        surface = solid.extract_surface(algorithm="dataset_surface")
    # No lighting, so the colours match the colour bar; thin lines along the edges tell the faces of the cut apart
    edges = surface.extract_feature_edges(feature_angle=40)
    return [(surface, dict(scalars=scalars, cmap=style_["cmap"], clim=clim, lighting=False)),
            (edges, dict(color=style.OUTLINE, line_width=1.5, lighting=False))], clim


def slices(grid, name, kind, *, normals=("x", "y", "z"), origins=None, clim=None, resolution=200):
    # Planes through the domain coloured by the field. origins: one point per normal (default: the centre).
    # Use for cross-sections, e.g. normals=("z",) * 3 and three origins along the axis of a pipe or annulus.
    scalars = _scalars(grid, name)
    style_ = style.field(kind)
    clim = style.clim(kind, grid.point_data[scalars], clim)
    centre = np.array(grid.center)
    origins = origins or [centre] * len(normals)
    xmin, xmax, ymin, ymax, zmin, zmax = grid.bounds
    size = 1.05 * max(xmax - xmin, ymax - ymin, zmax - zmin)

    layers = []
    for normal, origin in zip(normals, origins):
        direction = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}.get(normal, normal)
        plane = pv.Plane(center=origin, direction=direction, i_size=size, j_size=size,
                         i_resolution=resolution, j_resolution=resolution).sample(grid)
        plane = _inside(plane).extract_surface(algorithm="dataset_surface")
        layers.append((plane, dict(scalars=scalars, cmap=style_["cmap"], clim=clim, lighting=False)))
    return layers, clim


def glyphs(grid, vectors="Velocity", kind="speed", *, points=None, n=6, spacing=None, clim=None, scale=1.3):
    # Arrows along a vector field, coloured and scaled by its magnitude; the longest is scale times the spacing.
    # points: a PyVista dataset where the arrows go (e.g. a plane, or a disc in an annulus);
    #         default: a regular lattice of about n points along the longest side, inside the mesh.
    # spacing: the distance between neighbouring arrows, which sets their length (estimated if not given).
    style_ = style.field(kind)
    if points is None:
        points = _inside(_box(grid, n + 2))
        b = np.reshape(grid.bounds, (3, 2))
        spacing = np.ptp(b, axis=1).max() / (n + 1)
        interior = np.all((points.points > b[:, 0] + 0.4 * spacing) & (points.points < b[:, 1] - 0.4 * spacing), axis=1)
        points = pv.PolyData(points.points[interior]).sample(grid) # Off the walls, where arrows would stick out
    else:
        points = _inside(points.sample(grid))
        spacing = spacing or points.length / np.sqrt(max(points.n_points, 1)) # Right for points on a surface

    values = points.point_data[vectors]
    magnitude = np.linalg.norm(values, axis=1)
    clim = style.clim(kind, magnitude, clim)
    cloud = pv.PolyData(points.points)
    cloud.point_data[vectors] = values
    cloud.point_data[f"|{vectors}|"] = magnitude
    arrow = pv.Arrow(tip_length=0.3, tip_radius=0.12, shaft_radius=0.045, tip_resolution=24, shaft_resolution=24)
    arrows = cloud.glyph(orient=vectors, scale=f"|{vectors}|", factor=scale * spacing / max(magnitude.max(), 1e-12),
                         geom=arrow)
    # No lighting, so the arrows keep the colours of the colour bar
    return [(arrows, dict(scalars=f"|{vectors}|", cmap=style_["cmap"], clim=clim, lighting=False))], clim


def outline(grid, *, walls=False, opacity=0.12):
    # The edges of the domain (feature edges of its boundary), and optionally its walls as a faint surface
    surface = grid.extract_surface(nonlinear_subdivision=2, algorithm="dataset_surface")
    layers = [(surface.extract_feature_edges(feature_angle=40), dict(color=style.OUTLINE, line_width=1.5,
                                                                      lighting=False))]
    if walls:
        layers.append((surface, dict(color=style.GEOMETRY, opacity=opacity, lighting=True)))
    return layers


def render_3d(layers, kind, clim, *, size=(1400, 1200), camera="iso", zoom=1.0, axes=True, ticks=4, unit=None):
    # Draw a list of layers (from cutaway, slices, glyphs, outline) and return the picture.
    # camera: "iso" (from the +x, +y, +z side, turned a little off the diagonal, where a cut-away corner would look
    #         like a solid one), "xy", "xz", "yz" or a PyVista camera position [(position), (focal point), (view up)]
    # axes: label the x, y and z axes along edges of the bounding box, like the axes of the 2D renders, with about
    #       ticks ticks each (fewer for small panels) and the unit of length in their names
    # Lines drawn on surfaces (cell edges in mesh_3d, the outline) would flicker in and out of the faces they lie on;
    # pushing polygons slightly back keeps them in front
    vtkMapper.SetResolveCoincidentTopologyToPolygonOffset()
    vtkMapper.SetResolveCoincidentTopologyPolygonOffsetParameters(4.0, 8.0) # Enough for faces seen at a slant
    p = _plotter(size)
    for mesh, options in layers:
        p.add_mesh(mesh, show_scalar_bar=False, **options)
    if camera == "iso":
        p.view_isometric()
        p.camera.Azimuth(-18)
        p.camera.Elevation(-6)
    elif isinstance(camera, str):
        {"xy": p.view_xy, "xz": p.view_xz, "yz": p.view_yz}[camera]()
    else:
        p.camera_position = camera
    p.camera.zoom(zoom)
    p.enable_anti_aliasing("ssaa")
    full = p.screenshot(transparent_background=True, return_img=True)
    image, corner = _crop(full)
    axes3d = None
    if axes:
        bounds = pv.MultiBlock([mesh for mesh, _ in layers]).bounds
        axes3d = _project_axes(p, bounds, scale=full.shape[1] / p.window_size[0], corner=corner, nbins=ticks)
        for axis in axes3d:
            axis["name"] = f"${axis['name']}$" + (f" ({unit})" if unit else "")
    p.close()
    return Render(image, kind, clim, axes3d=axes3d)


def _project_axes(p, bounds, *, scale, corner, nbins=4):
    # Ticks along three edges of the bounding box, as positions in the picture: x and y along the bottom edges nearest
    # the camera, z along the vertical edge furthest left. Each axis gets the picture direction pointing away from the
    # box, along which show() puts its tick labels.
    from matplotlib.ticker import MaxNLocator
    coordinate = vtkCoordinate()
    coordinate.SetCoordinateSystemToWorld()
    height = p.window_size[1]

    def to_picture(point):
        coordinate.SetValue(*point)
        x, y = coordinate.GetComputedDoubleDisplayValue(p.renderer)
        return np.array([x * scale - corner[1], (height - y) * scale - corner[0]]) # (column, row)

    lo, hi = np.array(bounds[::2]), np.array(bounds[1::2])
    centre = to_picture((lo + hi) / 2)
    axes, placed = [], [] # Tick positions already labelled: where two axes meet at a corner, only one gets the label
    near = 0.03 * max(p.window_size) * scale
    for axis in range(3):
        others = [i for i in range(3) if i != axis]
        edges = []
        for a in (lo[others[0]], hi[others[0]]):
            for b in (lo[others[1]], hi[others[1]]):
                start, end = lo.copy(), lo.copy()
                start[others], end[others] = (a, b), (a, b)
                end[axis] = hi[axis]
                edges.append((start, end))
        middle = lambda edge: (to_picture(edge[0]) + to_picture(edge[1])) / 2
        if axis < 2:  # The lowest edge in the picture
            start, end = max(edges, key=lambda edge: middle(edge)[1])
        else:         # The leftmost edge
            start, end = min(edges, key=lambda edge: middle(edge)[0])
        outward = middle((start, end)) - centre
        outward /= np.linalg.norm(outward) or 1.0
        values = [v for v in MaxNLocator(nbins=nbins, steps=[1, 2, 2.5, 5, 10]).tick_values(lo[axis], hi[axis])
                  if lo[axis] - 1e-9 <= v <= hi[axis] + 1e-9]
        ticks = []
        for v in values:
            point = start.copy()
            point[axis] = v
            position = to_picture(point)
            if any(np.linalg.norm(position - q) < near for q in placed):
                continue
            placed.append(position)
            ticks.append((*position, f"{v:g}".replace("-", "\u2212"))) # The minus sign of the 2D axes
        axes.append({"name": "xyz"[axis], "ticks": ticks, "middle": middle((start, end)), "outward": outward})
    return axes


# --- Meshes -----------------------------------------------------------------------------------------------------------

def mesh_grid(msh):
    # The mesh itself as a PyVista grid, with its geometry (curved cells for a second order mesh like the DFG channel)
    return pv.UnstructuredGrid(*plot.vtk_mesh(msh))


def mesh_info(msh, V=None, Q=None):
    # A short description: number of cells and vertices, and of velocity and pressure dofs if the spaces are given
    tdim = msh.topology.dim
    msh.topology.create_entities(0)
    number = lambda n: f"{n:,}".replace(",", "\u2009") # Thin space as the thousands separator
    text = f"{number(msh.topology.index_map(tdim).size_global)} cells, {number(msh.topology.index_map(0).size_global)} vertices"
    if V is not None and Q is not None:
        dofs = lambda S: S.dofmap.index_map.size_global * S.dofmap.index_map_bs
        text += f", {number(dofs(V) + dofs(Q))} dofs"
    return text


def render_mesh_2d(grid, *, bounds=None, width=1600, line_width=None):
    # A 2D mesh seen from above: light cells with dark edges, covering bounds = (xmin, xmax, ymin, ymax)
    # (default: the whole mesh; a smaller box zooms in). Edges of curved cells follow the curve.
    xmin, xmax, ymin, ymax = bounds or grid.bounds[:4]
    height = int(round(width * (ymax - ymin) / (xmax - xmin)))
    surface = grid.extract_surface(nonlinear_subdivision=3, algorithm="dataset_surface")
    line_width = line_width or max(0.6, 1.4 * width / 1600)

    p = _plotter((width, height))
    p.add_mesh(surface, color=style.SURFACE_CELLS, lighting=False)
    p.add_mesh(grid.extract_all_edges(), color=style.EDGES, line_width=line_width, lighting=False)
    p.add_mesh(surface.extract_feature_edges(boundary_edges=True, feature_edges=False, manifold_edges=False,
                                             non_manifold_edges=False), color=style.INK, line_width=2 * line_width,
               lighting=False)
    p.view_xy()
    p.enable_parallel_projection()
    p.camera.focal_point = ((xmin + xmax) / 2, (ymin + ymax) / 2, 0)
    p.camera.position = ((xmin + xmax) / 2, (ymin + ymax) / 2, 1)
    p.camera.parallel_scale = (ymax - ymin) / 2
    image = p.screenshot(transparent_background=True, return_img=True)
    p.close()
    return Render(image, None, None, extent=(xmin, xmax, ymin, ymax))


def mesh_3d(grid, *, cut="auto"):
    # The cells of a 3D mesh with their edges, with whole cells removed in the cut box so the inside can be seen
    # (cut as in cutaway(); "auto" is the octant facing the "iso" camera, None keeps the whole mesh)
    if cut == "auto":
        (cx, cy, cz), b = grid.center, grid.bounds
        pad = 1e-6 * grid.length
        cut = (cx, b[1] + pad, cy, b[3] + pad, cz, b[5] + pad)
    solid = grid if cut is None else _remove_cells(grid, cut)
    # The faces are subdivided for curved cells, so the edges come from the unsubdivided cell faces: only real cell edges
    surface = solid.extract_surface(nonlinear_subdivision=2, algorithm="dataset_surface")
    edges = solid.extract_surface(nonlinear_subdivision=0, algorithm="dataset_surface").extract_all_edges()
    return [(surface, dict(color=style.SURFACE_CELLS, smooth_shading=False, ambient=0.6, diffuse=0.45, specular=0.0)),
            (edges, dict(color=style.EDGES, line_width=1.2, lighting=False))]


# ---------------------------------------------------------------------------------------------------------------------
# 3. Figure
# ---------------------------------------------------------------------------------------------------------------------

def colorbar(fig, axes, kind, clim, *, label=None, orientation="vertical", **kwargs):
    style_ = style.field(kind)
    mappable = ScalarMappable(norm=Normalize(*clim), cmap=style_["cmap"])
    bar = fig.colorbar(mappable, ax=axes, orientation=orientation, label=label or style_["label"],
                       fraction=0.04, pad=0.04, aspect=30, **kwargs)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2, color=style.MUTED)
    bar.formatter.set_powerlimits((-2, 3)) # 0.0005 is shown as 5 with x10^-4 above the bar
    bar.formatter.set_useMathText(True)
    return bar


def show(ax, render, *, title=None, axes=None):
    # Put a render on a matplotlib axis. 2D renders get physical x and y axes (axes=False hides them).
    ax.imshow(render.image, extent=render.extent, interpolation="lanczos")
    ax.grid(False)
    if render.flow is not None:
        x, y, u, v = render.flow
        # streamplot spaces lines on a square grid of the axes; scale it so the spacing is the same in x and y
        aspect = np.sqrt((x[-1] - x[0]) / (y[-1] - y[0]))
        ax.streamplot(x, y, u, v, color="white", linewidth=0.6, arrowsize=0.6, broken_streamlines=True,
                      density=(render.density * aspect, render.density / aspect))
        ax.set_xlim(render.extent[:2])
        ax.set_ylim(render.extent[2:])
    if title:
        ax.set_title(title)
    if render.axes3d is not None and axes is not False:
        _draw_axes3d(ax, render.axes3d)
    if render.extent is None or axes is False:
        ax.set_axis_off()
    else:
        ax.set_xlabel("$x$")
        ax.set_ylabel("$y$")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=2)
    return ax


def _draw_axes3d(ax, axes3d, *, tick=3, gap=4, label_gap=22):
    # The projected axes of a 3D render (Render.axes3d) as tick marks, tick labels and axis names, styled like the
    # matplotlib axes of the 2D renders. Offsets are in points, so they look the same at any figure size.
    size = plt.rcParams["xtick.labelsize"]
    for axis in axes3d:
        dx, dy = axis["outward"][0], -axis["outward"][1] # Picture rows grow downwards, points upwards
        ha = "left" if dx > 0.3 else "right" if dx < -0.3 else "center"
        va = "bottom" if dy > 0.3 else "top" if dy < -0.3 else "center"
        for col, row, text in axis["ticks"]:
            ax.annotate("", xy=(col, row), xytext=(tick * dx, tick * dy), textcoords="offset points",
                        arrowprops=dict(arrowstyle="-", color=style.MUTED, lw=0.8, shrinkA=0, shrinkB=0))
            ax.annotate(text, xy=(col, row), xytext=((tick + gap) * dx, (tick + gap) * dy), textcoords="offset points",
                        ha=ha, va=va, fontsize=size, color=style.MUTED)
        away = label_gap if "(" not in axis["name"] else label_gap + 8 # Room for the unit
        ax.annotate(axis["name"], xy=axis["middle"], xytext=(away * dx, away * dy),
                    textcoords="offset points", ha=ha, va=va, fontsize=plt.rcParams["axes.labelsize"],
                    color=style.MUTED)


def field_figure(renders, *, ncols=1, titles=None, suptitle=None, width=style.TEXT_WIDTH, shared_colorbar=True,
                 colorbar_label=None, axes=None, panel_aspect=None, share=True):
    # A figure of renders in a grid of ncols columns. With shared_colorbar the renders must have the same kind and
    # colour limits (pass the same clim to the render calls) and get one colour bar; otherwise each gets its own.
    # share=False gives every 2D panel its own axes (e.g. for a zoomed-in panel).
    renders = list(renders)
    nrows = int(np.ceil(len(renders) / ncols))
    first = renders[0].image
    aspect = panel_aspect or first.shape[0] / first.shape[1]
    extra = 0.25 if renders[0].extent is not None and axes is not False else 0.05
    height = sum(width / ncols * a + extra for a in [aspect] * nrows) + (0.35 if suptitle else 0.1)

    # Each row as tall as its tallest picture needs, for panels of different shapes (e.g. a zoomed-in panel)
    aspects = [r.image.shape[0] / r.image.shape[1] for r in renders]
    ratios = [max(aspects[i:i + ncols]) for i in range(0, len(renders), ncols)]
    fig, grid = plt.subplots(nrows, ncols, figsize=(width, height), layout="constrained", squeeze=False,
                             gridspec_kw={"height_ratios": ratios},
                             sharex=share and renders[0].extent is not None, sharey=share and renders[0].extent is not None)
    if suptitle:
        fig.suptitle(suptitle, x=0.01, ha="left")
    flat = grid.ravel()
    for i, (ax, render) in enumerate(zip(flat, renders)):
        show(ax, render, title=titles[i] if titles else None, axes=axes)
        if render.extent is not None and axes is not False and share:
            if i % ncols:
                ax.set_ylabel("")
            if i < len(renders) - ncols:
                ax.set_xlabel("")
        if not shared_colorbar and render.kind is not None:
            colorbar(fig, ax, render.kind, render.clim, label=colorbar_label)
    for ax in flat[len(renders):]:
        ax.set_visible(False)
    if shared_colorbar and renders[0].kind is not None:
        colorbar(fig, flat[:len(renders)].tolist(), renders[0].kind, renders[0].clim, label=colorbar_label)
    _fit_height(fig, flat[:len(renders)])
    return fig


def _fit_height(fig, axes, iterations=12):
    # The pictures keep their aspect ratio, so constrained layout leaves empty space around them when the figure has
    # the wrong height. Find the height where they fill the width of their columns and nothing more (bisection).
    def spare_width():
        fig.canvas.draw()
        return max(ax.get_position(original=True).width - ax.get_position().width for ax in axes)

    width = fig.get_figwidth()
    low, high = 0.05 * width, 3.0 * width   # Too short: spare width; tall enough: none
    if spare_width() > 1e-3:
        low = fig.get_figheight()
    else:
        high = fig.get_figheight()
    for _ in range(iterations):
        middle = (low + high) / 2
        fig.set_figheight(middle)
        if spare_width() > 1e-3:
            low = middle
        else:
            high = middle
    fig.set_figheight(high)


# ---------------------------------------------------------------------------------------------------------------------
# Line plots
# ---------------------------------------------------------------------------------------------------------------------

def plot_error_norms(error_norms, norms):
    fig, ax = plt.subplots(layout="constrained")
    for norm in norms:
        ax.plot(error_norms.history["t"], error_norms.history[norm], label=norm)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Error")
    ax.set_yscale("log")
    ax.legend()
    return fig


NORM_LABELS = {"u_L2": "$\\|\\mathbf{u} - \\mathbf{u}_h\\|_{L^2}$", "u_H1": "$|\\mathbf{u} - \\mathbf{u}_h|_{H^1}$",
               "p_L2": "$\\|p - p_h\\|_{L^2}$"}


def plot_convergence(result, keys, expected=None, output_dir="convergence"):
    case, scheme = result.runs[0].case.__class__.__name__, result.runs[0].scheme.name
    symbol = {"h": "h", "dt": "\\Delta t"}.get(result.parameter, result.parameter)
    fig, ax = plt.subplots(figsize=(0.45 * style.TEXT_WIDTH, 3.2), layout="constrained")
    x = np.asarray(result.values)

    for key, marker in zip(keys, "os^Dv"):
        e = result.errors(key)
        (line,) = ax.loglog(x, e, f"{marker}-", markersize=4, label=NORM_LABELS.get(key, key))
        if expected is not None and key in expected:
            # The expected slope, drawn a little below the data so it stays visible when the rate matches exactly
            p = expected[key]
            ax.loglog(x, 0.5 * e[-1] * (x / x[-1]) ** p, "--", linewidth=1, color=line.get_color(),
                      label=f"$\\mathcal{{O}}({symbol})$" if p == 1 else f"$\\mathcal{{O}}({symbol}^{p})$")

    ax.set_xlabel(f"${symbol}$")
    ax.set_ylabel("Error")
    ax.grid(True, which="major")
    ax.grid(True, which="minor", alpha=0.4)
    if max(x) < 10 * min(x): # Too narrow for powers of ten, so label the values themselves
        ax.set_xticks(x, [f"{v:.4g}" for v in x])
    ax.xaxis.set_minor_formatter("")
    handles, labels = ax.get_legend_handles_labels()
    order = [*range(0, len(handles), 2), *range(1, len(handles), 2)] if expected else range(len(handles))
    fig.legend([handles[i] for i in order], [labels[i] for i in order], ncols=2, loc="outside lower center",
               columnspacing=1.0) # The errors to the left, the expected slopes to the right

    style.save(fig, f"{output_dir}/convergence_{result.parameter}_{case}_{scheme}")
    return fig


# ---------------------------------------------------------------------------------------------------------------------
# Interactive helpers (open a PyVista window)
# ---------------------------------------------------------------------------------------------------------------------

def plot_field(f, plotter=None, cmap=None, **mesh_kwargs):
    grid = to_pyvista(f)
    scalars = "magnitude" if _num_components(f) > 1 else f.name
    cmap = cmap or style.field("speed" if _num_components(f) > 1 else "pressure")["cmap"]
    plotter = plotter or pv.Plotter()
    mesh_kwargs.setdefault("show_scalar_bar", True)

    if f.function_space.mesh.geometry.dim == 3:
        plotter.add_mesh(grid.outline(), color=style.OUTLINE)
        plotter.add_mesh(grid.slice_orthogonal(), scalars=scalars, cmap=cmap, **mesh_kwargs)
    else:
        plotter.add_mesh(grid, scalars=scalars, cmap=cmap, **mesh_kwargs)
        plotter.view_xy()

    return plotter


def plot_vector(u, factor=0.1, stride=1, normal="z", plotter=None):
    grid = to_pyvista(u)
    if u.function_space.mesh.geometry.dim == 3:
        origin = np.array(grid.center)
        origin["xyz".index(normal)] += 1e-6 * grid.length
        grid = grid.slice(normal=normal, origin=origin)
        if grid.n_points == 0:
            raise ValueError(f"Slice with normal {normal!r} through {origin} is empty")

    points = pv.PolyData(grid.points[::stride])
    points.point_data[u.name] = grid.point_data[u.name][::stride]
    points.point_data["magnitude"] = grid.point_data["magnitude"][::stride]
    arrows = points.glyph(orient=u.name, scale="magnitude", factor=factor)

    plotter = plotter or pv.Plotter()
    plotter.add_mesh(grid, scalars="magnitude", cmap=style.field("speed")["cmap"], show_scalar_bar=True)
    plotter.add_mesh(arrows, color=style.INK)

    if u.function_space.mesh.geometry.dim == 2:
        plotter.view_xy()

    return plotter


def plot_comparison(numeric, exact, *, cmap=None):
    error = difference(numeric, exact, name="Error")
    plotter = pv.Plotter(shape=(1, 3))

    for col, (title, f) in enumerate([("Numeric", numeric), ("Exact", exact), ("Error", error)]):
        plotter.subplot(0, col)
        plot_field(f, plotter=plotter, cmap=cmap)
        plotter.add_text(title, font_size=10)

    plotter.link_views()
    return plotter
