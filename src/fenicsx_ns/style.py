# fenicsx_ns/style.py
#
# One visual style for every figure in the project: line plots (matplotlib) and field renders (PyVista) share the
# colours, colour maps and fonts defined here. Call use() once at the top of a script or notebook.
#
# Field renders are made without any text by PyVista and placed in matplotlib figures, which add the titles and
# colour bars (see plotting.field_figure); that is what keeps 2D, 3D and line plots looking the same.

import matplotlib as mpl
import matplotlib.pyplot as plt

# Neutral colours
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"

# Series colours for line plots, in the order they are used. SOLVER and PUBLISHED keep one colour per source.
SOLVER, PUBLISHED = "#2a78d6", "#eb6834"
SERIES = [SOLVER, PUBLISHED, "#1a9e77", "#8c5cc7", "#c94f7c", "#7a7a75"]

# Colour map and colour bar label for each kind of field. Signed fields use a diverging map centred on zero.
FIELDS = {
    "speed":     {"cmap": "viridis", "label": "Speed $|\\mathbf{u}|$", "signed": False},
    "pressure":  {"cmap": "cividis", "label": "Pressure $p$", "signed": False},
    "signed pressure": {"cmap": "RdBu_r", "label": "Pressure $p$", "signed": True},
    "error":     {"cmap": "magma",   "label": "Error", "signed": False},
    "difference": {"cmap": "RdBu_r", "label": "Difference", "signed": True},
}

GEOMETRY = "#d9d7d0"     # Solid walls and obstacles (the cylinder) in field renders
OUTLINE = "#8a8984"      # Box and domain outlines in 3D renders
SURFACE_CELLS = "#eef1f5"  # Cells in mesh figures
EDGES = "#3d5a80"          # Cell edges in mesh figures
FONT = ["Arimo", "Liberation Sans", "Arial", "DejaVu Sans"]

TEXT_WIDTH = 5.77        # Inches; \textwidth of the report. Figures are made at the width they are printed at.
DPI = 300                # Resolution of the PNG files and of the field renders inside the PDFs


def use():
    # Apply the style to matplotlib and PyVista
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": FONT, "mathtext.fontset": "dejavusans",
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "figure.titlesize": 11,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "text.color": INK, "axes.titlecolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID,
        "axes.grid": True, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "axes.prop_cycle": mpl.cycler(color=SERIES), "axes.titlelocation": "left",
        "lines.linewidth": 1.8, "legend.frameon": False,
        "figure.dpi": 150, "savefig.dpi": DPI, "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
        "image.cmap": FIELDS["speed"]["cmap"],
    })

    import pyvista as pv
    theme = pv.themes.DocumentTheme()
    theme.background = SURFACE
    theme.font.color = INK
    theme.font.family = "arial"
    theme.cmap = FIELDS["speed"]["cmap"]
    theme.show_scalar_bar = False # Colour bars are drawn by matplotlib
    theme.smooth_shading = True
    theme.lighting = True
    pv.global_theme.load_theme(theme)


def field(kind):
    # The style of a kind of field, see FIELDS
    return FIELDS[kind]


def clim(kind, values, clim=None):
    # Colour limits for values of this kind: symmetric around zero for signed fields
    import numpy as np
    if clim is not None:
        return clim
    if FIELDS[kind]["signed"]:
        reach = float(np.nanmax(np.abs(values))) or 1.0
        return (-reach, reach)
    return (float(np.nanmin(values)), float(np.nanmax(values)))


def save(fig, path):
    # Save a figure as PNG (for viewing) and PDF (for the report) next to each other. path has no extension.
    import os
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}")
