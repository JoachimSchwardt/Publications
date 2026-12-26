#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Plotting defaults for papers and the thesis.

    import plotify as pp

    pp.setup("scrbook")                   # rcParams, fonts, default figure size
    fig, axis = pp.subplots()             # exactly one text width wide
    axis.plot(x, y)
    axis.set(xlabel="$N$", ylabel=r"$\tau$")
    pp.save(fig, "figures/timescales")    # figures/timescales.pdf

In LaTeX, always include the result with a plain \includegraphics{timescales}, without
'width' or 'scale'. The figure then has the correct size and its fonts match the text.

Axis labels are embedded between the tick labels each time the figure is drawn, so they
stay in place when zooming, resizing and saving. No extra call is needed.

Further helpers: make_norm, heatmap, grid_extent, colorbar, color_scale, errorbar,
panel_label, number_panels, hide_inner.

To import this file from anywhere, add its folder to PYTHONPATH (e.g. in ~/.bashrc):
    export PYTHONPATH="$PYTHONPATH:$HOME/Documents/Promotion/Publications"
"""

import math
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.transforms import ScaledTranslation

##############################################################################
# FIGURE SIZES
##############################################################################

PT_PER_INCH = 72.27             # TeX points (1in = 72.27pt, but 72bp in a PDF)
GOLDEN_RATIO = (5**0.5 - 1) / 2

# document : (width in pt, font size of the text in pt)
# All values were measured with a4paper, unless the class sets its own paper size.
# For two-column classes the plain name is a single column ('figure'), and the name with a
# star is the full page width ('figure*').
# For anything else, put \showthe\linewidth inside the figure environment, read the width
# from the log file, and use that number (in pt) instead of a name.
WIDTHS = {
    # KOMA-Script: the width depends on the font size, and on BCOR and DIV if they are set
    "scrbook" : (418.25555, 11),            # also scrreprt, scrartcl
    "scrbook-bcor10" : (398.33864, 11),     # BCOR=10mm
    "scrbook-10pt" : (373.44246, 10),
    "scrbook-12pt" : (448.13095, 12),
    "scrartcl" : (418.25555, 11),
    "scrartcl-10pt" : (373.44246, 10),
    "scrartcl-12pt" : (448.13095, 12),
    # standard classes
    "article" : (345.0, 10),
    "article-11pt" : (360.0, 11),
    "article-12pt" : (390.0, 12),
    # journals
    "revtex" : (246.0, 10),                 # APS (PRB, PRL, ...), twocolumn
    "revtex*" : (510.0, 10),
    "ieee" : (252.0, 10),
    "ieee*" : (516.0, 10),
    "llncs" : (347.12354, 10),              # Springer lecture notes
    # slides
    "beamer" : (307.28987, 11),             # 4:3
    "beamer-169" : (398.3386, 11),          # aspectratio=169
}

_document = "scrbook"                       # set by 'setup'


def figsize(width=None, fraction=1, aspect=GOLDEN_RATIO):
    """Return the figure size (width, height) in inches.

    width: a name in WIDTHS or a number in pt (default: the document given to 'setup')
    fraction: part of that width to use, e.g. 0.5 for two figures side by side
    aspect: height / width of the whole figure
    """
    if width is None:
        width = _document
    if isinstance(width, str):
        width = WIDTHS[width][0]
    inches = width * fraction / PT_PER_INCH
    return inches, inches * aspect


##############################################################################
# STYLE
##############################################################################

COLORS = {
    "classic" : ["blue", "#ff8000", "green", "darkred", "#00eeee",
                 "orangered", "purple", "#00ee00"],
    # Starts with the blue of the TU Dresden website (design of 2025). The other colors are
    # not official: they were chosen to go with it.
    "tud" : ["#00008c", "#e87b00", "#1b9e77", "#c2185b", "#4fb0e6",
             "#7b4fb5", "#8a6d3b", "#808080"],
}

STYLE = {
    "lines.linewidth" : 1.0,
    "lines.markersize" : 2,
    "lines.markeredgewidth" : 0,
    "xtick.direction" : "in",
    "ytick.direction" : "in",
    "legend.frameon" : False,
    "legend.numpoints" : 3,
    "legend.labelspacing" : 0.2,
    "legend.handletextpad" : 0.3,
    "figure.dpi" : 350,
    "savefig.dpi" : 500,
    "savefig.bbox" : None,                  # "tight" would change the figure size
    "font.family" : "serif",
    "font.serif" : "Computer Modern",
    "text.latex.preamble" : r"\usepackage{siunitx}",
}


def setup(document="scrbook", colors="classic", usetex=True):
    """Set the rcParams for a document in WIDTHS, or for a (width in pt, font size) pair.

    Text is \\small and legends are \\scriptsize, relative to the font size of the document.
    colors: a name in COLORS or a list of colors
    """
    global _document
    width, fontsize = WIDTHS[document] if isinstance(document, str) else document
    _document = document if isinstance(document, str) else width

    plt.rcParams.update(STYLE)
    plt.rcParams.update({
        "text.usetex" : usetex,
        "figure.figsize" : figsize(),
        "font.size" : fontsize - 1,
        "legend.fontsize" : {10 : 7, 11 : 8, 12 : 8}.get(fontsize, 0.7 * fontsize),
        "axes.prop_cycle" : mpl.cycler(color=COLORS[colors] if isinstance(colors, str) else colors),
    })
    if not usetex:
        plt.rcParams.update({"font.serif" : "cmr10", "mathtext.fontset" : "cm",
                             "axes.formatter.use_mathtext" : True})


##############################################################################
# EMBEDDED AXIS LABELS
##############################################################################

class EmbeddedLabels(ConstrainedLayoutEngine):
    """Constrained layout that also puts the axis labels between the tick labels.

    Matplotlib runs the layout engine of a figure at the start of each draw. The label
    positions are therefore always up to date, without timers or event callbacks.
    """
    def __init__(self, size, skip=(), **kwargs):
        super().__init__(compress=True, **kwargs)   # colorbars as high as the heatmaps
        self.size = size                    # intended size, see 'save'
        self.skip = skip

    def execute(self, fig):
        all_axes = list(dict.fromkeys(fig.axes + [ax for parent in fig.axes
                                                  for ax in parent.child_axes]))    # insets
        labels = [EmbeddedLabel(axis) for ax in all_axes
                  if ax.name == "rectilinear" and ax.get_visible() and ax not in self.skip
                  for axis in (ax.xaxis, ax.yaxis)
                  if axis not in self.skip and axis.get_label().get_text()]
        # the labels change the margins, which can change the ticks, and so the labels
        previous = None
        for step in range(8):
            for label in labels:
                label.place(keep_outside=(step > 3))
            super().execute(fig)
            positions = [ax.get_position().bounds for ax in fig.axes]
            if previous is not None and np.allclose(positions, previous, rtol=0, atol=1e-7):
                break
            previous = positions


class EmbeddedLabel:
    """Position of the label of one axis (XAxis or YAxis)"""
    PADDING = (2, 0)                        # minimal distance to the tick labels in pt for x, y
                                            # (text boxes already contain some vertical space)

    def __init__(self, axis):
        self.axis = axis
        self.dim = 0 if axis.axis_name == "x" else 1
        self.outside = False                # True if the label did not fit

    def tick_boxes(self):
        """Return the sorted extents of all visible tick labels next to the axis label"""
        first_side = self.axis.get_label_position() in ("bottom", "left")
        self.axis.get_ticklabels(which="both")      # updates the ticks
        low, high = sorted(self.axis.get_view_interval())
        tolerance = 1e-9 * (high - low)
        boxes = []
        for tick in self.axis.get_major_ticks() + self.axis.get_minor_ticks():
            text = tick.label1 if first_side else tick.label2
            if (tick.get_visible() and text.get_visible() and text.get_text()
                    and low - tolerance <= tick.get_loc() <= high + tolerance):
                boxes.append(text.get_window_extent())
        return sorted(boxes, key=lambda box: box.get_points()[0, self.dim])

    def find_gap(self, boxes, size, padding):
        """Return the center of the last gap between tick labels that has enough space.
        The space beyond the outer tick labels is only used if there is no such gap."""
        start, end = self.axis.axes.get_window_extent().get_points()[:, self.dim]
        low = [box.get_points()[0, self.dim] for box in boxes]
        high = [box.get_points()[1, self.dim] for box in boxes]
        gaps = list(zip(high[:-1], low[1:]))[::-1]
        gaps += [(high[-1], end), (start, low[0])] if boxes else [(start, end)]
        for left, right in gaps:
            if right - left >= size + 2 * padding:
                return (left + right) / 2
        return None

    def place(self, keep_outside=False):
        """Move the label to its gap, or outside of the tick labels if there is no space.
        keep_outside: do not move it back in, to avoid alternating between the two"""
        axis, dim = self.axis, self.dim
        label = axis.get_label()
        fig = axis.get_figure(root=True) if mpl.__version_info__ >= (3, 10) else axis.figure
        pt = fig.dpi / 72
        bounds = axis.axes.get_window_extent().get_points()
        first_side = axis.get_label_position() in ("bottom", "left")
        sign = -1 if first_side else 1
        edge = bounds[0 if first_side else 1, 1 - dim]
        boxes = self.tick_boxes()

        # distances from the axis to the near and the far side of the tick labels
        across = [sign * (box.get_points()[:, 1 - dim] - edge) for box in boxes]
        near = min((min(a) for a in across), default=axis.get_tick_padding() * pt)
        far = max((max(a) for a in across), default=near)

        label.set_rotation(0)
        extent = label.get_window_extent()
        center = None
        if not (self.outside and keep_outside):
            center = self.find_gap(boxes, (extent.width, extent.height)[dim], self.PADDING[dim] * pt)
            self.outside = center is None

        if self.outside:
            label.set_rotation(90 * dim)
            center = bounds[:, dim].mean()
            distance = far + axis.labelpad * pt
            align = ("top", "right") if first_side else ("bottom", "left")
        elif dim == 0:                      # aligned bottom edges: same baseline as the ticks
            bottom = min((max(a) for a in across), default=near + extent.height)
            if first_side and extent.height <= bottom - near + 0.5 * pt:
                distance = bottom
                align = ("bottom", None)
            else:                           # tall label (e.g. a fraction): grow outward
                distance = near
                align = ("top", None) if first_side else ("bottom", None)
        else:                               # centered on the tick labels, if they are wider
            distance = max((near + far - extent.width) / 2, near)
            align = (None, "right" if first_side else "left")

        if dim == 0:
            label.set(ha="center", va=align[0])
        else:
            label.set(va="center", ha=align[1], rotation_mode="default")

        # fraction of the axis along its direction, fixed distance (in pt) across
        fraction = (center - bounds[0, dim]) / (bounds[1, dim] - bounds[0, dim])
        offset = [0, 0]
        offset[1 - dim] = sign * distance / fig.dpi
        coords = [fraction, fraction]
        coords[1 - dim] = 0 if first_side else 1
        trans = axis.axes.transAxes + ScaledTranslation(*offset, fig.dpi_scale_trans)
        axis.set_label_coords(*coords, transform=trans)


def embed_labels(fig, skip=()):
    """Embed the axis labels of a figure that was not created with 'subplots'.
    skip: list of Axes, or of single axes like ax.yaxis, that keep their normal labels
    """
    fig.set_layout_engine(EmbeddedLabels(tuple(fig.get_size_inches()), skip))


##############################################################################
# HEATMAPS AND COLORS
##############################################################################

def make_norm(*arrays, log=False, vmin=None, vmax=None):
    """Norm for the common range of all arrays, e.g. to share it between several panels.
    Ignores NaN and infinite values, and also values <= 0 if 'log' is set."""
    if vmin is None or vmax is None:
        values = np.concatenate([np.ravel(array).astype(float) for array in arrays])
        values = values[np.isfinite(values) & ((values > 0) | (not log))]
        if values.size == 0:
            raise ValueError("No valid values to determine the range of the norm.")
        vmin = values.min() if vmin is None else vmin
        vmax = values.max() if vmax is None else vmax
    return (mpl.colors.LogNorm if log else mpl.colors.Normalize)(vmin, vmax)


def grid_extent(x, y):
    """Extent for 'heatmap', if x and y are the (evenly spaced) centers of the pixels"""
    extent = []
    for values in (x, y):
        steps = np.diff(values)
        if len(steps) == 0 or not np.allclose(steps, steps[0]):
            raise ValueError("A heatmap needs at least two, evenly spaced values per axis.")
        extent += [values[0] - steps[0] / 2, values[-1] + steps[0] / 2]
    return extent


def heatmap(axis, array, extent, norm=None, cmap="plasma_r", missing="white", zero="#eeeeee",
            **kwargs):
    """Show array[i, j] at (x_i, y_j) and return the image (for 'colorbar').

    extent: (left, right, bottom, top) edges of the outer pixels, see 'grid_extent'
    norm: see 'make_norm' (default: linear)
    missing: color of NaN values
    zero: color of values <= 0 if the norm is logarithmic (e.g. points that were never solved)
    kwargs are for imshow
    """
    array = np.asarray(array, dtype=float)
    norm = make_norm(array) if norm is None else norm
    kwargs = {"origin" : "lower", "extent" : extent, "interpolation" : "nearest", **kwargs}
    # draw both colors in one opaque image: edges to transparent pixels look dark in PDFs
    is_zero = (array <= 0) & isinstance(norm, mpl.colors.LogNorm)
    axis.imshow(is_zero.T, cmap=mpl.colors.ListedColormap([missing, zero]), vmin=0, vmax=1,
                **kwargs)
    cmap = plt.get_cmap(cmap).with_extremes(bad=(1, 1, 1, 0))
    return axis.imshow(array.T, norm=norm, cmap=cmap, **kwargs)


def color_scale(values, cmap="plasma_r", log=False, start=0.08, stop=1):
    """Colors for a family of lines with a parameter in 'values'. Use it like this:
        scale = color_scale(alphas)
        axis.plot(x, y, color=scale.to_rgba(alpha))
        colorbar(scale, axis, label="$\\alpha$")
    start, stop: part of the colormap to use (the default avoids very bright colors)
    """
    cmap = plt.get_cmap(cmap)
    cmap = mpl.colors.ListedColormap(cmap(np.linspace(start, stop, 256)))
    return mpl.cm.ScalarMappable(make_norm(values, log=log), cmap)


def colorbar(mappable, axis, fraction=0.1, aspect=15, **kwargs):
    """Add a colorbar next to an axis, or next to a list of axes that share it.
    mappable: result of 'heatmap' or 'color_scale'; kwargs are for fig.colorbar"""
    fig = np.ravel(axis)[0].figure
    return fig.colorbar(mappable, ax=axis, fraction=fraction, aspect=aspect, **kwargs)


##############################################################################
# LINES, PANELS AND TEXT
##############################################################################

def errorbar(axis, x, y, error, band=False, alpha=0.2, **kwargs):
    """Plot y with its error (same shapes as for yerr in plt.errorbar) as bars or as a band.
    kwargs are for the line; returns the line"""
    if not band:
        return axis.errorbar(x, y, yerr=error, **kwargs)[0]
    line, = axis.plot(x, y, **kwargs)
    low, high = np.broadcast_to(error, (2, len(y)))
    axis.fill_between(x, np.subtract(y, low), np.add(y, high), color=line.get_color(),
                      alpha=alpha, linewidth=0, zorder=line.get_zorder() - 0.1)
    return line


# name : (position in fractions of the axis, direction of the padding, ha, va)
LOCATIONS = {f"{va} {ha}" : ((x, y), (1 - 2 * x, 1 - 2 * y), ha, va)
             for va, y in (("top", 1), ("center", 0.5), ("bottom", 0))
             for ha, x in (("left", 0), ("center", 0.5), ("right", 1))}


def panel_label(axis, text, loc="top right", pad=5, **kwargs):
    """Write text inside of a panel.

    loc: "top left", "top center", "top right", "center left", ..., "bottom right",
         or a position (x, y) in fractions of the axis (0 to 1, or outside of the panel)
    pad: distance to the edges of the panel in pt (only for named positions)
    """
    if isinstance(loc, str):
        xy, direction, ha, va = LOCATIONS[loc]
    else:
        xy, direction, ha, va = loc, (0, 0), "center", "center"
    kwargs = {"ha" : ha, "va" : va, **kwargs}
    return axis.annotate(text, xy=xy, xycoords="axes fraction", textcoords="offset points",
                         xytext=(pad * direction[0], pad * direction[1]), **kwargs)


def number_panels(axes, loc="top left", style="({})", **kwargs):
    """Label the panels with (a), (b), ... See 'panel_label' for loc and kwargs"""
    return [panel_label(axis, style.format(chr(ord("a") + i)), loc, **kwargs)
            for i, axis in enumerate(np.ravel(axes))]


def hide_inner(axes):
    """Remove labels, tick labels and ticks between the panels of a grid from 'subplots'.
    Only use this if the panels in each row and column have the same limits."""
    for axis in np.ravel(axes):
        axis.label_outer(remove_inner_ticks=True)


##############################################################################
# CREATE AND SAVE FIGURES
##############################################################################

def subplots(nrows=1, ncols=1, width=None, fraction=1, aspect=GOLDEN_RATIO, skip=(), **kwargs):
    """Like plt.subplots, but with an exact size (see 'figsize') and embedded labels"""
    kwargs.setdefault("figsize", figsize(width, fraction, aspect))
    fig, axes = plt.subplots(nrows, ncols, **kwargs)
    embed_labels(fig, skip)
    return fig, axes


def save(fig, path, **kwargs):
    """Save the figure with its exact size, as .pdf or as the file type at the end of 'path'.
    Use .png for figures with very many elements, such as 3D plots.
    kwargs are for savefig (e.g. dpi for .png files)"""
    if kwargs.get("bbox_inches") is not None:
        raise ValueError("'bbox_inches' changes the figure size, so fonts would not match.")
    path = Path(path)
    if path.suffix.lstrip(".") not in fig.canvas.get_supported_filetypes():
        path = path.with_name(path.name + ".pdf")
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = fig.get_layout_engine()
    if isinstance(engine, EmbeddedLabels):      # the plot window may have been resized
        fig.set_size_inches(engine.size)
    if path.suffix == ".png":
        # The width is only exact for a whole number of pixels, and pdflatex rounds the dpi to
        # an integer. So use the best integer dpi, at or slightly above the requested one.
        width = fig.get_size_inches()[0]
        dpi = kwargs.get("dpi", plt.rcParams["savefig.dpi"])
        dpi = math.ceil(fig.dpi if dpi == "figure" else dpi)
        kwargs["dpi"] = min(range(dpi, dpi + dpi // 5 + 1), key=lambda d: (width * d) % 1 / d)
    fig.savefig(path, bbox_inches=None, **kwargs)
    return path
