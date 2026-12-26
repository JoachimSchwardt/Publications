#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TSAT project: 3D illustration of the paths that Walksat and TSAT take through the CTDS.

This is a visualization to build intuition, and not a measurement: many runs on a single, small
instance. For another size, change CARICATURE in tsat_tables.py. The positions of the labels and
arrows are chosen by hand, in units of M / 8 (the average energy of random states).
"""

import numpy as np
from matplotlib.patches import PathPatch
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
from mpl_toolkits.mplot3d import art3d

from common import COLORS, LABELS, figure_png, load_npz, pp

XLIM, YLIM = (0.33, 0.63), (0.21, 0.45)     # r1, r2
DENSITY_COLOR = "#1e00b3"


##############################################################################
# 3D HELPERS
##############################################################################

def wall_text(axis, x, z, text, size):
    """Text on the wall at the lowest r2, with its center at (x, z). size: fraction of the wall"""
    path = TextPath((0, 0), text, size=size, usetex=True)
    box = path.get_extents()
    scale = np.ptp(XLIM), np.ptp(axis.get_zlim())
    # the wall is seen from the back, so x is mirrored
    to_wall = Affine2D().translate(-box.width / 2, -box.height / 2).scale(-scale[0], scale[1])
    patch = PathPatch(to_wall.translate(x, z).transform_path(path), fc=DENSITY_COLOR, ec="none")
    axis.add_patch(patch)
    art3d.pathpatch_2d_to_3d(patch, z=YLIM[0], zdir="y")


def ribbon(axis, x, y, z, color, width=0.005, head=6):
    """Flat arrow along a path. head: number of points of the path that belong to the tip"""
    path = np.column_stack([x, y, z])
    tangents = np.gradient(path, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1)[:, None]
    normals = np.cross(tangents, [0, 0, 1])
    normals *= width / np.linalg.norm(normals, axis=1)[:, None]
    left, right = path + normals, path - normals
    last = len(path) - head
    quads = [(left[i], left[i + 1], right[i + 1], right[i]) for i in range(last)]
    # the tip overlaps with the last segment a bit, to avoid a white line
    base = path[last] - 0.15 * tangents[last]
    tip = (path[-1], base + 1.7 * normals[last], base - 1.7 * normals[last])
    for shape in (quads, [tip]):
        axis.add_collection3d(art3d.Poly3DCollection(shape, fc=color, ec=color, lw=0.0075))


def draw_axes(axis):
    """Ticks and labels by hand, as mplot3d can neither draw ticks inside nor place labels well"""
    axis.set(xlim=XLIM, ylim=YLIM, xticks=[], yticks=[], zticks=[])
    for coordinate in (axis.xaxis, axis.yaxis, axis.zaxis):
        coordinate.pane.set_edgecolor((0.8, 0.8, 0.8, 0.6))
    line = {"c" : "k", "lw" : 0.7}
    bottom = axis.get_zlim()[0]
    dx, dy = 0.02 * np.ptp(XLIM), 0.015 * np.ptp(YLIM)
    right, front = XLIM[1], YLIM[1]
    for r1 in (0.4, 0.5, 0.6):
        axis.plot([r1, r1], [front, front - dy], [bottom] * 2, **line)
        axis.text(r1, front + dy, bottom, f"${r1}$", ha="left", va="top")
    axis.text(0.444, front + dy, bottom, "$r_1$", (-1, 0, 0), ha="left", va="top")
    for r2 in (0.3, 0.4):
        axis.plot([right, right - dx], [r2, r2], [bottom] * 2, **line)
        axis.text(right + 2.5 * dx, r2, bottom, f"${r2}$", ha="center", va="top")
    axis.text(right + 2 * dx, 0.35, bottom, "$r_2$", (0, 1, 0), ha="right", va="top")
    for energy in (0, 150, 300):
        axis.plot([right, right - dx], [YLIM[0]] * 2, [energy] * 2, **line)
        axis.text(right + 2 * dx, YLIM[0], energy, f"${energy}$", ha="right", va="center")
    axis.text(right + 3 * dx, YLIM[0], 230, "$E$", ha="right", va="center")


##############################################################################
# CONTENT
##############################################################################

def fade_plateau(r1, r2, visits):
    """Only for N = 500: hide the end of the Walksat plateau, which is an artefact of small
    systems. It is 0.07% of all visits, but includes at least 6 solutions in 10000 runs. Not
    needed if Walksat stays in the trap"""
    beyond = ((r1 >= 0.502) & (r2 >= 0.37)) | (r1 >= 0.51)
    u, v = r1 - 0.502, (r2 - 0.38) / 1.3
    ellipse = u**2 + v**2 + 1.6 * u * v
    factor = np.exp(np.clip(-(1e4 * ellipse)**2, -40, -1e-5))
    return np.maximum(np.where(beyond, factor * visits, visits), 1)


def draw_states(axis, r1, r2, energy, visits, norm, zorder):
    """States in color, and their projections to the bottom and to the wall in grey"""
    size = 0.3 * (axis.figure.get_figwidth() * pp.PT_PER_INCH / 246)**2     # the points touch
    strength = norm(visits)
    for x, y, z, cmap, order in ((r1, r2, 0 * energy, "Greys", zorder - 10),
                                 (r1, np.full_like(r2, YLIM[0]), energy, "Greys", zorder - 10),
                                 (r1, r2, energy, "plasma_r", zorder)):
        colors = pp.plt.get_cmap(cmap)(strength)
        colors[:, 3] = np.sqrt(strength)
        axis.scatter(x, y, z, s=size, lw=0, c=colors, zorder=order)


def draw_density(axis, r1, visits, unit):
    """Number of states at each r1 on the wall, with its own logarithmic axis"""
    x, index = np.unique(r1, return_inverse=True)
    density = np.bincount(index, visits)
    inside = (x >= XLIM[0]) & (x <= XLIM[1]) & (density >= 10)
    x, density = x[inside], np.log10(density[inside])
    low, high = density.min(), density.max()

    def height(value):
        return unit * ((value - low) / (high - low) + 0.15)

    line = {"c" : DENSITY_COLOR, "zorder" : 10}
    axis.plot(x, np.full_like(x, YLIM[0]), height(density), alpha=0.9, lw=1, **line)
    axis.plot([XLIM[0]] * 2, [YLIM[0]] * 2, [height(low - 0.3), height(high)], lw=0.7, **line)
    wall_text(axis, XLIM[0] + 0.03, 0.94 * axis.get_zlim()[1], r"\small{DoS}", 0.8)
    for power in range(int(np.floor(low)), int(np.ceil(high))):
        wall_text(axis, XLIM[0] - 0.04 * np.ptp(XLIM), height(power) + 0.008 * unit,
                  fr"\normalsize{{-}}\tiny{{$10^{{{power}}}$}}", 1)


def draw_arrows(axis, unit):
    """From the random initial states to the barrier (TSAT) and to the trap (Walksat)"""
    t = np.linspace(0, 1, 51)
    for solver, end, shift, drop, bend, alpha in (
            ("tsat", (0.51, 0.335), -0.035, 0.42, 1.8, 0.55),
            ("wsat", (0.465, 0.422), 0.035, 0.17, 1.5, 0.4)):
        x = 3 / 8 + t * (end[0] - 3 / 8)
        y = 3 / 8 + t * (end[1] - 3 / 8) + shift
        z = unit * (1.056 + (drop - 1) * np.sin(np.pi / 2 * t)**bend)
        ribbon(axis, x, y, z, (*pp.mpl.colors.to_rgb(COLORS[solver]), alpha))
        side = 1 if solver == "wsat" else -1                    # reading direction and offset
        along = [side * (values[20] - values[21]) for values in (x, y, z)]
        axis.text(x[21], y[21] + 0.01 * side, z[21] + 0.002 * unit, LABELS[solver], along,
                  c=COLORS[solver], ha="center", va="center")


@figure_png
def tsat_caricature(fade=True):
    """fade: see 'fade_plateau'"""
    data = load_npz("tsat_caricature")
    clauses = data["clauses"]
    unit = clauses / 8
    fraction = 1 if pp.figsize()[0] < 4 else 0.7
    fig = pp.plt.figure(figsize=pp.figsize(fraction=fraction, aspect=0.83))
    axis = fig.add_subplot(projection="3d", computed_zorder=False)
    axis.view_init(elev=20, azim=25)
    draw_axes(axis)
    for zorder, solver in enumerate(("wsat", "tsat")):
        r1, r2 = data[f"{solver}_points"].T / clauses
        visits, energy = data[f"{solver}_visits"], data[f"{solver}_energy"]
        norm = pp.make_norm(visits, log=True)
        if fade and solver == "wsat":
            visits = fade_plateau(r1, r2, visits)
        draw_states(axis, r1, r2, energy, visits, norm, zorder)
    draw_density(axis, r1, visits, unit)
    draw_arrows(axis, unit)
    for x, y, z, text, direction in (
            (3 / 8, 3 / 8, 1.25, "random\ninitial states", "y"),
            (0.51, 0.43, 0, "trap", (-1, 0.11, 0)),
            (0.56, 0.30, 0.47, "barrier", (-1, 0.08, 0)),
            (0.57, 0.24, 0.04, "final\nsearch", (-1, 0.05, 0))):
        axis.text(x, y, z * unit, text, direction, ha="center", va="center")
    axis.set_zlim(0, axis.get_zlim()[1])
    axis.set_position([-0.22, -0.13, 1.5, 1.28])
    return fig
