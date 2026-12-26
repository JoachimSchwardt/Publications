#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
What the figures of the thesis have in common: names and colors of the solvers, the r1-r2 plane,
and the list of all figures. General plotting tools are in plotify.py (in Publications).
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "extract"), str(ROOT.parent)]

import plotify as pp                                                # noqa: E402
from tables import load_csv, load_npz, select                       # noqa: E402, F401

##############################################################################
# LIST OF FIGURES
##############################################################################

FIGURES = {}


def figure(func):
    """Use '@figure' for a function that returns a figure, so that make.py can find it.
    The name of the function is also the name of the file"""
    FIGURES[func.__name__] = func
    return func


def figure_png(func):
    """The same for figures with too many points for a pdf"""
    FIGURES[func.__name__ + ".png"] = func
    return func


##############################################################################
# SOLVERS
##############################################################################

LABELS = {
    "tsat" : r"\textsc{Tsat}",
    "wsat" : r"\textsc{Walksat}",
    "dsat" : r"\textsc{Docsat}",
    "cadical" : r"\textsc{CaDiCaL}",
    "yalsat" : r"\textsc{Yalsat}",
    "sp" : r"\textsc{SP}",
}
COLORS = {
    "tsat" : "#e63939",
    "wsat" : "blue",
    "dsat" : "orange",
    "cadical" : "green",
    "yalsat" : "purple",
    "sp" : "#00eeee",
}


##############################################################################
# r1-r2 PLANE
##############################################################################

POINTS = {"A" : (0.7, 0.1), "B" : (0.65, 0.1)}


def critical_line(r1):
    """r2 on the line of the hardest problems, where half of the literals are true"""
    return 1.5 - 2 * r1


def rmap(axis, array, r1, r2, norm, text=None, **kwargs):
    """Heatmap in the r1-r2 plane. White is outside of the plane (r3 < 0), and light grey
    are points where no problem was solved"""
    r3 = 1 - np.add.outer(r1, r2)
    array = np.where(r3 < -1e-6, np.nan, np.where(np.isnan(array), 0, array))
    img = pp.heatmap(axis, array, pp.grid_extent(r1, r2), norm, **kwargs)
    axis.set(xlabel="$r_1$", ylabel="$r_2$")
    if text is not None:
        pp.panel_label(axis, text, "top right", pad=3)
    return img


def two_panels(**kwargs):
    """Two panels next to each other, or on top of each other in a narrow column"""
    wide = pp.figsize()[0] > 4
    layout = {"ncols" : 2, "aspect" : 0.42} if wide else {"nrows" : 2, "aspect" : 1.11}
    fig, axes = pp.subplots(**layout, **kwargs)
    return fig, axes
