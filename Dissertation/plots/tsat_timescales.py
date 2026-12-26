#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TSAT project: states visited by TSAT in the barrier and in the final search"""

import numpy as np

from common import figure, load_csv, load_npz, pp, select

# name : (color, columns of tsat_phases)
BARRIER, FINAL = ("barrier", "#6082B6"), ("final search", "#b38f47")


def distances(point, sizes, phases, inset, ticks, legend):
    """Histogram of the distance to the target, with the total of both peaks as an inset.

    phases: (low, high) limits of the barrier and of the final search, as in tsat_tables.py
    inset: (x, y, width, height) in fractions of the axis
    """
    histograms, totals = load_npz("tsat_histograms"), load_csv("tsat_phases")
    fig, axis = pp.subplots()
    for n in sizes:
        x, y = histograms[f"{point}_{n}"]
        axis.plot(x, np.where(y > 0, y, np.nan), label=f"$N={n}$")
    small = axis.inset_axes(inset)
    d = select(totals, point=point)
    for (name, color), column, (low, high) in zip((BARRIER, FINAL), ("barrier", "final"), phases):
        inside = (x > low) & (x < high)                                     # largest N
        top = 1.2 * y[inside].max()
        axis.fill_between([low, high], top, fc=color, alpha=0.3, lw=0, zorder=-100)
        axis.annotate(name.replace(" ", "\n"), ((low + high) / 2, top), (0, 1.5), c=color,
                      textcoords="offset points", ha="center", va="bottom", size="small")
        small.plot(d["n"], d[column], "o-", c=color, label=name)
    axis.set(yscale="log", xlabel=r"$\frac{\Delta_\mathrm{CTDS}}{M}$", ylabel="states")
    axis.legend(**legend)
    small.set(yscale="log", xticks=ticks, xlabel="$N$")
    small.tick_params(axis="y", pad=1)
    return fig, axis, small


@figure
def tsat_distances_a():
    fig, axis, small = distances("A", range(200, 1001, 200), [(0.41, 0.622), (0.002, 0.1)],
                                 (0.65, 0.27, 0.33, 0.7), (400, 800), {"loc" : "upper left"})
    small.legend()
    axis.set(xlim=(-0.03, 1.08), ylim=(1.2e-2, 2e6))
    return fig


@figure
def tsat_distances_b():
    fig, axis, small = distances("B", range(1000, 5001, 1000), [(0.45, 0.631), (0, 0.07)],
                                 (0.68, 0.36, 0.3, 0.61), (2000, 4000),
                                 {"loc" : "upper left", "bbox_to_anchor" : (0.1, 0, 0.9, 1)})
    small.legend(loc="upper left")
    axis.set(xlim=(-0.04, 1.15), ylim=(3e-2, 3.5e3))
    return fig


@figure
def tsat_phases_tlc():
    """From B (TLC / M = 1.6) perpendicular to the critical line (1.5)"""
    data = select(load_csv("tsat_phases"), point="line")
    values = np.unique(data["tlc"])
    scale = pp.color_scale(values)
    fig, axes = pp.subplots(1, 2, aspect=0.45 if pp.figsize()[0] > 4 else 0.525)
    for axis, (name, _), column in zip(axes, (BARRIER, FINAL), ("barrier", "final")):
        for tlc in values[::-1]:
            d = select(data, tlc=tlc)
            y = np.where(d[column] > 0, d[column], np.nan)
            axis.plot(d["n"], y, "o-", c=scale.to_rgba(tlc))
        axis.set(yscale="log", xlabel="$N$", ylabel="states")
        pp.panel_label(axis, name, "top left", pad=4)
    axes[0].set(xscale="log")
    pp.colorbar(scale, axes[1], label=r"$\frac{\langle\mathrm{TLC}\rangle}{M}$",
                ticks=[1.5, 1.55, 1.6])
    return fig
