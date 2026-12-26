#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TSAT project: maps of the r1-r2 plane"""

from common import LABELS, POINTS, critical_line, figure, load_npz, pp, rmap


def success_maps(panels):
    """panels: list of (solver, n), next to each other"""
    data = load_npz("tsat_success")
    norm = pp.make_norm(log=True, vmin=1e-4, vmax=1)    # 100 instances with 100 trials each
    fig, axes = pp.subplots(1, 2, aspect=0.58)
    for axis, (solver, n) in zip(axes, panels):
        img = rmap(axis, data[f"{solver}_n{n}"], data["r1"], data["r2"], norm,
                   f"$N={n}$\n{LABELS[solver]}")
    pp.hide_inner(axes)
    pp.colorbar(img, axes[-1], label=r"$\langle p \rangle$")
    return fig, axes


@figure
def tsat_success_wsat_tsat():
    fig, axes = success_maps([("wsat", 1000), ("tsat", 1000)])
    for axis, color in zip(axes, ("#00ba40", "#00dc40")):
        for r in POINTS.values():
            axis.plot(*r, "d", ms=3.5, c=color)
    left, color = axes[0], "#00ba40"
    left.annotate("$A$", POINTS["A"], (2, 2), textcoords="offset points", c=color)
    left.annotate("$B$", POINTS["B"], (0, -4), textcoords="offset points", c=color,
                  ha="center", va="top")
    r1 = [0.58, 0.725]
    left.plot(r1, [critical_line(r) for r in r1], lw=0.6, c=color)
    return fig


@figure
def tsat_success_dsat():
    return success_maps([("dsat", 300), ("dsat", 1000)])[0]


def overlap_maps(solver):
    """Success probability (top) and overlap with the hidden solution (bottom)"""
    data = load_npz("tsat_overlaps")
    fig, axes = pp.subplots(2, 2, fraction=1 if pp.figsize()[0] < 4 else 0.7, aspect=1.08)
    rows = [("p", pp.make_norm(log=True, vmin=1 / 400, vmax=1), "plasma_r"),
            ("q", pp.make_norm(vmin=-1, vmax=1), "RdBu")]
    for row, (name, norm, cmap) in zip(axes, rows):
        for axis, alpha in zip(row, (4.1, 4.5)):
            img = rmap(axis, data[f"{solver}_{name}_{alpha}"], data["r1"], data["r2"], norm,
                       fr"$\alpha={alpha}$", cmap=cmap)
        pp.colorbar(img, row[-1], label=fr"$\langle {name} \rangle$")
    pp.hide_inner(axes)
    return fig


@figure
def tsat_overlap_wsat():
    return overlap_maps("wsat")


@figure
def tsat_overlap_tsat():
    return overlap_maps("tsat")
