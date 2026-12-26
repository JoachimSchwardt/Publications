#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TSAT project: comparison of the solvers at the points A and B as a function of N"""

import numpy as np

from common import COLORS, LABELS, figure, load_csv, pp, select, two_panels

TICKS = {"A" : range(200, 1500, 300), "B" : range(2000, 11000, 4000)}


@figure
def tsat_psuccess():
    data = load_csv("tsat_points")
    fig, axes = two_panels()
    for axis, point, bottom in zip(axes, "AB", (1.5e-5, 2e-4)):
        for solver in ("tsat", "wsat", "dsat"):
            d = select(data, solver=solver, point=point)
            line = pp.errorbar(axis, d["n"], d["p"], d["p_std"] / np.sqrt(d["instances"]),
                               marker="o", c=COLORS[solver])
            line.set_label(LABELS[solver])              # legend without error bars
            # standard deviation between the instances
            low = np.maximum(d["p"] - d["p_std"], 1e-6)
            axis.fill_between(d["n"], low, d["p"] + d["p_std"], color=COLORS[solver], alpha=0.1,
                              lw=0)
        axis.set(yscale="log", ylim=(bottom, 2), xticks=TICKS[point], xlabel="$N$",
                 ylabel=r"$\langle p \rangle$")
        axis.margins(x=0.02)
    axes[0].legend(loc="upper center")
    axes[1].legend(loc="lower center")
    pp.number_panels(axes, "top right")
    return fig


@figure
def tsat_solved():
    """Fraction of the instances that were solved at least once"""
    data = load_csv("tsat_points")
    fig, axes = two_panels()
    for axis, point in zip(axes, "AB"):
        for solver, label in LABELS.items():
            d = select(data, solver=solver, point=point)
            axis.plot(d["n"], d["solved"], "o-", c=COLORS[solver], label=label)
        axis.set(ylim=(0, 1.05), xticks=TICKS[point], xlabel="$N$",
                 ylabel=r"$R_{\mathrm{sol}}$")
        axis.margins(x=0.02)
    axes[0].legend(loc="lower right", bbox_to_anchor=(0, 0, 0.9, 1))
    pp.number_panels(axes, "top right")
    return fig
