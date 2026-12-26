#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Circular graph images of SAT problems (thesis cover art)

All variables sit on a circle, ordered by index (counterclockwise, starting on the right).
Two variables are joined by a thin line if they appear together in at least one clause.

Standalone version of 'cnf_to_graph_simple' + 'draw_cnf_graph_simple' from
NP_optimization/Code/LatticeSAT/lsat.py (only needs numpy and matplotlib).

    python circular_graphs.py                 # all images
    python circular_graphs.py tensor queens   # only some of them
"""

import itertools
import lzma
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

HERE = Path(__file__).resolve().parent
INSTANCES = HERE / "instances"
FIGURES = HERE / "figures"

DIAMETER_CM = 12    # exact size of the image, so \includegraphics needs no scaling


def read_cnf(path):
    """Read a DIMACS file (.cnf or .cnf.xz) into a list of clauses"""
    opener = lzma.open if path.suffix == ".xz" else open
    with opener(path, "rt") as file:
        return [
            [int(lit) for lit in line.split()[:-1]]    # drop the trailing 0
            for line in file if line.strip() and line[0] not in "cp"
        ]

def planted_3sat(num_variables, alpha, seed=0):
    """Variables of a uniform planted 3-SAT problem.
    The signs of the literals carry the planted solution, but the image does not show signs,
    so they are left out here (the image is the same for any clause-type distribution)."""
    rng = np.random.default_rng(seed)
    num_clauses = round(alpha * num_variables)
    return [rng.choice(num_variables, 3, replace=False) + 1 for _ in range(num_clauses)]

def cnf_to_edges(cnf):
    """All pairs of variables that share a clause (each pair once)"""
    return np.array(sorted({
        pair for clause in cnf
        for pair in itertools.combinations(sorted({abs(lit) for lit in clause}), 2)
    }))

def draw_circular_graph(cnf, color="k", alpha=0.1, linewidth=0.1, diameter_cm=DIAMETER_CM):
    variables = np.unique([abs(lit) for clause in cnf for lit in clause])
    angles = 2 * np.pi * np.arange(variables.size) / variables.size
    positions = np.column_stack([np.cos(angles), np.sin(angles)])
    lines = positions[np.searchsorted(variables, cnf_to_edges(cnf))]

    fig = plt.figure(figsize=2 * [diameter_cm / 2.54])
    axis = fig.add_axes([0, 0, 1, 1])
    axis.set(xlim=(-1.01, 1.01), ylim=(-1.01, 1.01))
    axis.axis("off")
    axis.add_collection(LineCollection(lines, colors=color, alpha=alpha, linewidths=linewidth))
    axis.plot(*positions.T, ls="", marker="o", ms=0.7, mew=0, c=color)
    return fig


# name : (function that returns the CNF, line style)
IMAGES = {
    # 5x5x5 tensor decomposition of rank 12, 3220 variables (GBD hash 849878639fdefb334f90392a4cfc1548)
    "tensor" : (lambda: read_cnf(INSTANCES / "size_5_5_5_i019_r12.cnf.xz"), dict(alpha=0.1, linewidth=0.1)),
    "planted_3sat" : (lambda: planted_3sat(1000, alpha=4.2), dict(alpha=0.1, linewidth=0.1)),
    # colour the 8x8 queens graph with 9 colours (GBD hash 0b8d274c5bf66683cbdd1238771b31f5)
    "queens" : (lambda: read_cnf(INSTANCES / "queen8-8-9.cnf.xz"), dict(alpha=0.2, linewidth=0.2)),
}

def main(names):
    FIGURES.mkdir(exist_ok=True)
    for name in names or IMAGES:
        get_cnf, style = IMAGES[name]
        fig = draw_circular_graph(get_cnf(), **style)
        fig.savefig(FIGURES / f"{name}.pdf", transparent=True)
        fig.savefig(FIGURES / f"{name}.png", dpi=600)
        plt.close(fig)

if __name__ == "__main__":
    main(sys.argv[1:])
