#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Extract the tables for the figures of the TSAT project: python tsat_tables.py [name] ...

    success      tables/tsat_success.npz      success probability in the r1-r2 plane
    points       tables/tsat_points.csv       solvers at the points A and B as a function of N
    overlaps     tables/tsat_overlaps.npz     success probability and overlap close to alpha_c
    timescales   tables/tsat_histograms.npz   distance to the target during the search at A and B
                 tables/tsat_phases.csv       flips spent in the barrier and in the final search
    caricature   tables/tsat_caricature.npz   states visited in many runs on a single instance
"""

import sys

import numpy as np

import pickles
import runs
from tables import save_csv, save_npz

POINTS = {"A" : (0.7, 0.1), "B" : (0.65, 0.1)}      # (r1, r2)


def latest(entries):
    """psuccess.p stores {timestamp : data}, as some points were measured more than once"""
    return entries[max(entries, key=float)]


def success():
    data = pickles.load("psuccess.p")
    arrays = {}
    for solver, n in [("wsat", 1000), ("tsat", 1000), ("dsat", 300), ("dsat", 1000)]:
        entries = latest(data[solver][n]["full"])
        pars = entries.pop("pars")
        r1, r2 = np.linspace(0.45, 0.75, 76), np.linspace(0.05, 0.45, 101)
        assert (pars.alpha, pars.num_1, pars.num_2) == (5, len(r1), len(r2))
        clauses = np.array(list(entries)) / (pars.alpha * n)        # number of clauses to r
        x, y, array = runs.grid(clauses[:, 0], clauses[:, 1], list(entries.values()))
        assert np.allclose(x, r1, atol=1 / n) and np.allclose(y, r2, atol=1 / n)
        arrays[f"{solver}_n{n}"] = array
    save_npz("tsat_success", r1=r1, r2=r2, **arrays)


def points():
    """Per instance, psuccess.p has the fraction of successful trials"""
    data = pickles.load("psuccess.p")
    rows = []
    for solver in data:
        for n in sorted(data[solver]):
            for point, r in POINTS.items():
                if r not in data[solver][n]:
                    continue
                p = np.asarray(latest(data[solver][n][r]), dtype=float)
                rows.append((solver, point, int(n), p.size, p.mean(), p.std(), (p > 0).mean()))
    save_csv("tsat_points", ["solver", "point", "n", "instances", "p", "p_std", "solved"], rows)


def overlaps():
    """p is the probability to find any solution within 300 N flips, q the average overlap with
    the hidden solution (0: random, 1: identical)"""
    arrays = {}
    for solver, algorithm, criteria in [("wsat", "walksat3", {}),
                                        ("tsat", "tsat3", {"reshake_flipprob" : 0})]:
        run = runs.one(algorithm=algorithm, n=1000, version="0.5.8", nseeds=20, **criteria)
        flips = 300 * run.options["n"]
        table = run.table(p=lambda record: np.mean(np.less(record["flips"], flips)),
                          q=lambda record: 2 * np.mean(record["best_overlaps"]) - 1)
        for (alpha,), part in runs.groups(table, "alpha"):
            means = np.array([(r1, r2, vals["p"].mean(), vals["q"].mean())
                              for (r1, r2), vals in runs.groups(part, "r1", "r2")]).T
            for name, values in (("p", means[2]), ("q", means[3])):
                r1, r2, array = runs.grid(means[0], means[1], values)
                arrays[f"{solver}_{name}_{alpha}"] = array
    save_npz("tsat_overlaps", r1=r1, r2=r2, **arrays)


# range of Delta_CTDS / M, chosen for each figure such that it contains the peaks at all N
PHASES = {"A" : {"barrier" : (0.41, 0.622), "final" : (0.002, 0.1)},
          "B" : {"barrier" : (0.45, 0.631), "final" : (0.0, 0.07)}}


def histogram(point, n):
    """Average number of flips per run at each distance: (distances / M, counts)"""
    r1, r2 = POINTS[point]
    data = pickles.load(f"timescales/timescale_n{n}_cutoff0n_alpha5.000_r1{r1:.3f}_r2{r2:.3f}"
                        "_nhash100_trials100_nthread50_*.p")
    pars = data.pop("pars")
    size = max(len(vals["counts"]) for vals in data.values())
    counts = np.zeros(size)
    for vals in data.values():
        assert vals["dists"][0] == 0 and np.all(np.diff(vals["dists"]) == 2)
        counts[:len(vals["counts"])] += vals["counts"]
    clauses = round(pars.alpha * n)
    return 2 * np.arange(size) / clauses, counts / (pars.hashes_per_rkval * pars.trials_per_hash)


def timescales():
    histograms, phases = {}, []
    for point, sizes in (("A", range(100, 1001, 50)), ("B", range(1000, 5001, 500))):
        for n in sizes:
            distance, counts = histogram(point, n)
            inside = [counts[(distance > low) & (distance < high)].sum()
                      for low, high in PHASES[point].values()]
            phases.append((point, n, 1.6 if point == "B" else 1.5, *inside))
            histograms[f"{point}_{n}"] = np.array([distance, counts])
    # Perpendicular to the critical line, from B toward the line. TLC / M: average number of true
    # literals per clause. Here the peaks were already summed up when the data was generated.
    for tlc in np.linspace(1.5, 1.6, 11).round(2):
        r1 = 2 / 5 * (3 - tlc + 0.65 / 2 - 0.1)
        r2 = (r1 - 0.65) / 2 + 0.1
        peaks = pickles.load(f"timescales/peaks_cutoff0n_alpha5.000_r1{r1:.3f}_r2{r2:.3f}"
                             "_nhash100_trials100_nthread50.p")
        for n, barrier in peaks["barrier"].items():
            phases.append(("line", int(n), float(tlc), barrier, peaks["final search"][n]))
    save_npz("tsat_histograms", **histograms)
    save_csv("tsat_phases", ["point", "n", "tlc", "barrier", "final"], phases)


# problem size and number of runs of the instance in the 3D figure
CARICATURE = {"n" : 500, "alpha" : 5.0, "trials" : 10000}


def caricature():
    """For each visited point: number of clauses (r1 M, r2 M), number of visits, and the average
    energy, i.e. the number of unsatisfied clauses"""
    arrays = {"clauses" : round(CARICATURE["alpha"] * CARICATURE["n"])}
    for solver in ("wsat", "tsat"):
        data = pickles.load(f"explorer/{solver}_alpha{CARICATURE['alpha']}_n{CARICATURE['n']}"
                            f"_r10.62_r20.26_s0_seed0_trials{CARICATURE['trials']}_*.p")
        total = data["result"]["total"]             # {(r1 M, r2 M) : (visits, sum of energies)}
        visits, energy = np.array(list(total.values())).T
        arrays[f"{solver}_points"] = np.array(list(total), dtype="uint16")
        arrays[f"{solver}_visits"] = visits.astype("uint32")
        arrays[f"{solver}_energy"] = (energy / visits).astype("float32")
    save_npz("tsat_caricature", **arrays)


if __name__ == "__main__":
    ALL = {"success" : success, "points" : points, "overlaps" : overlaps,
           "timescales" : timescales, "caricature" : caricature}
    for name in sys.argv[1:] or ALL:
        ALL[name]()
