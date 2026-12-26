#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Extract the tables for the figures of the RSbarriers project: python rs_tables.py [name] ...

    critical    tables/rs_critical_runtime.csv      runtime of TSAT along the critical line
    plane       tables/rs_plane_runtime.npz         the same in the whole r1-r2 plane

Both are for alpha = 4.27. The plane takes about a minute, as its file has 9 million instances.
"""

import sys

import numpy as np

import runs
from censored import mean_runtime
from tables import save_csv, save_npz


COLUMNS = ["r1", "r2", "r3", "n", "runs", "capped", "flips", "error", "flips_if_cap", "median"]


def average_runtimes(found):
    """One row for each point (r1, r2, r3, N). Runs were stopped at 'tsat_flips'"""
    cap, = {run.options["tsat_flips"] for run in found}
    table = runs.concatenate([run.table(flips=lambda record: record["flips"][0])
                              for run in found])
    for r_and_n, part in runs.groups(table, "r1", "r2", "r3", "n"):
        flips = part["flips"]
        average, error = mean_runtime(flips, cap)
        yield (*r_and_n, flips.size, int((flips >= cap).sum()), average, average * error,
               float(np.minimum(flips, cap).mean()), float(np.median(flips)))


def critical():
    """The critical line is r1 = 1/2 + r3, r2 = 1/2 - 2 r3. For these runs, r1 and r3 were given.
    For the plane it was r1 and r2 instead"""
    found = runs.find(algorithm="tsat3walksat3", alpha3=4.27, version="0.5.8",
                      r33=lambda r3: True)
    save_csv("rs_critical_runtime", COLUMNS, average_runtimes(found))


def plane():
    run = runs.one(algorithm="tsat3walksat3", alpha3=4.27, version="0.5.8", r33=None)
    columns = np.array(list(average_runtimes([run]))).T
    # single precision is enough, and makes the file much smaller
    save_npz("rs_plane_runtime", **dict(zip(COLUMNS, columns.astype("float32"))))


if __name__ == "__main__":
    ALL = {"critical" : critical, "plane" : plane}
    for name in sys.argv[1:] or ALL:
        ALL[name]()
