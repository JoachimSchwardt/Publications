#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Read and write the small tables that connect the extraction (extract/) and the plots (plots/).

.csv : one row per data point, loaded as a dictionary {column name : array}
.npz : maps and histograms, loaded as a dictionary {array name : array}
"""

import csv
from pathlib import Path

import numpy as np

TABLES = Path(__file__).resolve().parents[1] / "tables"


def save_csv(name, columns, rows):
    TABLES.mkdir(exist_ok=True)
    with open(TABLES / f"{name}.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([f"{val:.6g}" if isinstance(val, float) else val for val in row])
    print("wrote", TABLES / f"{name}.csv")


def load_csv(name):
    table = np.genfromtxt(TABLES / f"{name}.csv", delimiter=",", names=True, dtype=None,
                          encoding="utf-8")
    return {key : table[key] for key in table.dtype.names}


def save_npz(name, **arrays):
    TABLES.mkdir(exist_ok=True)
    np.savez_compressed(TABLES / f"{name}.npz", **arrays)
    print("wrote", TABLES / f"{name}.npz")


def load_npz(name):
    with np.load(TABLES / f"{name}.npz") as arrays:
        return dict(arrays)


def select(table, **values):
    """Rows of a table where the columns have these values"""
    rows = np.all([table[key] == val for key, val in values.items()], axis=0)
    return {key : column[rows] for key, column in table.items()}
