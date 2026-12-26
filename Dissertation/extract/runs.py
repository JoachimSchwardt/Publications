#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Find and read the output files of the SAT_Explorator (data/*.jsonl.zst).

    import runs

    found = runs.find(algorithm="tsat3", n=1000)        # list of runs, prints how they differ
    run = runs.one(algorithm="tsat3", alpha3=4.5)       # exactly one run, otherwise an error
    run = runs.load("2026-12-14_14-41-47")              # by name

    run.options["flips"]                                # 300000
    table = run.table(flips=lambda record: record["flips"][0])
    for (n, r3), part in runs.groups(table, "n", "r3"):
        print(n, r3, part["flips"].mean())

Every file starts with the command line that created it, so there is no separate database that
has to be kept up to date. Criteria are the names of the command line options, plus 'version':
    alpha3=4.27         equal to a number ("300k" is the same as 300000)
    alpha3=4.5          also finds a sweep '#1:4.1,4.5' if one of its points is 4.5
    tsat_flips=None     the option was not given
    n=lambda n: n > 50  any condition (not called if the option was not given)
"""

import shlex
import subprocess
from array import array
from functools import lru_cache
from pathlib import Path

import numpy as np

try:
    from orjson import loads
except ModuleNotFoundError:
    from json import loads

DATA = Path(__file__).resolve().parents[3] / "SAT_Explorator" / "data"
SUFFIXES = {"k" : 1e3, "m" : 1e6, "b" : 1e9, "t" : 1e12}


##############################################################################
# READ A FILE
##############################################################################

def read_records(path):
    """Yield all lines of a .jsonl.zst file as dictionaries. The first one is the metadata"""
    with open(path, "rb") as file:
        process = subprocess.Popen(["zstd", "-dcq"], stdin=file, stdout=subprocess.PIPE)
    try:
        for line in process.stdout:
            yield loads(line)
        if process.wait():
            raise RuntimeError(f"zstd could not read {path}")
    finally:                                    # also if only the first lines were needed
        process.kill()
        process.stdout.close()
        process.wait()


def parse_value(text):
    """'300k' -> 300000, '4.27' -> 4.27, anything else stays a string"""
    if not isinstance(text, str):
        return text
    scale = SUFFIXES.get(text[-1:].lower(), 1)
    try:
        value = float(text[:-1] if scale > 1 else text) * scale
    except ValueError:
        return text
    return int(value) if value.is_integer() else value


def parse_cli(cli):
    """Options of a command line. A sweep such as '#1:0.05,0.45' becomes a tuple of its points"""
    args = shlex.split(cli)[1:]
    names = [name.removeprefix("-").removeprefix("-") for name in args[::2]]
    options = {name : parse_value(value) for name, value in zip(names, args[1::2], strict=True)}
    for name, value in options.items():
        if isinstance(value, str) and value.startswith("#"):
            counter, limits = value.split(":")
            start, stop = map(float, limits.split(","))
            points = np.linspace(start, stop, options[counter])
            options[name] = tuple(np.round(points, 9).tolist())
    return options


class Run:
    """One output file. Only the first line is read, until the records are needed."""

    def __init__(self, path):
        self.path = Path(path)
        self.name = self.path.name.removesuffix(".jsonl.zst")
        metadata = next(read_records(self.path))
        unused = metadata["unused"].split()
        self.options = {"version" : metadata["version"], **parse_cli(metadata["cli"])}
        self.options = {key : val for key, val in self.options.items() if key not in unused}

    def __repr__(self):
        return f"Run({self.name})"

    def records(self):
        """Yield the results as they are in the file"""
        records = read_records(self.path)
        next(records)
        return records

    def table(self, **columns):
        """Read all records into a dictionary of arrays with one row per problem instance.

        It has the columns n, alpha, r1, r2, r3 and one for each keyword argument, which is a
        function of the record that returns a number. alpha is the requested value, and not the
        rounded m / n.
        """
        names = ["n", "alpha", "r1", "r2", "r3", *columns]
        rows = array("d")                           # flat, as some files have 10^7 records
        for record in self.records():
            cnf = record["cnf"]
            n = cnf["n"]
            rows.extend((n, cnf["m"]["3"] / n, *cnf["rk"]["3"][1:]))
            rows.extend(func(record) for func in columns.values())
        table = dict(zip(names, np.frombuffer(rows).reshape(-1, len(names)).T.copy()))
        table["n"] = table["n"].astype(int)
        alphas = np.sort(np.atleast_1d(self.options["alpha3"]))
        middle = (alphas[1:] + alphas[:-1]) / 2
        table["alpha"] = alphas[np.searchsorted(middle, table["alpha"])]
        return table


##############################################################################
# FIND FILES
##############################################################################

@lru_cache
def all_runs(folder=DATA):
    paths = sorted(Path(folder).glob("*.jsonl.zst"))
    if not paths:
        raise FileNotFoundError(f"No .jsonl.zst files in {folder}")
    return [Run(path) for path in paths]


def matches(value, wanted):
    if value is None or wanted is None:
        return value is wanted
    if callable(wanted):
        return any(wanted(val) for val in (value if isinstance(value, tuple) else [value]))
    wanted = parse_value(wanted)
    if isinstance(wanted, (int, float)):
        numbers = [val for val in np.atleast_1d(value).tolist() if not isinstance(val, str)]
        return any(np.isclose(val, wanted, rtol=1e-9, atol=1e-9) for val in numbers)
    return value == wanted


def format_value(value):
    if isinstance(value, tuple):
        return f"{value[0]:g}..{value[-1]:g} ({len(value)})"
    return "-" if value is None else value


def print_diff(runs):
    """Print the options which all runs share, and then one row for each option that differs"""
    keys = dict.fromkeys(key for run in runs for key in run.options)
    values = {key : [format_value(run.options.get(key)) for run in runs] for key in keys}
    same = {key : vals[0] for key, vals in values.items() if len(set(vals)) == 1}
    rows = {"name" : [run.name for run in runs]}
    rows.update((key, vals) for key, vals in values.items() if key not in same)
    print("same :", same)
    rows = {key : [str(val) for val in vals] for key, vals in rows.items()}
    left = max(map(len, rows))
    widths = [max(map(len, column)) for column in zip(*rows.values())]
    for key, vals in rows.items():
        cells = ", ".join(val.ljust(width) for val, width in zip(vals, widths))
        print(f"{key:<{left}} : {cells}".rstrip())


def find(verbose=True, folder=DATA, **criteria):
    """All runs that match the criteria, sorted by date. Prints how they differ if 'verbose'.
    Names that are no valid Python names work like this: find(**{"#1" : 41})"""
    runs = all_runs(folder)
    unknown = set(criteria) - {key for run in runs for key in run.options}
    if unknown:
        raise KeyError(f"No run has the option(s) {sorted(unknown)}")
    found = [run for run in runs
             if all(matches(run.options.get(key), val) for key, val in criteria.items())]
    if verbose:
        print(f"found {len(found)} run{'s' * (len(found) != 1)} for {criteria}")
        if found:
            print_diff(found)
    return found


def one(folder=DATA, **criteria):
    """The only run that matches the criteria"""
    found = find(verbose=False, folder=folder, **criteria)
    if len(found) != 1:
        if found:
            print_diff(found)
        raise LookupError(f"{len(found)} runs instead of one for {criteria}")
    return found[0]


def load(name, folder=DATA):
    """The run with this name, e.g. '2026-12-14_14-41-47'"""
    return Run(Path(folder) / f"{name}.jsonl.zst")


##############################################################################
# WORK WITH TABLES
##############################################################################

def concatenate(tables):
    return {name : np.concatenate([table[name] for table in tables]) for name in tables[0]}


def groups(table, *names):
    """Yield (values, part of the table) for each combination of values in these columns"""
    order = np.lexsort([table[name] for name in names[::-1]])
    table = {name : column[order] for name, column in table.items()}
    changes = np.any([np.diff(table[name]) != 0 for name in names], axis=0)
    edges = [0, *(np.flatnonzero(changes) + 1), len(order)]
    for start, stop in zip(edges[:-1], edges[1:]):
        values = tuple(table[name][start].item() for name in names)
        yield values, {name : column[start:stop] for name, column in table.items()}


def grid(x, y, values, decimals=6):
    """Sort values at points (x, y) into a 2D array: returns (x axis, y axis, array[x, y]).
    Points without a value are NaN"""
    xaxis, i = np.unique(np.round(x, decimals), return_inverse=True)
    yaxis, j = np.unique(np.round(y, decimals), return_inverse=True)
    result = np.full((len(xaxis), len(yaxis)), np.nan)
    result[i, j] = values
    return xaxis, yaxis, result
