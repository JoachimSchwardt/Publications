#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Create the figures of the thesis in figures/.

    python make.py                              all figures
    python make.py tsat_success_wsat_tsat       only this one (several names are possible)
    python make.py tsat                         all that start with 'tsat'
    python make.py --list                       show all names
    python make.py --document revtex            sizes for another document, see plotify.WIDTHS

New scripts in plots/ are found automatically, if their name contains an underscore.

The figures only need the small tables in tables/. These are written by the scripts in extract/,
which read the raw data.
"""

import argparse
import sys
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "plots"))

import matplotlib.pyplot as plt                                     # noqa: E402

from common import FIGURES, pp                                      # noqa: E402

for path in sorted((ROOT / "plots").glob("*_*.py")):                # tsat_maps, rs_scaling, ...
    import_module(path.stem)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help="figures, or the start of their names")
    parser.add_argument("--document", default="scrbook")
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.list:
        print("\n".join(FIGURES))
        return

    names = [name for name in FIGURES if not args.names or name.startswith(tuple(args.names))]
    if not names:
        parser.error(f"no figure starts with {args.names}, see --list")
    pp.setup(args.document)
    for name in names:
        print("saved", pp.save(FIGURES[name](), args.output / name))
        plt.close("all")


if __name__ == "__main__":
    main()
