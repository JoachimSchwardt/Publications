#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Read the pickles of the TSAT project (NP_optimization/Code/data) without its simulation code.

The parameter classes (FullspacePars, ...) are replaced by simple containers with the same
attributes, so the files stay readable even if that code moves or changes.
"""

import lzma
import pickle
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[3] / "NP_optimization" / "Code" / "data" / "ctds"


class Container:
    def __setstate__(self, state):
        self.__dict__.update(state)

    def __repr__(self):
        return f"{type(self).__name__}({self.__dict__})"


class Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.split(".")[0] in {"numpy", "collections", "builtins", "_codecs"}:
            if hasattr(np, "_core"):                            # renamed in numpy 2
                module = module.replace("numpy.core", "numpy._core")
            return super().find_class(module, name)
        return type(name, (Container,), {})


def load(path):
    """path: relative to the data folder, may contain '*'. Of several files, the last one (i.e.
    the one with the latest timestamp) is used"""
    files = sorted(DATA.glob(str(path)))
    if not files:
        raise FileNotFoundError(DATA / path)
    with lzma.open(files[-1]) as file:
        return Unpickler(file).load()
