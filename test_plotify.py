#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for plotify (run with pytest; needs pdflatex)"""

import re
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plotify as pp

X = np.linspace(1, 1000, 50)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def boxes(axis):
    """(box of the axis label, boxes of the tick labels)"""
    return axis.get_label().get_window_extent(), pp.EmbeddedLabel(axis).tick_boxes()


def is_embedded(axis):
    """True if the label shares the strip of the tick labels without touching any of them"""
    label, ticks = boxes(axis)
    dim = 0 if axis.axis_name == "x" else 1
    strip = [(t.get_points()[0, 1 - dim], t.get_points()[1, 1 - dim]) for t in ticks]
    middle = label.get_points()[:, 1 - dim].mean()
    return (min(s[0] for s in strip) <= middle <= max(s[1] for s in strip)
            and not any(label.overlaps(t) for t in ticks))


def latex_width(folder, figure):
    """Natural width in pt of a plain \\includegraphics, measured by LaTeX"""
    (folder / "doc.tex").write_text(
        r"\documentclass{article}\usepackage{graphicx}\newsavebox\figbox\begin{document}"
        r"\sbox\figbox{\includegraphics{%s}}\typeout{WIDTH=\the\wd\figbox}\end{document}" % figure.name)
    log = subprocess.run(["pdflatex", "-interaction=nonstopmode", "doc.tex"], cwd=folder,
                         capture_output=True, text=True, check=True).stdout
    return float(re.search(r"WIDTH=([\d.]+)pt", log).group(1))


@pytest.mark.parametrize("document", ["scrbook", "scrbook-bcor10", "revtex", "revtex*", "beamer"])
def test_width_in_latex(tmp_path, document):
    pp.setup(document)
    fig, axis = pp.subplots()
    axis.plot(X, X**2)
    axis.set(xlabel="$N$", ylabel=r"$\tau$")
    fig.set_size_inches(3, 7)               # e.g. a resized plot window
    path = pp.save(fig, tmp_path / "figure_0.5")
    path = path.rename(tmp_path / "figure.pdf")
    assert latex_width(tmp_path, path) == pytest.approx(pp.WIDTHS[document][0], abs=0.01)


@pytest.mark.parametrize("dpi", [150, 500])
@pytest.mark.parametrize("document", ["scrbook", "revtex"])
def test_png_width_in_latex(tmp_path, document, dpi):
    pp.setup(document, usetex=False)
    fig, _ = pp.subplots()
    path = pp.save(fig, tmp_path / "figure.png", dpi=dpi)
    assert latex_width(tmp_path, path) == pytest.approx(pp.WIDTHS[document][0], abs=0.02)


def test_tight_bbox_is_refused(tmp_path):
    pp.setup(usetex=False)
    fig, _ = pp.subplots()
    with pytest.raises(ValueError):
        pp.save(fig, tmp_path / "figure", bbox_inches="tight")


@pytest.mark.parametrize("usetex", [False, True])
@pytest.mark.parametrize("scale", ["linear", "log"])
def test_embedded(scale, usetex):
    pp.setup("scrbook", usetex=usetex)
    fig, axes = pp.subplots(2, 2, aspect=0.8)
    for axis in axes.flat:
        axis.plot(X, X**2)
        axis.set(xscale=scale, yscale=scale, xlabel="$N$", ylabel=r"$\tau$")
    fig.canvas.draw()
    assert all(is_embedded(a) for axis in axes.flat for a in (axis.xaxis, axis.yaxis))


def test_follows_changes():
    """Zooming and resizing only needs a normal redraw"""
    pp.setup(usetex=False)
    fig, axis = pp.subplots()
    axis.plot(X, X**2)
    axis.set(xlabel="$N$", ylabel=r"$\tau$")
    for xlim, size in [((0, 1000), (6, 4)), ((3.2, 3.9), (6, 4)), ((0, 5e5), (9, 3))]:
        axis.set_xlim(xlim)
        fig.set_size_inches(size)
        fig.canvas.draw()
        assert is_embedded(axis.xaxis) and is_embedded(axis.yaxis)


def test_drawing_twice_changes_nothing():
    pp.setup("revtex", usetex=False)
    fig, axes = pp.subplots(1, 2)
    for axis in axes:
        axis.plot(X, X**2)
        axis.set(xlabel="$N$", ylabel=r"$\tau$")
    fig.canvas.draw()
    first = np.array(fig.canvas.buffer_rgba())
    fig.canvas.draw()
    assert np.array_equal(first, np.array(fig.canvas.buffer_rgba()))


def test_colorbar_and_twin_axis():
    pp.setup(usetex=False)
    fig, (left, right) = pp.subplots(1, 2, aspect=0.4)
    img = left.imshow(np.random.default_rng(0).random((20, 20)), extent=(0, 1, 0, 1))
    left.set(xlabel="$r_1$", ylabel="$r_2$")
    cbar = fig.colorbar(img, ax=left, label="$p$")
    right.plot(X, X)
    twin = right.twinx()
    twin.plot(X, X**2)
    twin.set_ylabel("$E$")
    fig.canvas.draw()
    assert all(is_embedded(a) for a in (left.xaxis, left.yaxis, cbar.ax.yaxis, twin.yaxis))
    assert twin.yaxis.get_label().get_window_extent().x0 > twin.get_window_extent().x1


def test_saving_with_another_dpi(tmp_path):
    """The labels fit in the final layout, but not in the layout before the first draw"""
    pp.setup(usetex=False)
    fig, axes = pp.subplots(2, 2, aspect=0.8)
    for axis in axes.flat:
        axis.plot(X, X**2)
        axis.set(xscale="log", yscale="log", xlabel="$N$", ylabel=r"$\tau$")
    for dpi in (100, 350, 200):
        pp.save(fig, tmp_path / "figure.png", dpi=dpi)
        assert axes[0, 0].yaxis.get_label().get_rotation() == 0
        assert axes[0, 0].xaxis.get_label().get_verticalalignment() == "bottom"


def test_inset():
    pp.setup(usetex=False)
    fig, axis = pp.subplots()
    axis.plot(X, X**2)
    axis.set(xlabel="$N$", ylabel=r"$\tau$")
    inset = axis.inset_axes([0.2, 0.5, 0.4, 0.4])
    inset.plot(X, X)
    inset.set(xlabel="$n$", ylabel="$p$")
    fig.canvas.draw()
    assert all(is_embedded(a) for ax in (axis, inset) for a in (ax.xaxis, ax.yaxis))


def test_long_label_goes_outside():
    pp.setup("revtex", usetex=False)
    fig, axis = pp.subplots()
    axis.plot(X, X**2)
    axis.set(xlabel="a very long label that can never fit between two tick labels")
    fig.canvas.draw()
    label, ticks = boxes(axis.xaxis)
    assert label.y1 <= min(t.y0 for t in ticks)
    assert label.y0 >= 0


def test_skip():
    pp.setup(usetex=False)
    fig, axis = plt.subplots()
    axis.set(xlabel="$N$", ylabel="probability")
    pp.embed_labels(fig, skip=[axis.yaxis])
    fig.canvas.draw()
    assert axis.yaxis.get_label().get_rotation() == 90
    assert is_embedded(axis.xaxis)


def test_make_norm():
    norm = pp.make_norm([np.nan, 0, 0.1], [[-1, 5], [np.inf, 2]], log=True)
    assert (norm.vmin, norm.vmax) == (0.1, 5)
    norm = pp.make_norm([np.nan, 0, 0.1], [-1, 5], vmax=3)
    assert (norm.vmin, norm.vmax) == (-1, 3)
    with pytest.raises(ValueError):
        pp.make_norm([0, np.nan], log=True)


def pixel(fig, axis, x, y):
    """Color (0 to 255) at the data coordinates (x, y)"""
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba())
    col, row = axis.transData.transform((x, y))
    return tuple(int(v) for v in image[image.shape[0] - 1 - int(row), int(col), :3])


def test_heatmap_colors():
    """array[i, j] is at (x_i, y_j); zero and missing values have their own colors"""
    pp.setup(usetex=False)
    fig, axis = pp.subplots()
    x, y = [0.0, 1.0, 2.0], [10.0, 11.0]
    array = [[1, 10], [0, np.nan], [100, 1]]
    img = pp.heatmap(axis, array, pp.grid_extent(x, y), pp.make_norm(array, log=True),
                     missing="#ff0000", zero="#00ff00")
    assert img.get_extent() == [-0.5, 2.5, 9.5, 11.5]
    colors = [255 * np.array(img.cmap(img.norm(v))[:3]) for v in (1, 10, 100)]
    assert np.allclose(pixel(fig, axis, 0, 10), colors[0], atol=2)
    assert np.allclose(pixel(fig, axis, 0, 11), colors[1], atol=2)
    assert np.allclose(pixel(fig, axis, 2, 10), colors[2], atol=2)
    assert pixel(fig, axis, 1, 10) == (0, 255, 0)
    assert pixel(fig, axis, 1, 11) == (255, 0, 0)


def test_grid_extent_needs_even_spacing():
    with pytest.raises(ValueError):
        pp.grid_extent([0, 1, 3], [0, 1])


def test_panels_with_one_colorbar():
    pp.setup("revtex", usetex=False)
    fig, axes = pp.subplots(2, 2, aspect=1)
    data = np.random.default_rng(0).random((20, 20))
    for axis in axes.flat:
        img = pp.heatmap(axis, data, (0.33, 0.63, 0.24, 0.45))
        axis.set(xlabel="$r_1$", ylabel="$r_2$")
    for row in axes:
        cbar = pp.colorbar(img, row[-1], label="$p$")
    pp.hide_inner(axes)
    labels = pp.number_panels(axes)
    fig.canvas.draw()
    assert [label.get_text() for label in labels] == ["(a)", "(b)", "(c)", "(d)"]
    assert is_embedded(axes[1, 0].xaxis) and is_embedded(axes[0, 0].yaxis)
    assert is_embedded(cbar.ax.yaxis)
    assert not axes[0, 1].get_xlabel() and not axes[0, 1].get_ylabel()
    assert np.isclose(cbar.ax.get_window_extent().height,
                      axes[1, 1].get_window_extent().height, rtol=0.01)
    sizes = [axis.get_position().size for axis in axes.flat]
    assert np.allclose(sizes, sizes[0])


def test_panel_label_positions():
    pp.setup(usetex=False)
    fig, axis = pp.subplots()
    labels = {loc : pp.panel_label(axis, "text", loc) for loc in pp.LOCATIONS}
    outside = pp.panel_label(axis, "text", (0.5, 1.1))
    fig.canvas.draw()
    box = axis.get_window_extent()
    for loc, label in labels.items():
        text = label.get_window_extent()
        assert box.x0 < text.x0 and text.x1 < box.x1 and box.y0 < text.y0 and text.y1 < box.y1
    assert labels["top left"].get_window_extent().x1 < labels["top right"].get_window_extent().x0
    assert outside.get_window_extent().y0 > box.y1


@pytest.mark.parametrize("error", [0.1, [0.1, 0.2, 0.3], [[0.1, 0.2, 0.3], [1, 1, 1]]])
@pytest.mark.parametrize("band", [False, True])
def test_errorbar(band, error):
    pp.setup(usetex=False)
    fig, axis = pp.subplots()
    line = pp.errorbar(axis, [1, 2, 3], [1, 2, 3], error, band=band, color="red", marker="o")
    fig.canvas.draw()
    assert line.get_color() == "red"
    assert len(axis.collections) == 1


def test_color_scale_matches_its_colorbar():
    scale = pp.color_scale([1.5, 1.6])
    assert scale.to_rgba(1.5) == scale.cmap(0)
    assert scale.to_rgba(1.6) == scale.cmap(1.0)
