#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Example for plotify: writes figures/plotify_lines.pdf and figures/plotify_maps.pdf"""

import numpy as np
import plotify as pp

pp.setup("scrbook", colors="tud")

# lines and error bands
fig, (left, right) = pp.subplots(1, 2, aspect=0.4)
n = np.array([100, 200, 400, 800, 1600, 3200])
for k in range(3):
    tau = 10 * (k + 1) * (n / 100) ** (1 + 0.4 * k)
    pp.errorbar(left, n, tau, 0.2 * tau, band=(k < 2), marker="o", label=f"$k = {k}$")
left.set(xscale="log", yscale="log", xlabel="$N$", ylabel=r"$\tau$")
left.legend(loc="lower right")

t = np.linspace(0, 2 * np.pi, 200)
alphas = np.linspace(4.0, 5.0, 6)
scale = pp.color_scale(alphas)
for alpha in alphas:
    right.plot(t, np.exp(-(alpha - 4) * t) * np.sin(t), color=scale.to_rgba(alpha))
right.set(xlabel="$t$", ylabel="$x(t)$")
pp.colorbar(scale, right, label=r"$\alpha$")
pp.number_panels([left, right])
print("saved", pp.save(fig, "figures/plotify_lines"))

# two heatmaps with a shared color scale
x, y = np.linspace(0.33, 0.63, 41), np.linspace(0.24, 0.45, 31)
xx, yy = np.meshgrid(x, y, indexing="ij")
data = [np.exp(-width * ((xx - 0.45)**2 + (yy - 0.33)**2)) for width in (500, 900)]
for array in data:
    array[array < 1e-3] = 0             # never solved: light grey
    array[xx + yy > 1] = np.nan         # not a valid point: empty
norm = pp.make_norm(*data, log=True)

fig, axes = pp.subplots(1, 2, aspect=0.38)
for axis, array, alpha in zip(axes, data, (4.1, 4.5)):
    img = pp.heatmap(axis, array, pp.grid_extent(x, y), norm)
    axis.set(xlabel="$r_1$", ylabel="$r_2$")
    pp.panel_label(axis, fr"$\alpha = {alpha}$", "top right")
pp.hide_inner(axes)
pp.colorbar(img, axes[-1], label=r"$\langle p \rangle$")
print("saved", pp.save(fig, "figures/plotify_maps"))
