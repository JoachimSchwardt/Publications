#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RSbarriers project: the runtime of TSAT changes from a power law to exponential growth"""

import numpy as np

from common import figure, load_csv, load_npz, pp, select
from runs import grid, groups
from scaling import N_SCALE, fit_critical, fit_point

MAX_CAPPED = 0.1    # above, the average depends too much on the shape of the distribution


def load():
    """Without the points where more than MAX_CAPPED of the runs did not finish"""
    data = load_csv("rs_critical_runtime")
    keep = data["capped"] <= MAX_CAPPED * data["runs"]
    dropped = {key : column[~keep] for key, column in data.items()}
    for r3, n, capped, runs in zip(*(dropped[key] for key in ("r3", "n", "capped", "runs"))):
        print(f"dropped r3 = {r3}, N = {n}: {capped} of {runs} runs did not finish")
    return {key : column[keep] for key, column in data.items()}


def fit(data):
    result = fit_critical(data["r3"], data["n"], data["flips"], data["error"])
    print(f"r3* = {result.r_star:.4f} +- {result.r_star_err:.4f}, "
          f"nu = {result.nu:.2f} +- {result.nu_err:.2f}, B = {result.scale:.3g}, "
          f"chi2 / dof = {result.chi2 / result.dof:.2f}")
    return result


@figure
def rs_transition():
    """Exponential rate b, and size N* where the exponential overtakes the power law"""
    data = load()
    critical = fit(data)
    points = []
    for r3 in critical.r3:
        d = select(data, r3=r3)
        points.append(fit_point(d["n"], d["flips"], d["error"]))
    b, b_err, n_star, n_star_err = (np.array([getattr(point, key) for point in points])
                                    for key in ("b", "b_err", "n_star", "n_star_err"))

    r = np.linspace(critical.r3[0], critical.r3[-1], 1001)
    wide = pp.figsize()[0] > 4
    fig, (left, right) = pp.subplots(1, 2, aspect=0.42 if wide else 0.62)
    left.errorbar(critical.r3, b, b_err, fmt="o", c="C0")
    left.plot(r, critical.b(r), c="C1")
    left.set(xlabel="$r_3$", ylabel=r"$10^3\,b$")

    resolved = b > 2 * b_err
    right.errorbar(critical.r3[resolved], n_star[resolved], n_star_err[resolved], fmt="o", c="C0",
                   label="individual fits")
    above = r > critical.r_star
    curve = N_SCALE * np.interp(r, critical.r3, critical.p)[above] / critical.b(r[above])
    right.plot(r[above], curve, c="C1", label="combined fit")
    right.set(xlabel="$r_3$", ylabel=r"$N^\ast$", yscale="log",
              ylim=(n_star[resolved].min() / 2, n_star[resolved].max() * 4), xlim=left.get_xlim())
    for axis in (left, right):
        axis.axvline(critical.r_star, ls="--", c="0.5", lw=0.8, zorder=0,
                     label=fr"$r_3^\ast = {critical.r_star:.4f}$")
    right.legend(loc="upper right")
    pp.number_panels((left, right), "top left")
    return fig


@figure
def rs_runtime():
    """Average runtime for all r3 with the combined fit. Open symbols: some runs were capped"""
    data = load()
    critical = fit(data)
    scale = pp.color_scale(critical.r3)
    fig, axis = pp.subplots()
    for r3, a, p in zip(critical.r3, critical.a, critical.p):
        d = select(data, r3=r3)
        color = scale.to_rgba(r3)
        n = np.geomspace(d["n"].min(), d["n"].max(), 200)
        axis.plot(n, np.exp(a + critical.b(r3) * n / N_SCALE) * (n / N_SCALE)**p, c=color, lw=0.7)
        axis.errorbar(d["n"], d["flips"], d["error"], fmt="none", c=color, lw=0.7)
        axis.scatter(d["n"], d["flips"], s=7, ec=color, lw=0.7, zorder=3,
                     fc=np.where((d["capped"] > 0)[:, None], (1, 1, 1, 1), color))
    axis.set(xscale="log", yscale="log", xlabel="$N$", ylabel=r"$\langle\mathrm{flips}\rangle$")
    pp.colorbar(scale, axis, label="$r_3$")
    return fig


@figure
def rs_scaling_plane():
    """Exponent p where the runtime is a power law for all measured N, and rate b where the
    exponential takes over. Grey: the error is too large to tell. White: r3 < 0"""
    data = load_npz("rs_plane_runtime")
    keep = (data["capped"] <= MAX_CAPPED * data["runs"]) & (data["error"] > 0)
    data = {key : column[keep].astype(float) for key, column in data.items()}
    rows = []
    for (r1, r2), d in groups(data, "r1", "r2"):
        power, rate = np.nan, np.nan
        if len(d["n"]) >= 5:
            point = fit_point(d["n"], d["flips"], d["error"])
            if point.b > 3 * point.b_err and point.n_star < d["n"].max():
                rate = point.b / N_SCALE
            else:
                point = fit_point(d["n"], d["flips"], d["error"], exponential=False)
                power = point.p if point.p_err < 0.1 else np.nan
        rows.append((r1, r2, power, rate))
    r1, r2, power, rate = np.array(rows).T
    x, y, power = grid(r1, r2, power)
    rate = grid(r1, r2, rate)[2]
    print(f"power law at {np.isfinite(power).sum()} points, exponential at "
          f"{np.isfinite(rate).sum()}, unclear at {sum(np.isnan(row[2:]).all() for row in rows)}")

    powers = pp.color_scale((1, 2.5), "Blues", start=0.25)
    rates = pp.color_scale((3e-4, 1e-2), "YlOrRd", log=True, start=0.15)
    image = np.full((*power.shape, 4), pp.mpl.colors.to_rgba("#dddddd"))
    image[np.add.outer(x, y) > 1 + 1e-4] = 1
    for scale, values in ((powers, power), (rates, rate)):
        valid = np.isfinite(values)
        image[valid] = scale.to_rgba(values[valid])
    fig, axis = pp.subplots(fraction=1 if pp.figsize()[0] < 4 else 0.7, aspect=0.95)
    axis.imshow(image.swapaxes(0, 1), origin="lower", extent=pp.grid_extent(x, y),
                interpolation="nearest")
    axis.set(xlabel="$r_1$", ylabel="$r_2$")
    pp.colorbar(powers, axis, label="$p$", extend="both", pad=0.03)
    pp.colorbar(rates, axis, label="$b$", extend="both", pad=0.03)
    return fig
