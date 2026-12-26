#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Fits for the runtime C(N) along the critical line, from power law to exponential.

Each point r3 is described by  C = exp(a) N^p exp(b N),  with b >= 0 and N in units of N_SCALE.
The exponential overtakes the power law at  N* = p / b  (where both contribute equally to
d log C / d log N).

 - fit_point   : a, p and b for a single point
 - fit_critical: all points together, with  b(r3) = B (r3 - r*)^nu  above r*, and b = 0 below

Both are weighted least squares fits of log(C). For given r* and nu, the combined fit is linear in
all other parameters, so only r* and nu are searched for. All errors are standard errors. If the
model does not describe the data within the errors (chi2 / dof > 1), they are increased by
sqrt(chi2 / dof).
"""

from types import SimpleNamespace

import numpy as np
from scipy.optimize import least_squares

N_SCALE = 1000


def covariance(matrix, chi2, dof):
    """matrix: derivative of prediction / error with respect to the parameters"""
    return np.linalg.pinv(matrix.T @ matrix) * max(1, chi2 / dof)


def fit_point(n, cost, error, exponential=True):
    """error: standard error of the cost; exponential=False: only the power law (b = 0)"""
    x = np.asarray(n) / N_SCALE
    weight = cost / error                                       # 1 / error of log(cost)
    matrix = np.column_stack([np.ones(len(x)), np.log(x), x]) * weight[:, None]
    target = np.log(cost) * weight
    params = np.append(np.linalg.lstsq(matrix[:, :2], target, rcond=None)[0], 0)
    size = 2
    if exponential:
        full = np.linalg.lstsq(matrix, target, rcond=None)[0]
        params = full if full[2] > 0 else params                # b = 0 is the best fit if b >= 0
        size = 3
    a, p, b = params
    chi2, dof = np.sum((matrix @ params - target)**2), len(x) - size
    cov = np.zeros((3, 3))
    cov[:size, :size] = covariance(matrix[:, :size], chi2, dof)
    a_err, p_err, b_err = np.sqrt(np.diag(cov))
    n_star, n_star_err = np.inf, np.nan
    if b > 0:
        gradient = np.array([0, 1 / b, -p / b**2])
        n_star, n_star_err = N_SCALE * p / b, N_SCALE * np.sqrt(gradient @ cov @ gradient)
    return SimpleNamespace(a=a, p=p, b=b, a_err=a_err, p_err=p_err, b_err=b_err, n_star=n_star,
                           n_star_err=n_star_err, chi2=chi2, dof=dof)


def fit_critical(r3, n, cost, error):
    """All arguments are arrays with one entry per measured point (r3, N)"""
    points, index = np.unique(r3, return_inverse=True)
    x = n / N_SCALE
    weight = cost / error
    target = np.log(cost) * weight
    # columns: a and p for each r3, then B
    single = (index[:, None] == np.arange(len(points))) * weight[:, None]
    fixed = np.hstack([single, single * np.log(x)[:, None]])

    def solve(theta):
        r_star, nu = theta
        last = np.maximum(r3 - r_star, 0)**nu * x * weight
        matrix = np.column_stack([fixed, last])
        params = np.linalg.lstsq(matrix, target, rcond=None)[0]
        return matrix, params, matrix @ params - target

    # coarse search first, to avoid local minima
    starts = [(r_star, nu) for r_star in np.linspace(points[0], points[-3], 25)
              for nu in np.linspace(0.6, 2.6, 11)]
    start = min(starts, key=lambda theta: np.sum(solve(theta)[2]**2))
    fit = least_squares(lambda theta: solve(theta)[2], start, x_scale=(1e-3, 0.1),
                        bounds=([points[0] - 0.05, 0.1], [points[-1], 5]))
    r_star, nu = fit.x
    matrix, params, residual = solve(fit.x)
    a, p, scale = np.split(params, [len(points), 2 * len(points)])
    scale = scale.item()

    # derivatives with respect to r* and nu, for the errors
    above = np.maximum(r3 - r_star, 1e-300)
    b_term = scale * above**nu * x * weight * (r3 > r_star)
    matrix = np.column_stack([matrix, -nu / above * b_term, np.log(above) * b_term])
    chi2, dof = np.sum(residual**2), len(target) - matrix.shape[1]
    errors = np.sqrt(np.diag(covariance(matrix, chi2, dof)))
    return SimpleNamespace(r3=points, a=a, p=p, scale=scale, r_star=r_star, nu=nu,
                           r_star_err=errors[-2], nu_err=errors[-1], chi2=chi2, dof=dof,
                           b=lambda r: scale * np.maximum(r - r_star, 0)**nu)
