#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Average runtime if some of the runs were stopped at a cap, before they found a solution.

All that is known about such a run is t > cap. Counting it as t = cap gives an average that is
too low, and leaving it out is even worse. Instead, we fit a lognormal distribution to all runs of
this point (maximum likelihood, where a capped run contributes the probability of t > cap), and
count each capped run as E[t | t > cap] of this distribution. Finished runs keep their value, so
nothing changes for points without capped runs.

Why lognormal: we took points without capped runs, capped them artificially at a lower value,
and compared the estimate to the true average. At the critical line with 5% capped runs, the
median result is 95% of the true average. It is 77% if capped runs count as the cap, and 81% with
an exponential distribution. For 12% capped runs these numbers are 92%, 62% and 71%.
"""

import numpy as np
from scipy.special import log_ndtr

LOG_2PI = np.log(2 * np.pi)


def fit_lognormal(count, total, squares, capped, log_cap, steps=200):
    """Maximum likelihood (mu, sigma) of log(t) with the EM algorithm. All arguments can be
    arrays, to fit many samples at once.

    count, total, squares: number, sum and sum of squares of log(t) for the finished runs
    capped: number of capped runs
    """
    mu = (total + capped * log_cap) / (count + capped)
    sigma = np.sqrt((squares + capped * log_cap**2) / (count + capped) - mu**2)
    for _ in range(steps):
        z = (log_cap - mu) / sigma
        hazard = np.exp(-z**2 / 2 - LOG_2PI / 2 - log_ndtr(-z))
        mean = mu + sigma * hazard                                  # E[log t | t > cap]
        square = mu**2 + sigma**2 + sigma * hazard * (log_cap + mu) # E[(log t)^2 | t > cap]
        mu = (total + capped * mean) / (count + capped)
        sigma = np.sqrt((squares + capped * square) / (count + capped) - mu**2)
    return mu, sigma


def mean_runtime(runtimes, cap, samples=1000, seed=0):
    """Returns (average, relative standard error). With capped runs, the error comes from
    bootstrap samples, which include the uncertainty of the lognormal fit"""
    runtimes = np.asarray(runtimes, dtype=float)
    size = len(runtimes)
    capped = runtimes >= cap
    if not capped.any():
        average = runtimes.mean()
        return average, runtimes.std(ddof=1) / average / np.sqrt(size)

    # the first row contains the measured runs, the others are bootstrap samples
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(size, np.full(size, 1 / size), samples)
    weights = np.vstack([np.ones(size), weights])
    finished = weights[:, ~capped]
    logs = np.log(runtimes[~capped])
    n_capped = weights[:, capped].sum(axis=1)
    mu, sigma = fit_lognormal(finished.sum(axis=1), finished @ logs, finished @ logs**2,
                              n_capped, np.log(cap))
    z = (np.log(cap) - mu) / sigma
    beyond = np.exp(mu + sigma**2 / 2 + log_ndtr(sigma - z) - log_ndtr(-z))   # E[t | t > cap]
    averages = (finished @ runtimes[~capped] + n_capped * beyond) / size
    return averages[0], np.log(averages[1:]).std()
