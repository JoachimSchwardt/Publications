#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Feb 26 17:21:18 2024

@author: ag_budich1
"""

import numpy as np
from time import perf_counter as pc
from scipy.optimize import minimize, curve_fit
from scipy.integrate import odeint
import ell_toolkit as tlk
import ell_gf as gf


def find_iterable_argument(args):
    for indx, arg in enumerate(args):
        if isinstance(arg, (np.ndarray, list)):    # find the (assumed only) iterable argument
            iter_arg = arg                         # (e.g. 'beta' is array-like and others scalar)
            iter_indx = indx
            break
    return iter_arg, iter_indx

def get_modified_iterable_argument(args, indx):
    args_i = []
    for arg in args:
        if isinstance(arg, (np.ndarray, list)):
            args_i.append(arg[indx])
        else:
            args_i.append(arg)
    return args_i


def get_energies(green, omega_vals=None):
    """(green, omega) -> (energies)"""
    if omega_vals is None:
        if green.ndim == 4:
            omega_vals = np.zeros(green.shape[1])
        elif green.ndim == 3:
            omega_vals = np.array([0])
        else:
            raise ValueError(f"No default omega values for GF of shape {green.shape}")
    hamilton = tlk.hamilton_from_green(omega_vals, green)
    if hamilton.ndim == 4:
        energies = np.array([[tlk.eigenvalues_2x2(hamilton[i_k, i_w])
                              for i_k in range(hamilton.shape[0])]
                             for i_w in range(hamilton.shape[1])])
    elif hamilton.ndim == 3:
        energies = np.array([tlk.eigenvalues_2x2(hamilton[i_k])
                             for i_k in range(hamilton.shape[0])])
    elif hamilton.ndim == 2:
        energies = tlk.eigenvalues_2x2(hamilton)
    else:
        raise ValueError(f"{hamilton.ndim = } not supported for conversion to eigenvalues")
    return np.squeeze(energies)

def get_energies_from_heff(h_eff):
    return np.array([tlk.eigenvalues_2x2(h_eff[i]) for i in range(h_eff.shape[0])])

def energies_to_ep_size(energies):
    """(E_+, E_-) -> (ep_delta, ep_offset)"""
    ep_delta = np.abs((energies[1] - energies[0]).imag) / 2
    ep_offset = np.mean(energies)
    return ep_delta, ep_offset

def ep_search(green_function, k_min=0, k_max=1, omega=0, args=None,
              ktol=1e-4, etol=1e-15, max_iter=80, verbose=False):
    """Search for the EP using interval splitting"""
    ktol_old = ktol     # back etol to recover from clamping (difficulties if given ktol < 1e-15)
    etol_old = etol
    def energy_function(k_val):
        green = green_function([k_val], [omega], *args)
        energies = get_energies(green, [omega])
        return energies

    e1_min, e2_min = energy_function(k_min)
    e1_max, e2_max = energy_function(k_max)
    if np.abs(e1_min.real) > np.max([etol, 1e-15]) or np.abs(e1_max.real) < np.max([etol, 1e-15]):
        raise ValueError("EP is not within initial bounds!")
    for i in range(max_iter):
        k_mean = (k_min + k_max) / 2
        if ktol < 1e-15:
            if k_max > 1e-8:
                ktol = 1e-15
            else:
                ktol = ktol_old
        if etol < 1e-15:
            if k_max > 1e-8:
                etol = 1e-15
            else:
                etol = etol_old
        if (k_max - k_min) < ktol:
            if verbose:
                print(f"Iteration {i} for {args=}")
            return k_mean
        e1_mean, e2_mean = energy_function(k_mean)
        if np.abs(e1_mean.real) < etol:
            k_min = k_mean
        else:
            k_max = k_mean
    print(f"Warning: Error tolerance {ktol:.2e} not achieved in {max_iter} iterations. "
          f"Final uncertainty approximately {k_max - k_min:.2e}.")
    return k_mean

def ep_search_iter(green_function, k_min=0, k_max=1, omega=0, args=None, verbose=False,
                   ktol=1e-5, etol=1e-15, max_iter=80, initial_buffer=1, ep_retry_buffer=30):
    """(gf, k_min, k_max, omega, args) -> (k_ep)"""
    iter_arg, _ = find_iterable_argument(args)
    k_epv = np.zeros(len(iter_arg))
    for k_epi in range(k_epv.size):
        args_i = get_modified_iterable_argument(args, k_epi)
        ep_in_bounds = False
        ep_retry_ctr = 0
        while not ep_in_bounds:
            try:
                k_ep = ep_search(green_function, k_min, k_max, omega, args_i, ktol, etol, max_iter, verbose)
                ep_in_bounds = True
            except ValueError:
                if verbose:
                    print(f"Warning: EP not in bounds [{k_min = :.3e}, {k_max = :.3e}] at indx {k_epi}, "
                          f"retrying with larger bounds ({args_i = })")
                k_min /= 2
                k_max *= 2
                ep_retry_ctr += 1
            if ep_retry_ctr >= ep_retry_buffer:
                raise RuntimeError(f"EP retry buffer overrun at {args_i = }")
        k_epv[k_epi] = k_ep
        # if k_epi == 0:
        #     k_min = k_ep * (1 - initial_buffer)
        #     k_max = k_ep * (1 + initial_buffer)
        # else:
        #     delta_k = k_epv[k_epi] - k_epv[k_epi-1]
        #     k_min, k_max = sorted([k_ep * (1 - np.sign(delta_k)*initial_buffer), k_ep + 2*delta_k])
        k_min = 0
        k_max = k_ep * (1 + initial_buffer)
        if k_epi % 50 == 0:
            print(f"Finished iteration {k_epi}")
    return k_epv

def ep_size_iter(green_function, omega=0, args=None, **kwargs):
    iter_arg, _ = find_iterable_argument(args)
    ep_deltav = np.zeros(len(iter_arg))                    # imaginary energy gap of EP at k=0
    ep_offsetv = np.zeros(len(iter_arg), dtype=complex)    # average value of the two branches
    for epi in range(ep_deltav.size):
        args_i = get_modified_iterable_argument(args, epi)
        green = green_function([0], omega, *args_i, **kwargs)
        energies = get_energies(green)
        if np.any(np.imag(energies) > 0):
            print("Warning: Positive imaginary part in energy eigenvalue at {args_i = }")
        ep_deltav[epi], ep_offsetv[epi] = energies_to_ep_size(energies)
        if epi % 50 == 10:
            print(f"Finished iteration {epi}")
    return ep_deltav, ep_offsetv

def ep_size_num(u_a_num, u_b_num=None, N=None):
    """(u_a, u_b) -> (ep_delta, ep_offset)"""
    u_a_num = np.asarray(u_a_num)
    if u_b_num is None:
        u_b_num = np.zeros_like(u_a_num)
    u_b_num = np.asarray(u_b_num)
    ep_deltav = []
    ep_offsetv = []
    for (u_a_val, u_b_val) in zip(u_a_num, u_b_num):
        k_vals, omega_vals, _, h_eff = gf.green_numeric(u_a_val, u_b_val, N)
        energies = tlk.eigenvalues_2x2(h_eff[k_vals.size//2, omega_vals.size//2])
        ep_delta, ep_offset = energies_to_ep_size(energies)
        ep_deltav.append(ep_delta)
        ep_offsetv.append(ep_offset)
    return ep_deltav, ep_offsetv

def get_weights(x_vals, decay=0, exponent=4):
    return 1 / (1 + decay * x_vals**exponent)

def get_weight_func(decay=50, exponent=4):
    def getter(x_vals):
        return get_weights(x_vals, decay, exponent)
    return getter

def ll_par_fit(energies_num, k_vals, omega=0, K=0.7, g=0, beta=5, alpha=None, w=np.pi, a=1,
               num_params={"mmax" : 5, "mmaxp" : 5, "lmax" : 3, "numkp" : 48},
               weight_func=get_weights, mute_ptr_warnings=False):
    """Fit the LL PT EP to given numerical data -> (K, v, g)"""
    bounds_K = (0.3, 1 - 5e-3)
    bounds_v = (0.1, 10)
    bounds_g = (0, np.inf)
    bounds_beta = (0.5, 15)
    if beta is None:
        beta = 5
        fixed_beta = False
        bounds = [bounds_K, bounds_v, bounds_g, bounds_beta]
    else:
        fixed_beta = True
        bounds = [bounds_K, bounds_v, bounds_g]
    diff = np.abs(np.diff(energies_num[:, 0].real))
    try:
        argmin = next(i for i, value in enumerate(diff) if value < diff[0] / 10)
    except StopIteration:
        argmin = np.argmin(diff)
    if argmin < 4:
        raise IndexError("Probably energy window too narrow to extract v")
    v = diff[argmin - 2] / np.abs(k_vals[argmin - 1] - k_vals[argmin - 2])
    k_max = np.abs(k_vals[argmin - 4]) + 1e-2
    indx = tlk.arg_restrict(k_vals, -k_max, k_max)
    k_vals = k_vals[indx]
    energies_num = energies_num[indx]

    indx_center = np.where(np.abs(k_vals) < 1e-8)[0][0]
    ep_delta, ep_offset = energies_to_ep_size(energies_num[indx_center])
    # if ep_delta > 1e-5:
    #     g = 3
    # def local_minimizer(x):
    #     K, g = x
    #     w_val = tlk.get_w(w, alpha, beta, v)
    #     args = (beta, [K], v, g, a, w_val, num_params)
    #     [ep_delta_val], [ep_offset_val] = ep_size_iter(gf.green_perturbative, args=args,
    #                                                    mute_ptr_warnings=mute_ptr_warnings)
    #     return np.abs(ep_delta_val - ep_delta)**2 + np.abs(ep_offset_val - ep_offset)**2
    # result = minimize(local_minimizer, [K, g], bounds=[bounds_K, bounds_g],
    #                   tol=1e-8, method="SLSQP")
    # K, g = result.x
    # print(f"LL par fit: Local Optimization -> {K = :.4f}, {v = :.3f}, {g = :.2e}, {k_max = :.3f}")
    # print(f"LL par fit: Least squares error {result.fun : .2e} after {result.nit} iterations")

    energies_num_real_max = np.max(energies_num.real, axis=1)
    energies_num_imag_max = np.max(energies_num.imag, axis=1)
    energies_num_real_min = np.min(energies_num.real, axis=1)
    energies_num_imag_min = np.min(energies_num.imag, axis=1)
    weights = weight_func(k_vals * a)
    def global_minimizer(x):
        if fixed_beta:
            K, v, g = x
            beta_val = beta
        else:
            K, v, g, beta_val = x
        w_val = tlk.get_w(w, alpha, beta_val, v)
        args = (beta_val, K, v, g, a, w_val, num_params)
        green = gf.green_perturbative(k_vals, omega, *args, mute_ptr_warnings=mute_ptr_warnings)
        energies = get_energies(green, omega)
        energies_real_max = np.max(energies.real, axis=1)
        energies_imag_max = np.max(energies.imag, axis=1)
        energies_real_min = np.min(energies.real, axis=1)
        energies_imag_min = np.min(energies.imag, axis=1)
        abs_diff_sqr_real_max = np.abs(energies_real_max - energies_num_real_max)**2
        abs_diff_sqr_imag_max = np.abs(energies_imag_max - energies_num_imag_max)**2
        abs_diff_sqr_real_min = np.abs(energies_real_min - energies_num_real_min)**2
        abs_diff_sqr_imag_min = np.abs(energies_imag_min - energies_num_imag_min)**2
        abs_diff_sqr = (abs_diff_sqr_real_max + abs_diff_sqr_imag_max
                        + abs_diff_sqr_real_min + abs_diff_sqr_imag_min)
        return np.sum(abs_diff_sqr * weights)
    indx = np.abs(k_vals) <= 1/2
    indx4 = np.concatenate((indx, indx, indx, indx))
    ydata = np.concatenate((energies_num_real_max, energies_num_imag_max,
                            energies_num_real_min, energies_num_imag_min))
    def fit(k, K, v, g):
        w_val = tlk.get_w(w, alpha, beta, v)
        args = (beta, K, v, g, a, w_val, num_params)
        green = gf.green_perturbative(k, omega, *args, mute_ptr_warnings=mute_ptr_warnings)
        energies = get_energies(green, omega)
        res = np.concatenate((np.max(energies.real, axis=1), np.max(energies.imag, axis=1),
                              np.min(energies.real, axis=1), np.min(energies.imag, axis=1)))
        return res
    if fixed_beta:
        result = minimize(global_minimizer, [K, v, g], bounds=bounds, tol=1e-8, method="SLSQP")
        K, v, g = result.x
    else:
        result = minimize(global_minimizer, [K, v, g, beta], bounds=bounds, tol=1e-8, method="SLSQP")
        K, v, g, beta = result.x
    print(f"LL par fit: Global Optimization -> {K = :.4f}, {v = :.3f}, {g = :.2e}, {beta = :.3f}")
    print(f"LL par fit: Least squares error {result.fun : .2e} after {result.nit} iterations")
    print(result)
    if fixed_beta:
        par, cov = curve_fit(fit, k_vals[indx], ydata[indx4], p0=(K,v,g))
        K, v, g = par
        return K, v, g, beta, cov
    return K, v, g, beta

def ll_par_fit_gf(green_num, k_vals, omega=0, K=0.7, g=0, beta=5, vf=0.5, alpha=None, w=np.pi, a=1,
                  num_params={"mmax" : 5, "mmaxp" : 5, "lmax" : 3, "numkp" : 48},
                  weight_func=get_weight_func(5, 2), mute_ptr_warnings=False):
    """Fit the LL PT GF to given numerical data -> (K, v, g)
    green_num must be in LR-basis and be 3d (i.e. frequency already selected)"""
    weights = weight_func(k_vals)
    def func_g0(x):
        K, v = x
        w_mod = tlk.get_w(w, alpha, beta, v)
        green = gf.green_perturbative(k_vals, [omega], beta, K=K, v=v, w=w_mod, order=0)
        error = np.abs(green[:, 0, 0, 0] - green_num[:, 0, 0])
        return np.sum(error * weights)
    result = minimize(func_g0, [K, vf], bounds=[(0.3, 1.0), (0.01, 100)], tol=1e-8, method="SLSQP")
    K, v = result.x
    print(f"LL par fit: G0 Optimization -> {K = :.4f}, {v = :.3f}")
    print(f"LL par fit: Least squares error {result.fun : .2e} after {result.nit} iterations")

    def func_g1(x):
        [g] = x
        w_mod = tlk.get_w(w, alpha, beta, v)
        green = gf.green_perturbative(k_vals, [omega], beta, K=K, v=v, g=g, w=w_mod, order=1,
                                      mute_ptr_warnings=mute_ptr_warnings)
        error = np.abs(green[:, 0, 0, 1] - green_num[:, 0, 1])
        return np.sum(error * weights)
    result = minimize(func_g1, [g], tol=1e-8, method="SLSQP")
    [g] = result.x
    print(f"LL par fit: G1 Optimization -> {g = :.3e}")
    print(f"LL par fit: Least squares error {result.fun : .2e} after {result.nit} iterations")
    def fit(k, K, v):
        w_mod = tlk.get_w(w, alpha, beta, v)
        green = gf.green_perturbative(k_vals, [omega], beta, K=K, v=v, g=g, w=w_mod, order=1,
                                      mute_ptr_warnings=mute_ptr_warnings)
        return reduce_complex_array(green[:, 0, 0, 1])
    indx = np.abs(k_vals) <= 1/2
    indx2 = np.append(indx, indx)
    ydata = reduce_complex_array(green_num[:, 0, 1])
    par, cov = curve_fit(fit, k_vals[indx], ydata[indx2], p0=(K,v,g))
    print(par, cov)
    K, v, g = par
    return K, v, g, cov

def ll_par_fit_fpt(energies_fpt, k_vals, omega=0, K=0.7, g=0, beta=5, v=0.5, alpha=None,
                      w=None, a=1, num_params={"mmax" : 5, "mmaxp" : 5, "lmax" : 3, "numkp" : 48},
                      mute_ptr_warnings=False):
    """Fit the LL PT GF to given FPT data -> (K, v, g) [WIP: Fit not working properly]"""
    def get_energies(k_vals, omega, beta, K, v, g):
        w_mod = tlk.get_w(w, alpha, beta, v)
        green = gf.green_perturbative(k_vals, omega, beta, K, v, g, a, w_mod, num_params)
        h_eff = tlk.hamilton_from_green(omega, green)
        energies = get_energies_from_heff(h_eff[:,0])
        energies = tlk.contiguous_arrays(energies)
        return energies
    def fit(k, K, v, g):
        energies = get_energies(k_vals, omega, beta, K, v, g)
        return reduce_complex_array(np.concatenate((energies[:, 0], energies[:, 1])))
    ydata = reduce_complex_array(np.concatenate((energies_fpt[:, 0], energies_fpt[:, 1])))
    par, cov = curve_fit(fit, k_vals, ydata, p0=(K,v,g))
    print(par, cov)
    K, v, g = par
    return K, v, g, cov

def ll_par_ua_eq_ub_gf(u_a=0.8, beta=1, K=0.7, v=0.5, w=np.pi, alpha=None,
                       weight_func=get_weight_func(5, 2)):
    """estimate the LL parameters for given (u_a==u_b) -> (K, v)
    if 'alpha' is 'None' use the given 'w', else 'alpha' takes precedence and 'w = w(alpha)'."""
    k_num, omega_num, green_num, _ = gf.green_numeric(u_a, u_a, beta=beta)
    green_num_lr = tlk.basis_ab_to_lr(green_num)
    weights = weight_func(k_num)
    def function(x):
        K, v = x
        w_mod = tlk.get_w(w, alpha, beta, v)
        green = gf.green_perturbative(k_num, [0], beta, K=K, v=v, w=w_mod, order=0)
        error = np.abs(green[:, 0, 0, 0] - green_num_lr[:, omega_num.size//2, 0, 0])
        return np.sum(error * weights)
    result = minimize(function, [K, v], bounds=[(0.3, 1-5e-3), (0.01, 100)], tol=1e-8, method="SLSQP")
    K, v = result.x
    print(f"LL par fit: Global Optimization -> {K = :.4f}, {v = :.3f}")
    def fit(k, K, v):
        w_mod = tlk.get_w(w, alpha, beta, v)
        green = gf.green_perturbative(k, [0], beta, K=K, v=v, w=w_mod, order=0)
        return reduce_complex_array(green[:,0,0,0])
    indx = np.abs(k_num) <= 1/2
    indx2 = np.append(indx, indx)
    ydata = reduce_complex_array(green_num_lr[:, omega_num.size//2, 0, 0])
    par, cov = curve_fit(fit, k_num[indx], ydata[indx2], p0=(K,v))
    print(par, cov)
    K, v = par
    return K, v, tlk.get_w(w, alpha, beta, v), cov

def fit2(energies_fit, k_vals, beta=1, K=1.1, v=0.5, g=0, num_params=None, w=None, alpha=2, omega=0,
        K_MAX=3, K_MIN=0.1, K_EPS=1e-4, atol=1e-4, MAX_ITER=50):
    if num_params is None:
        num_params = gf.get_num_params()
    if K > 1.0:
        K_low = 1 + K_EPS
        K_high = K_MAX
    elif K < 1.0:
        K_high = K_MIN
        K_low = 1 - K_EPS
    K_mid = K
    def get_e(k=0, K=1, v=0.5, g=0):
        order = int(g != 0)
        green = gf.green_perturbative(k, omega, beta, K, v, g, w=tlk.get_w(w, alpha, beta, v),
                                      num_params=num_params, order=order)
        energies = get_energies(green, omega)
        return energies
    def energies_to_ep_size(energies):
        return energies[0].imag + energies[1].imag, np.abs(energies[0].imag - energies[1].imag)
    e_fit = energies_to_ep_size(energies_fit[k_vals == 0.0][0])
    def fit_K(e_fit, low, mid, high):
        de_low = energies_to_ep_size(get_e(K=low, v=v, g=g))[0] - e_fit[0]
        de_high = energies_to_ep_size(get_e(K=high, v=v, g=g))[0] - e_fit[0]
        for _ in range(MAX_ITER):
            de_mid = energies_to_ep_size(get_e(K=mid, v=v, g=g))[0] - e_fit[0]
            if de_low < 0 or de_high > 0:
                raise ValueError("K bounds insufficient to fit data")
            if de_mid > 0:
                low = mid
                de_low = de_mid
                mid = (mid + high) / 2
            elif de_mid < 0:
                high = mid
                de_high = de_mid
                mid = (mid + low) / 2
            if np.abs(high - low) < atol:
                return mid
        print(f"Warning: Tolerance {atol:.3e} not reached for K in {MAX_ITER} iterations "
              f"(final error {de_mid:.3e})")
        return mid
    def fit_g(e_fit, mid, factor=1.5):
        if mid == 0:
            mid = 1e-4
        low = 0
        high = factor * mid
        de_low = e_fit[1] - energies_to_ep_size(get_e(K=K, v=v, g=low))[1]
        de_high = e_fit[1] - energies_to_ep_size(get_e(K=K, v=v, g=high))[1]
        for _ in range(MAX_ITER):
            de_mid = e_fit[1] - energies_to_ep_size(get_e(K=K, v=v, g=mid))[1]
            if de_mid < 0 and de_low > 0:
                high = mid
                de_high = de_mid
                mid = (mid + low) / 2
            elif de_high < 0 and de_mid > 0:
                low = mid
                de_low = de_mid
                mid = (mid + high) / 2
            elif de_mid > 0 and de_high > 0:
                low = mid
                de_low = de_mid
                high = factor * high
                de_high = e_fit[1] - energies_to_ep_size(get_e(K=K, v=v, g=high))[1]
                mid = (low + high) / 2
            else:
                raise ValueError(f"DEBUG: {de_low > 0 = }, {de_mid > 0 = }, {de_high > 0 = }")
            if np.abs(high - low) < atol:
                return mid
        print(f"Warning: Tolerance {atol:.3e} not reached for g in {MAX_ITER} iterations "
              f"(final error {de_mid:.3e})")
        return mid
    def fit_v(e_fit, k_fit, mid, factor=0.05):
        low = mid * (1 - factor)
        high = mid * (1 + factor)
        slope_fit = np.diff(e_fit)[0] # / np.diff(k_fit) delta_k is the same anyway
        def get_error(e_fit, v_val):
            slope = np.diff(np.max(get_e(k_fit, K=K, v=v_val, g=g).real, axis=1))[0]
            return slope_fit - slope
            # return np.sum(e_fit - np.max(get_e(k_fit, K=K, v=v_val, g=g).real, axis=1))
        de_low = get_error(e_fit, low)
        de_high = get_error(e_fit, high)
        for _ in range(MAX_ITER):
            de_mid = get_error(e_fit, mid)
            if de_low < 0:
                high = mid
                mid = low
                de_high = de_mid
                low = low * (1 - factor)
                de_low = get_error(e_fit, low)
            elif de_high > 0:
                low = mid
                mid = high
                de_low = de_mid
                high = high * (1 + factor)
                de_high = get_error(e_fit, high)
            elif de_low > 0 and de_mid < 0:
                high = mid
                de_high = de_mid
                mid = (low + mid) / 2
            elif de_high < 0 and de_mid > 0:
                low = mid
                de_low = de_mid
                mid = (high + mid) / 2
            else:
                raise ValueError(f"DEBUG: {de_low > 0 = }, {de_mid > 0 = }, {de_high > 0 = }")
            if np.abs(high - low) < atol:
                return mid
        print(f"Warning: Tolerance {atol:.3e} not reached for v in {MAX_ITER} iterations "
              f"(final error {de_mid:.3e})")
        return mid

    K = fit_K(e_fit, K_low, K_mid, K_high)
    g = fit_g(e_fit, g)
    if K > 1:
        K_low = K * 0.9
        K_high = K * 1.1
    else:
        K_low = K * 1.1
        K_high = K * 0.9
    for _ in range(3):
        K = fit_K(e_fit, K_low, K, K_high)
        g = fit_g(e_fit, g)
    K = fit_K(e_fit, K_low, K, K_high)
    v_idx = np.linspace(k_vals.size * 0.8, k_vals.size - 1, 2, dtype=int)
    e_fit_v = np.max(energies_fit.real[v_idx], axis=1)
    k_fit_v = k_vals[v_idx]
    v = fit_v(e_fit_v, k_fit_v, v)
    for _ in range(2):
        K = fit_K(e_fit, K_low, K, K_high)
        v = fit_v(e_fit_v, k_fit_v, v, factor=0.02)
    K = fit_K(e_fit, K_low, K, K_high)
    for _ in range(2):
        g = fit_g(e_fit, g)
        K = fit_K(e_fit, K_low, K, K_high)
        v = fit_v(e_fit_v, k_fit_v, v, factor=0.02)
        K = fit_K(e_fit, K_low, K, K_high)
    print("FIT:", K, v, g)
    return K, v, g

def get_e(k=0, K=1, v=0.5, g=0, omega=0, beta=1, w=None, alpha=2, num_params=None):
    order = int(g != 0)
    green = gf.green_perturbative(k, omega, beta, K, v, g, w=tlk.get_w(w, alpha, beta, v),
                                  num_params=num_params, order=order)
    energies = get_energies(green, omega)
    return energies

def fit_K(e_fit, low, mid, high, v, g, omega, beta, w, alpha, num_params, atol=1e-4, MAX_ITER=50):
    e_low = get_e(K=low, v=v, g=g, omega=omega, beta=beta, w=w, alpha=alpha, num_params=num_params)
    e_high = get_e(K=high, v=v, g=g, omega=omega, beta=beta, w=w, alpha=alpha, num_params=num_params)
    de_low = (energies_to_ep_size(e_low)[1] - e_fit[1]).imag
    de_high = (energies_to_ep_size(e_high)[1] - e_fit[1]).imag
    for _ in range(MAX_ITER):
        e_mid = get_e(K=mid, v=v, g=g, omega=omega, beta=beta, w=w, alpha=alpha, num_params=num_params)
        de_mid = (energies_to_ep_size(e_mid)[1] - e_fit[1]).imag
        # print(de_low, de_mid, de_high)
        # print(low, mid, high)
        # print()
        if de_low < 0 or de_high > 0:
            raise ValueError("K bounds insufficient to fit data")
        if de_mid > 0:
            low = mid
            de_low = de_mid
            mid = (mid + high) / 2
        elif de_mid < 0:
            high = mid
            de_high = de_mid
            mid = (mid + low) / 2
        if np.abs(high - low) < atol:
            return mid
    print(f"Warning: Tolerance {atol:.3e} not reached for K in {MAX_ITER} iterations "
          f"(final error {de_mid:.3e})")
    return mid
def fit_g(e_fit, mid, factor, K, v, omega, beta, w, alpha, num_params, atol=1e-4, MAX_ITER=50):
    if mid == 0:
        mid = 1e-4
    low = 0
    high = factor * mid
    e_low = get_e(K=K, v=v, g=low, omega=omega, beta=beta, w=w, alpha=alpha, num_params=num_params)
    e_high = get_e(K=K, v=v, g=high, omega=omega, beta=beta, w=w, alpha=alpha, num_params=num_params)
    de_low = e_fit[0] - energies_to_ep_size(e_low)[0]
    de_high = e_fit[0] - energies_to_ep_size(e_high)[0]
    for _ in range(MAX_ITER):
        e_mid = e_low = get_e(K=K, v=v, g=mid, omega=omega, beta=beta, w=w, alpha=alpha, num_params=num_params)
        de_mid = e_fit[0] - energies_to_ep_size(e_mid)[0]
        if de_mid < 0 and de_low > 0:
            high = mid
            de_high = de_mid
            mid = (mid + low) / 2
        elif de_high < 0 and de_mid > 0:
            low = mid
            de_low = de_mid
            mid = (mid + high) / 2
        elif de_mid > 0 and de_high > 0:
            low = mid
            de_low = de_mid
            high = factor * high
            de_high = e_fit[0] - energies_to_ep_size(get_e(K=K, v=v, g=high))[0]
            mid = (low + high) / 2
        else:
            raise ValueError(f"DEBUG: {de_low > 0 = }, {de_mid > 0 = }, {de_high > 0 = }")
        if np.abs(high - low) < atol:
            return mid
    print(f"Warning: Tolerance {atol:.3e} not reached for g in {MAX_ITER} iterations "
          f"(final error {de_mid:.3e})")
    return mid
def fit(energies_fit, k_vals, beta=1, K=1.1, v=0.5, g=0, num_params=None, alpha=2, w=None, omega=0,
        K_MAX=3, K_MIN=0.1, K_EPS=1e-4, atol=1e-4, MAX_ITER=0, factor=1.5, mute_ptr_warnings=0,
        G_MAX=np.inf):
    if num_params is None:
        num_params = gf.get_num_params()
    if K > 1.0:
        K_low = 1 + K_EPS
        K_high = K_MAX
    elif K < 1.0:
        K_high = K_MIN
        K_low = 1 - K_EPS
    K_mid = K
    if MAX_ITER:
        e_fit = energies_to_ep_size(energies_fit[k_vals == 0.0][0])
        K = fit_K(e_fit, K_low, K_mid, K_high, v, g, omega, beta, w, alpha, num_params, atol, MAX_ITER)
        g = fit_g(e_fit, g, factor, K, v, omega, beta, w, alpha, num_params, atol, MAX_ITER)
        if K > 1:
            K_low = K * 0.9
            K_high = K * 1.1
        else:
            K_low = K * 1.1
            K_high = K * 0.9
        K = fit_K(e_fit, K_low, K, K_high, v, g, omega, beta, w, alpha, num_params, atol, MAX_ITER)
        print(K, v, g)
    def func(k, K, v, g=0):
        order = (g != 0)
        w_val = tlk.get_w(w, alpha, beta, v)
        args = (beta, K, v, g, 1, w_val, num_params)
        green = gf.green_perturbative(k, omega, *args, order=order,
                                      mute_ptr_warnings=mute_ptr_warnings)
        energies = get_energies(green, omega)
        res = np.concatenate((np.max(energies.real, axis=1), np.max(energies.imag, axis=1),
                              np.min(energies.real, axis=1), np.min(energies.imag, axis=1)))
        return res
    ydata = np.concatenate((np.max(energies_fit.real, axis=1), np.max(energies_fit.imag, axis=1),
                            np.min(energies_fit.real, axis=1), np.min(energies_fit.imag, axis=1)))
    def test_get_error(K, v, g):
        return np.sum(np.abs(ydata - func(k_vals, K, v, g)))
    if MAX_ITER:
        print(f"Initial error: {test_get_error(K, v, g) : .3e}")
    K1, K2 = sorted((K_low, K_high))
    if G_MAX:
        bounds = ([K1, 0.3, 0], [K2, 1.0, G_MAX])
        par, cov = curve_fit(func, k_vals, ydata, p0=(K, v, g), bounds=bounds)
        K, v, g = par
    else:
        bounds = ([K1, 0.3], [K2, 1.0])
        par, cov = curve_fit(func, k_vals, ydata, p0=(K, v), bounds=bounds)
        K, v = par
    print(par, cov)
    print(f"Curve Fit error: {test_get_error(K, v, g) : .3e}")
    print()
    return K, v, g, cov

def fit_gd(func, xdata, ydata, atol=1e-4, etol=1e-4, MAX_ITER=500, pars=(1,), dpars=None,
           factor=0.8):
    """Fit function to data using gradient descent"""
    def get_error(pars):
        """Full error of fit result to data"""
        yres = func(xdata, *pars)
        return yres - ydata
    def get_abs_error(pars):
        """Squared error"""
        return np.mean(np.abs(get_error(pars))**2)
    def get_pars_mod(pars, gradient):
        """Return the modified parameters"""
        pars_mod = np.full((pars.size, pars.size), pars)
        for i in range(pars.size):
            pars_mod[i, i] += gradient[i]
        return pars_mod
    def get_gradient(error, pars_mod):
        """Compute the gradient at the given parameters (negative values point toward zero)"""
        gradient = np.zeros(pars_mod.shape[0])
        for i in range(gradient.size):
            error_mod = get_abs_error(pars_mod[i])
            gradient[i] = error - error_mod
        return gradient
    pars = np.asarray(pars, dtype=float)
    if dpars is None:
        dpars = np.zeros_like(pars)
    dpars = np.asarray(dpars, dtype=float)
    if pars.size != dpars.size:
        raise ValueError("Parameter size must match initial parameter gradient (dpars)")
    gradient_prev = -np.ones(pars.size)
    step = np.ones(pars.size)
    for iteration in range(MAX_ITER):
        error = get_abs_error(pars)
        if error < etol:
            break
        pars_mod = get_pars_mod(pars, dpars)
        gradient = get_gradient(error, pars_mod)
        dpars *= gradient / np.linalg.norm(gradient) * step
        for i in range(step.size):
            if np.sign(gradient[i] * gradient_prev[i]) < 0:
                step[i] *= factor
        pars += dpars
        if np.sum(np.abs(dpars)) < atol:
            break
        if np.sum(np.abs(gradient)) < etol:
            print(f"Warning: Slow progress at {iteration = } ({pars = })")
        print(f"{iteration}: {error = :.3e}, {pars = }, {dpars = }, {gradient = }, {step = }")
        gradient_prev = gradient
    if iteration == MAX_ITER-1:
        print(f"Warning: Error tolerance {etol:.2e} not achieved in {MAX_ITER} iterations.")
    return pars

def reduce_complex_array(arr):
    return np.append(arr.real, arr.imag)


# RENORMALIZATION GROUP FLOW EQUATIONS
from scipy.integrate import quad
from scipy import special

def c_n_exp(n, K, b, L=8, exact=True):
    p=b**2*K/4
    if exact:
        # res = quad(lambda x: x**((n-1)/2 - p) * np.exp(-x-p*special.exp1(x)), 0, L)[0]
        res = quad(lambda x: np.exp(((n-1)/2 - p + 1) * x - np.exp(x) - p*special.exp1(np.exp(x))),
                   -10, 6)[0]
        res *= np.exp(-p*np.euler_gamma) * 2**(n-p)
    else:
        res = special.gamma((n+1)/2) / (p+1)**((n+1)/2) * 2**(n-p)
    return res

def rg_beta_ope(couplings, l_val):
    c2, c4, K, v = couplings
    c2p = (1 - K) * c2 - 2*np.pi*c2*c4
    c4p = (2 - 4*K) * c4 + 2*np.pi*K**2*c2**2
    Kp = -16*np.pi**2*K**2*c4**2 - 8*np.pi**2*(1-K)**2*K**2 * c2**2
    vp = v*8*np.pi**2*K**2*(2-K)*(1 - K) * c2**2
    return np.array([c2p, c4p, Kp, vp])

def rg_beta_ms(couplings, l_val):
    c2, c4, K, v = couplings
    c2p = (1 - K) * c2 - 8*np.pi*c2*c4
    c4p = (2 - 4*K) * c4
    Kp = 128*np.pi**2 * K**3 * (c2**2 - 16 * c4**2)
    vp = -128*np.pi**2 * K**3 * v * c2**2
    return np.array([c2p, c4p, Kp, vp])

def rg_beta_sg(couplings, l_val, b=2):
    """Beta function for the SG model (supports arbitrary degrees of separation)"""
    K = couplings[-1]
    gb = couplings[:-1]
    dK = -np.pi**2*K**3*b**4/2 * np.sum([gb[n-1]**2 * n**4 * c_n_exp(3, K, b*n)
                                         for n in range(1, gb.size+1)])
    dgb = np.zeros_like(gb)
    prefactor = (-1) * np.pi*K*b**2
    for m in range(1, gb.size + 1):
        dgb[m-1] += (2 - m**2 * K/4 * b**2) * gb[m-1]
        delta = 0
        for n in range(1, gb.size+1):
            for l in range(1, gb.size+1):
                if n+l == m:
                    delta += -gb[n-1] * n * gb[l-1] * l
                elif np.abs(n-l) == m:
                    delta += gb[n-1] * n * gb[l-1] * l
        dgb[m-1] += prefactor * delta
    return np.concatenate((dgb, np.array([dK])))

def rg_beta_ell(couplings, l_val, b=2, n_sg=3, n_esg=3):
    """Beta function for the ELL model (supports arbitrary degrees of separation)"""
    if couplings.size != n_sg + n_esg + 2:
        raise ValueError("Incorrect number of couplings!")
    if n_esg > n_sg:
        raise IndexError("n_esg must be less than or equal to n_sg!")
    K, v = couplings[-2:]
    g_sg = couplings[:n_sg]
    g_esg = couplings[n_sg:n_sg+n_esg]
    dv = -v * 4*np.pi**2*K**2*b**2 * (
        np.sum([g_esg[n-1]**2 * n**2 * (2 + c_n_exp(1, K, b*n)) for n in range(1, n_esg+1)])
    )
    dK = np.pi**2*K**3*b**2/2 * (
        np.sum([8 * g_esg[n-1]**2 * n**2 * (2 + c_n_exp(1, K, b*n)) for n in range(1, n_esg+1)])
        - np.sum([g_sg[n-1]**2 * n**4 * c_n_exp(3, K, b*n) * b**2 for n in range(1, n_sg+1)])
    )
    dg_sg = np.zeros_like(g_sg)
    dg_esg = np.zeros_like(g_esg)
    prefactor = np.pi*K*b**2
    for m in range(1, n_sg+1):
        dg_sg[m-1] += (2 - m**2 * K/4 * b**2) * g_sg[m-1]
        delta = 0
        for n in range(1, n_sg+1):
            for l in range(1, n_sg+1):
                if n+l == m:
                    delta += g_sg[n-1] * n * g_sg[l-1] * l
                elif np.abs(n-l) == m:
                    delta += -g_sg[n-1] * n * g_sg[l-1] * l
        dg_sg[m-1] += prefactor * delta
    for m in range(1, n_esg+1):
        dg_esg[m-1] += (1 - m**2 * K/4 * b**2) * g_esg[m-1]
        delta = 0
        for n in range(1, n_esg+1):
            for l in range(1, n_esg+1):
                if n+l == m:
                    delta += g_sg[n-1] * n * g_esg[l-1] * l + g_esg[n-1] * n * g_sg[l-1] * l
                elif np.abs(n-l) == m:
                    delta += -g_sg[n-1] * n * g_esg[l-1] * l - g_esg[n-1] * n * g_sg[l-1] * l
        dg_esg[m-1] += prefactor * delta
    return np.concatenate((dg_sg, dg_esg, np.array([dK, dv])))


def get_l_vals(l_max=1, l_count=200):
    l_vals = np.linspace(0, l_max, l_count)
    return l_vals

def get_rg_flow(rg_beta, couplings0, l_vals, **kwargs):
    couplings = odeint(rg_beta, couplings0, l_vals, **kwargs)
    return couplings

def get_g20g40(u_a=1.5, u_b=0.0, a=1, v0=0.5):
    u_minus = (u_a - u_b) / 2
    u_plus = (u_a + u_b) / 2
    g20 = -u_minus*a / (4*np.pi**2*v0)
    g40 = -u_plus*a / (4*np.pi**2*v0)
    return g20, g40

def get_rg_flow_h2h4(l_vals, vf=0.5, u_a=1.5, u_b=-1.0, a=1, K_0=1, method="ope", magnitude=True, **kwargs):
    rg_method = globals()["rg_beta_" + method]
    v0 = vf / K_0
    g20, g40 = get_g20g40(u_a, u_b, a, v0)
    couplings = get_rg_flow(rg_method, [g20, g40, K_0, v0], l_vals, **kwargs)
    if magnitude:
        return np.abs(couplings)
    return couplings

# SPECIAL FUNCTIONS and ERROR ANALYSIS

def get_rel_err(measurement, true_value):
    return np.abs(1 - measurement/true_value)

def s_b1s_arg(args):
    """(k, omega, b, a, s, mmax, lmax) -> (s_b1s)"""
    arg, _ = find_iterable_argument(args)
    arg = np.asarray(arg)
    result = np.zeros(arg.size, dtype=complex)
    for i in range(arg.size):
        args_i = get_modified_iterable_argument(args, i)
        result[i] = gf.s_b1s(*args_i)
    return result

def err_sb1s_arg(args, mmax=30, lmax=30):
    """(k, omega, b, a, s, mmax, lmax) -> (rel_error)"""
    result = s_b1s_arg(args)
    args_limit = (*args[:5], mmax, lmax)
    limit = gf.s_b1s(*args_limit)
    return get_rel_err(result, limit)
