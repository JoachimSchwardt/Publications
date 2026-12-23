# -*- coding: utf-8 -*-
"""
Created on Mon Sep 18 13:51:06 2023

@author: Carl
"""

import numpy as np
import matplotlib.pyplot as plt
import glob

from scipy.optimize import curve_fit
from matplotlib.colors import ListedColormap,LinearSegmentedColormap
from matplotlib.ticker import (MultipleLocator, AutoMinorLocator)
from matplotlib import colors
from matplotlib.collections import LineCollection
from scipy.signal import savgol_filter

from Get_SE_PTBT import get_SE
from Get_SE_PTBT import get_SE_with_mu
from Get_SE_PTBT import get_SE_with_mu_V2

sigma_0 = np.array([[1,0],[0,1]])
sigma_x = np.array([[0,1],[1,0]])
sigma_y = np.array([[0,-1j],[1j,0]])
sigma_z = np.array([[1,0],[0,-1]])

blue = (0/256,48/256,93/256)
orange = (239/256,125/256,0/256)


def read_data_set(data_path):
    data_set = {
        "model": "null",
        "Nsites": 0,
        "orbital": 0,
        "Nt": 0,
        "Ntau": 0,
        "h": 0.0,
        "j_x": 0.0,
        "j_y": 0.0,
        "j_z": 0.0,
        "tau_real": 0.0,
        "tau_imag": 0.0,
        "d_real": 0.0,
        "d_imag": 0.0,
        "c_real": 0.0,
        "c_imag": 0.0,
        "U_a": 0.0,
        "U_b": 0.0,
        
        "Solveorder": 0,
        "MatsMaxIter": 0,
        "beta": 0.0,
        "MuChem": 0.0,
        "MatsMaxErr": 0.0,
        
        "BootstrapMaxIter": 0,
        "BootstrapMaxErr": 0.0,
        "CorrectorSteps": 0,
        "CorrectorStepsErr": 0.0,
        
        "filename": "null",
        }
    file1 = open(data_path,"r")
    first_line = file1.readline().split(' ')
    first_line = file1.readline().split(' ')
    first_line = file1.readline().split(' ')
    first_line = file1.readline().split('=')
    data_set["Nsites"] = int(first_line[1])
    first_line = file1.readline().split('=')
    data_set["orbital"] = int(first_line[1])
    first_line = file1.readline().split('=')
    data_set["Nt"] = int(first_line[1])
    first_line = file1.readline().split('=')
    data_set["Ntau"] = int(first_line[1])
    first_line = file1.readline().split('=')
    data_set["h"] = float(first_line[1])
    first_line = file1.readline().split('=')
    data_set["j_x"] = float(first_line[1])
    first_line = file1.readline().split('=')
    data_set["j_y"] = float(first_line[1])
    first_line = file1.readline().split('=')
    data_set["j_z"] = float(first_line[1])
    first_line = file1.readline().split('=')
    data_set["tau_real"] = float(first_line[1])
    first_line = file1.readline().split('=')
    data_set["tau_imag"] = float(first_line[1])
    first_line = file1.readline().split('=')
    data_set["d_real"] = float(first_line[1])
    first_line = file1.readline().split('=')
    data_set["d_imag"] = float(first_line[1])
    first_line = file1.readline().split('=')
    data_set["c_real"] = float(first_line[1])
    first_line = file1.readline().split('=')
    data_set["c_imag"] = float(first_line[1])
    first_line = file1.readline().split('=')
    data_set["U_a"] = float(first_line[1])
    first_line = file1.readline().split('=')
    data_set["U_b"] = float(first_line[1])
    first_line = file1.readline().split(' ')
    first_line = file1.readline().split(' ')
    first_line = file1.readline().split('=')
    data_set["Solveorder"] = int(first_line[1])
    first_line = file1.readline().split('=')
    data_set["MatsMaxIter"] = int(first_line[1])
    first_line = file1.readline().split('=')
    data_set["beta"] = float(first_line[1])
    first_line = file1.readline().split('=')
    data_set["MuChem"] = float(first_line[1])
    first_line = file1.readline().split('=')
    data_set["MatsMaxErr"] = float(first_line[1])
    first_line = file1.readline().split(' ')
    first_line = file1.readline().split(' ')
    first_line = file1.readline().split('=')
    data_set["BootstrapMaxIter"] = int(first_line[1])
    first_line = file1.readline().split('=')
    data_set["BootstrapMaxErr"] = float(first_line[1])
    first_line = file1.readline().split('=')
    data_set["CorrectorSteps"] = int(first_line[1])
    first_line = file1.readline().split('=')
    data_set["CorrectorStepsErr"] = float(first_line[1])
    first_line = file1.readline().split(' ')
    first_line = file1.readline().split(' ')
    first_line = file1.readline().split(':')
    data_set["filename"] = first_line[1]
    
    file1.close()
    
    return data_set


def make_H_0(N, J_x, J_y, J_z, tau_real, tau_imag, d_real, d_imag, c_real, c_imag,
              tau_real1, tau_imag1, d_real1, d_imag1, c_real1, c_imag1):
    H_0 = np.zeros((N,2,2),dtype=complex)
    f = 1
    k = f*np.linspace(0,2*np.pi,N,endpoint=False)
    for i in range(N):
        H_0[i] = (-(J_x + tau_real*np.cos(k[i]) - tau_imag*np.sin(k[i]))*sigma_x
          - (J_y + d_real*np.cos(k[i]) - d_imag*np.sin(k[i]))*sigma_y - 
          (J_z + c_real*np.cos(k[i]) - c_imag*np.sin(k[i]))*sigma_z
        -( tau_real1*np.cos(2*k[i]) - tau_imag1*np.sin(2*k[i]))*sigma_x
          - ( d_real1*np.cos(2*k[i]) - d_imag1*np.sin(2*k[i]))*sigma_y - 
          ( c_real1*np.cos(2*k[i]) - c_imag1*np.sin(2*k[i]))*sigma_z)
    return H_0


def time_fouriertrafo(se_t, t_values, delta_omega, N_omega, meanfield_part, eta_d):
    omega = np.linspace(-N_omega*delta_omega,N_omega*delta_omega,2*N_omega +1)
    h = t_values[1]
        
    T,Omega = np.meshgrid(t_values, omega + 1j*eta_d) 
    
    EXP = np.exp(1j*Omega*T)
    
    se_w = np.einsum('abde,cb->cade',se_t,EXP)*h + meanfield_part[np.newaxis,:,:,:]
    
            
    return np.einsum('abcd->bacd', se_w)

def effective_hamilton_k_w(se_w,h_nI):
    h_eff = np.einsum('abcd->bacd', se_w ) + h_nI[np.newaxis,:,:,:]
    
    return np.einsum('abcd->bacd', h_eff )

def make_retarded_green_k_w(h_eff,omega_values,k_values):
    retarded_green_k_w_array = np.zeros((np.shape(h_eff)),dtype=complex)                           
    
           
    W,K = np.meshgrid(omega_values,k_values)
    Omega_array = W[:,:,np.newaxis,np.newaxis]*np.eye(2)[np.newaxis,np.newaxis,:,:]
    
    inv_G = Omega_array - h_eff
    
    det_k_w = inv_G[:,:,0,0]*inv_G[:,:,1,1]-inv_G[:,:,1,0]*inv_G[:,:,0,1]
    # print(np.shape(det_k_w))
    retarded_green_k_w_array[:,:, 0,0] = 1/det_k_w[:,:]*inv_G[:,:,1,1]
    retarded_green_k_w_array[:,:, 1,1] = 1/det_k_w[:,:]*inv_G[:,:,0,0]
    retarded_green_k_w_array[:,:, 1,0] = -1/det_k_w[:,:]*inv_G[:,:,1,0]
    retarded_green_k_w_array[:,:, 0,1] = -1/det_k_w[:,:]*inv_G[:,:,0,1]
    
    
    return retarded_green_k_w_array


def shift_kvals(kvals):
    """Funciton to shift k_values"""
    kvals = (kvals + np.pi) % (2* np.pi)- np.pi
    idx = np.argsort(kvals)
    kvals = kvals[idx]
    
    return kvals, idx
    

def main():
    path = "/home/bm/Documents/Uni/Promotion/Projekte/EPs_from_Luttinger_Liquid/Data_Carl/Important_stuff_Joachim/N80_SBA_UA0.100000_UB0.100000_h0.030000_beta1/"

    U_A = 0.2
    U_B = 0.2
    
    N_omega = 100
    delta_omega = 0.01 * U_A
    #delta_omega = 1
    
    #path_data_set = glob.glob(path + "\\data*.txt")
    #path_meanfield = glob.glob(path + "\\meanfield_Sigma*.npy")
    #path_ret_Sigma = glob.glob(path + "\\ret_Sigma*.npy")
    
    path_data_set = glob.glob(path + "/data*.txt")
    path_meanfield = glob.glob(path + "/meanfield_Sigma*.npy")
    path_ret_Sigma = glob.glob(path + "/ret_Sigma*.npy")
    
    dict_data = read_data_set(path_data_set[0])
    
    selfenergy_array = np.load(path_ret_Sigma[0])
    meanfield_array = np.load(path_meanfield[0])
    print(np.max(np.abs(meanfield_array)))
    
    print(np.shape(selfenergy_array))
    dict_data['Nt'] = np.shape(selfenergy_array)[1]
    k_values = np.linspace(0,2*np.pi,dict_data['Nsites'],endpoint=False)
    
    t_values = np.linspace(0,dict_data['h']*(dict_data['Nt']-1), dict_data['Nt'])
    omega_values = np.linspace(-N_omega*delta_omega,
                        N_omega*delta_omega,2*N_omega +1)
        
    # selfenergy in momentum-frequency space 
    selfenergy_k_w = time_fouriertrafo(selfenergy_array, t_values, delta_omega, 
                                        N_omega, meanfield_array[:,0], 0.0) 
    
    # selfenergy in momentum-frequency space 
    selfenergy_k_w_eta_d = time_fouriertrafo(selfenergy_array, t_values, delta_omega, 
                                        N_omega, meanfield_array[:,0], 0.1) 
    
    ssh1 = make_H_0(dict_data['Nsites'],dict_data["j_x"],dict_data["j_y"],
                        dict_data["j_z"], dict_data["tau_real"],
                        dict_data["tau_imag"], dict_data["d_real"],
                        dict_data["d_imag"], dict_data["c_real"],
                        dict_data["c_imag"], 0.0,
                        0.0, 0.0,
                        0.0, 0.0,
                        0.0)
        
    # effective hamiltonian in momentum-frequency space
    h_eff_k_w = effective_hamilton_k_w(selfenergy_k_w,ssh1)
    
    # retarded Green's function in momentum-frequency space
    ret_green_k_w = make_retarded_green_k_w(h_eff_k_w, omega_values, k_values)
    
    # spectral function 
    A = np.zeros(np.shape(ret_green_k_w),dtype=complex)
    
    A[:,:,0,0] = 1j*(ret_green_k_w[:,:,0,0] - np.conjugate(ret_green_k_w[:,:,0,0]))
    A[:,:,1,1] = 1j*(ret_green_k_w[:,:,1,1] - np.conjugate(ret_green_k_w[:,:,1,1]))
    A[:,:,1,0] = 1j*(ret_green_k_w[:,:,1,0] - np.conjugate(ret_green_k_w[:,:,0,1]))
    A[:,:,0,1] = 1j*(ret_green_k_w[:,:,0,1] - np.conjugate(ret_green_k_w[:,:,1,0]))
    
    # bloch vector of effective hamiltonian
    bloch_d = np.zeros((dict_data['Nsites'],2*N_omega +1,4),dtype=complex)
    
    bloch_d[:,:,0] = (h_eff_k_w[:,:,0,0]+h_eff_k_w[:,:,1,1])/2
    bloch_d[:,:,3] = (h_eff_k_w[:,:,0,0]-h_eff_k_w[:,:,1,1])/2
    bloch_d[:,:,1] = (h_eff_k_w[:,:,1,0]+h_eff_k_w[:,:,0,1])/2
    bloch_d[:,:,2] = 1j*(h_eff_k_w[:,:,1,0]-h_eff_k_w[:,:,0,1])/2
    
    
    
    evs = np.zeros((dict_data['Nsites'],2*N_omega +1,2),dtype=complex)
    evs[:,:,0] = bloch_d[:,:,0]-np.sqrt(bloch_d[:,:,1]**2+bloch_d[:,:,2]**2+bloch_d[:,:,3]**2)
    evs[:,:,1] = bloch_d[:,:,0]+np.sqrt(bloch_d[:,:,1]**2+bloch_d[:,:,2]**2+bloch_d[:,:,3]**2)
    
    # rearrange k-vals around zero
    k_values, idx = shift_kvals(k_values)
    
    # selfenergy plots for each sublattice-matrix entry
    lw_carl = 2
    omega_for_plot = N_omega 
    fig, axs = plt.subplots(nrows=2, ncols=2, figsize=(16, 10), layout = "tight")         
    
    axs[0,0].plot(k_values,np.real(selfenergy_k_w[idx,omega_for_plot,0,0]), color = "black", linestyle = "-",  linewidth= lw_carl, label = r"Re $\Sigma_{AA}^\text{CSBA}$")
    axs[0,0].plot(k_values,np.imag(selfenergy_k_w[idx,omega_for_plot,0,0]), color = "black", linestyle = "--", linewidth= lw_carl,label = r"Im $\Sigma_{AA}^\text{CSBA}$")
    axs[0,1].plot(k_values,np.real(selfenergy_k_w[idx,omega_for_plot,0,1]),  color = "black", linestyle = "-", linewidth= lw_carl, label = r"Re $\Sigma_{AB}^\text{CSBA}$")
    axs[0,1].plot(k_values,np.imag(selfenergy_k_w[idx,omega_for_plot,0,1]), color = "black", linestyle = "--", linewidth= lw_carl, label = r"Re $\Sigma_{AB}^\text{CSBA}$")
    
    
    axs[1,0].plot(k_values,np.real(selfenergy_k_w_eta_d[idx,omega_for_plot,0,0]), color = "black", linestyle = "-", linewidth= lw_carl, label = r"Re $\Sigma_{AA}^\text{CSBA}$, $\eta_d = 0.1$")
    axs[1,0].plot(k_values,np.imag(selfenergy_k_w_eta_d[idx,omega_for_plot,0,0]), color = "black", linestyle = "--", linewidth= lw_carl, label = r"Im $\Sigma_{AA}^\text{CSBA}$, $\eta_d = 0.1$")
    axs[1,1].plot(k_values,np.real(selfenergy_k_w_eta_d[idx,omega_for_plot,0,1]), color = "black", linestyle = "-", linewidth= lw_carl, label = r"Re $\Sigma_{AB}^\text{CSBA}$, $\eta_d = 0.1$")
    axs[1,1].plot(k_values,np.imag(selfenergy_k_w_eta_d[idx,omega_for_plot,0,1]), color = "black", linestyle = "--", linewidth= lw_carl, label = r"Im $\Sigma_{AB}^\text{CSBA}$, $\eta_d = 0.1$")
            
    # plot second order plain PTBT
    
    folder_PTBT_no_mu = "No_mu_Beta_1_eta_0.01"
    folder_PTBT_no_mu_2 = "No_mu_Beta_1_eta_0.1"

    
    
    k_vals_PTBT_no_mu, SE_no_mu = get_SE(U_A, U_B, folder_PTBT_no_mu)
    k_vals_PTBT_no_mu_2, SE_no_mu_2 = get_SE(U_A, U_B, folder_PTBT_no_mu_2)

    
    
    k_vals_PTBT_no_mu, idx_no_mu = shift_kvals(k_vals_PTBT_no_mu)
    k_vals_PTBT_no_mu_2, idx_no_mu_2 = shift_kvals(k_vals_PTBT_no_mu_2)

    
    
    lw_PTBT = 2

    axs[0,0].plot(k_vals_PTBT_no_mu,np.real(SE_no_mu[idx_no_mu,0,0]), color = (0.961, 0.475, 0.), linestyle = '-', linewidth= lw_PTBT, label = r"Re $\Sigma_{AA}^\text{PT}$, $\eta = 0.01$")
    axs[0,0].plot(k_vals_PTBT_no_mu,np.imag(SE_no_mu[idx_no_mu,0,0]), color = (0.961, 0.475, 0.), linestyle = '--', linewidth= lw_PTBT, label = r"Im $\Sigma_{AA}^\text{PT}$, $\eta = 0.01$")
    axs[0,1].plot(k_vals_PTBT_no_mu,np.real(SE_no_mu[idx_no_mu,0,1]), color = (0.961, 0.475, 0.), linestyle = '-', linewidth= lw_PTBT, label = r"Re $\Sigma_{AB}^\text{PT}$, $\eta = 0.01$")
    axs[0,1].plot(k_vals_PTBT_no_mu,np.imag(SE_no_mu[idx_no_mu,0,1]), color = (0.961, 0.475, 0.), linestyle = '--', linewidth= lw_PTBT, label = r"Im $\Sigma_{AB}^\text{PT}$, $\eta = 0.01$")
    axs[1,0].plot(k_vals_PTBT_no_mu_2,np.real(SE_no_mu_2[idx_no_mu,0,0]), color = (0.961, 0.475, 0.), linestyle = '-', linewidth= lw_PTBT, label = r"Re $\Sigma_{AA}^\text{PT}$, $\eta = 0.1$")
    axs[1,0].plot(k_vals_PTBT_no_mu_2,np.imag(SE_no_mu_2[idx_no_mu,0,0]), color = (0.961, 0.475, 0.), linestyle = '--', linewidth= lw_PTBT, label = r"Im $\Sigma_{AA}^\text{PT}$, $\eta = 0.1$")
    axs[1,1].plot(k_vals_PTBT_no_mu_2,np.real(SE_no_mu_2[idx_no_mu,0,1]), color = (0.961, 0.475, 0.), linestyle = '-', linewidth= lw_PTBT, label = r"Re $\Sigma_{AB}^\text{PT}$, $\eta = 0.1$")
    axs[1,1].plot(k_vals_PTBT_no_mu_2,np.imag(SE_no_mu_2[idx_no_mu,0,1]), color = (0.961, 0.475, 0.), linestyle = '--', linewidth= lw_PTBT, label = r"Im $\Sigma_{AB}^\text{PT}$, $\eta = 0.1$")
    
    axs[0,0].set_xlabel("k", size = 20)
    axs[0,1].set_xlabel("k", size = 20)
    axs[1,0].set_xlabel("k", size = 20)
    axs[1,1].set_xlabel("k", size = 20)
    
    axs[0,0].legend(loc='lower left', prop={'size': 18})
    axs[0,1].legend(loc='lower left', prop={'size': 18})
    axs[1,0].legend(loc='lower left', prop={'size': 18})
    axs[1,1].legend(loc='lower left', prop={'size': 18})
    
    # labelling for Subfig abcd
    axs[0,0].text(0.5, 0.9, r"(a)", size = 20, ha = "center", va = "center", transform=axs[0,0].transAxes)
    axs[0,1].text(0.5, 0.9, r"(b)", size = 20, ha = "center", va = "center", transform=axs[0,1].transAxes)
    axs[1,0].text(0.5, 0.9, r"(c)", size = 20, ha = "center", va = "center", transform=axs[1,0].transAxes)
    axs[1,1].text(0.5, 0.9, r"(d)", size = 20, ha = "center", va = "center", transform=axs[1,1].transAxes)
    
    axs[0,0].tick_params(direction='out', length=12, width=4,  labelsize = 20, pad = 15)
    axs[0,1].tick_params(direction='out', length=12, width=4,  labelsize = 20, pad = 15)
    axs[1,0].tick_params(direction='out', length=12, width=4,  labelsize = 20, pad = 15)
    axs[1,1].tick_params(direction='out', length=12, width=4,  labelsize = 20, pad = 15)
    
    axs[0,0].set_xticks([-3, 0, 3])
    axs[0,0].set_yticks([0, -0.004, -0.008])
    
    axs[0,1].set_xticks([-3, 0, 3])
    axs[0,1].set_yticks([-0.004, 0, 0.004])
    
    axs[1,0].set_xticks([-3, 0, 3])
    axs[1,0].set_yticks([0, -0.004, -0.008])
    
    axs[1,1].set_xticks([-3, 0, 3])
    axs[1,1].set_yticks([-0.004, 0, 0.004])
    
    
    fig.savefig('PT_vs_CSBA.png',  bbox_inches='tight')
    
    plt.show()
if __name__=='__main__':
    main() 