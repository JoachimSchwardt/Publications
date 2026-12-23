import csv
import numpy as np
import matplotlib.animation as animation
from matplotlib import pyplot as plt
import matplotlib.colors as colors
import matplotlib
#import kwant
import time


def dx(k, j_x, s_x, c_x):
    """Coefficient of sigma_x in H_0(k)"""
    return j_x + s_x * np.sin(k) + c_x * np.cos(k)


def dy(k, j_y, s_y, c_y):
    """Coefficient of sigma_y in H_0(k)"""
    return j_y + s_y * np.sin(k) + c_y * np.cos(k)


def plot_He(parameters, U_A, U_B):
    """Plot spectrum of the effective Hamiltonian"""
    # get some parameters
    k_min = parameters[0,1]
    k_max = parameters[1,1]
    eta = parameters[2,1]
    j_x = parameters[3,1]
    s_x = parameters[4,1]
    c_x = parameters[5,1]
    j_y = parameters[6,1]
    s_y = parameters[7,1]
    c_y = parameters[8,1]
    beta = parameters[9,1]
    qNr = parameters[10,1]
    kNr = parameters[11,1]


    diag_diff_AA = np.genfromtxt("diag_diff_AA.csv", dtype=complex, delimiter=',')
    diag_diff_AB = np.genfromtxt("diag_diff_AB.csv", dtype=complex, delimiter=',')
    k_vals = np.genfromtxt("k_values.csv", dtype=float, delimiter=',')

    energies_re, energies_im = calc_spectrum(diag_diff_AA, diag_diff_AB,
                                             k_vals, j_x, s_x, c_x, j_y,
                                             s_y, c_y, U_A, U_B)

    # plot
    fig = plt.figure()
    a1 =  fig.add_subplot(1,1,1)
    a1.set_title(r"$\beta = $ " + str(beta)
    + r", $U_A =$ " + str(U_A) + r", $U_B =$ " + str(U_B), size  = 20)
    a1.set_xlabel("k", size = 20)
    a1.set_ylabel("E", size = 20)
    a1.plot(k_vals, energies_re[:,0], 'r-', label = "Re(E)")
    a1.plot(k_vals, energies_im[:,0],'r--', label = "Im(E)")
    a1.plot(k_vals, energies_re[:,1], 'b-')
    a1.plot(k_vals, energies_im[:,1],'b--')
    a1.legend(loc='upper center', prop={'size': 12})
    # change color of legend to black
    leg = a1.get_legend()
    leg.legendHandles[0].set_color('black')
    leg.legendHandles[1].set_color('black')
    a1.tick_params(direction='out', length=12, width=4,  labelsize = 15, pad = 15)
    #a1.set_xticks([k_min, 0, k_max])
    #a1.set_yticks([k_min, 0, k_max])

    #fig.savefig("Spec_Ua_" + str(U_A) + "_Ub_" + str(U_B) + "_beta_" + str(beta) + ".png",  bbox_inches='tight')

    plt.show()

    return

def plot_SE_components(parameters, U_A, U_B):
    """Plot components of SE"""
    # get some parameters
    k_min = parameters[0,1]
    k_max = parameters[1,1]
    eta = parameters[2,1]
    j_x = parameters[3,1]
    s_x = parameters[4,1]
    c_x = parameters[5,1]
    j_y = parameters[6,1]
    s_y = parameters[7,1]
    c_y = parameters[8,1]
    beta = parameters[9,1]
    qNr = parameters[10,1]
    kNr = parameters[11,1]


    diag_diff_AA = np.genfromtxt("diag_diff_AA.csv", dtype=complex, delimiter=',')
    diag_diff_AB = np.genfromtxt("diag_diff_AB.csv", dtype=complex, delimiter=',')
    k_vals = np.genfromtxt("k_values.csv", dtype=float, delimiter=',')

    energies_re, energies_im = calc_spectrum(diag_diff_AA, diag_diff_AB,
                                             k_vals, j_x, s_x, c_x, j_y, s_y,
                                             c_y, U_A, U_B)

    # plot
    fig = plt.figure()
    fig.suptitle("Self-energy components for $U_A$ = " + str(U_A) + ", $U_B$ = "
                 + str(U_B) + r", $\beta$ = " + str(beta), size  = 20)

    plt.subplots_adjust(hspace = 0.6)

    a1 =  fig.add_subplot(2,2,1)
    a1.set_title(r"$\Sigma_{AA}$", size  = 20)
    a1.set_xlabel("k", size = 20)
    a1.set_ylabel("E", size = 20)
    a1.plot(k_vals, U_A * U_A * diag_diff_AA.real, 'b-')
    a1.plot(k_vals, U_A * U_A * diag_diff_AA.imag, color = (0.961, 0.475, 0.), linestyle = '--')

    a2 =  fig.add_subplot(2,2,2)
    a2.set_title(r"$\Sigma_{AB}$", size  = 20)
    a2.set_xlabel("k", size = 20)
    a2.set_ylabel("E", size = 20)
    a2.plot(k_vals, U_A * U_B * diag_diff_AB.real, 'b-')
    a2.plot(k_vals, U_A * U_B * diag_diff_AB.imag, color = (0.961, 0.475, 0.), linestyle = '--')


    a3 =  fig.add_subplot(2,2,3)
    a3.set_title(r"$\Sigma_{BA}$", size  = 20)
    a3.set_xlabel("k", size = 20)
    a3.set_ylabel("E", size = 20)
    a3.plot(k_vals, U_A * U_B * diag_diff_AB.real, 'b-')
    a3.plot(k_vals, -U_A * U_B * diag_diff_AB.imag, color = (0.961, 0.475, 0.), linestyle = '--')

    a4 =  fig.add_subplot(2,2,4)
    a4.set_title(r"$\Sigma_{BB}$", size  = 20)
    a4.set_xlabel("k", size = 20)
    a4.set_ylabel("E", size = 20)
    a4.plot(k_vals, U_B * U_B * diag_diff_AA.real, 'b-')
    a4.plot(k_vals, U_B * U_B * diag_diff_AA.imag, color = (0.961, 0.475, 0.), linestyle = '--')


    a1.legend(loc='upper center', prop={'size': 12})
    # change color of legend to black

    a1.tick_params(direction='out', length=12, width=4,  labelsize = 15, pad = 15)
    a2.tick_params(direction='out', length=12, width=4,  labelsize = 15, pad = 15)
    a3.tick_params(direction='out', length=12, width=4,  labelsize = 15, pad = 15)
    a4.tick_params(direction='out', length=12, width=4,  labelsize = 15, pad = 15)
    #a1.set_xticks([k_min, 0, k_max])
    #a1.set_yticks([k_min, 0, k_max])

    #fig.savefig("Spec_Ua_" + str(U_A) + "_Ub_" + str(U_B) + "_beta_" + str(beta) + ".png",  bbox_inches='tight')

    plt.show()

    return


def calc_spectrum(diag_diff_AA, diag_diff_AB, k_vals, j_x, s_x, c_x, j_y, s_y,
                                             c_y, U_A, U_B):
    """ Calculate spectrum of H_e"""
    kNr = len(k_vals)

    energies = 1j * np.zeros((kNr, 2))

    sigma_x = np.array([[0,1],[1, 0]])
    sigma_y = np.array([[0,-1j],[1j, 0]])

    for j in range(0, kNr):
        k = k_vals[j]

        H_0_k = dx(k, j_x, s_x, c_x) * sigma_x + dy(k, j_y, s_y, c_y) * sigma_y

        Se_k = np.array([[U_A * U_A * diag_diff_AA[j], U_A * U_B * diag_diff_AB[j]],
                          [U_A * U_B * np.conj(diag_diff_AB[j]), U_B * U_B * diag_diff_AA[j]]])

        eigvals = np.linalg.eigvals(H_0_k + Se_k)
        energies[j,:] = eigvals

    energies_re = np.sort(energies.real, 1)
    energies_im = np.sort(energies.imag, 1)

    return energies_re, energies_im


def main():
    # enable latex
    plt.rc('text', usetex=True)
    plt.rcParams['text.latex.preamble']=r"\usepackage{amsmath}"
    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "times"
    })

    # Read in data
    parameters = np.genfromtxt("parameters.csv", delimiter=' ')

    U_A = 0.3
    U_B = -0.3

    #plot_He(parameters, U_A, U_B)
    plot_SE_components(parameters, U_A, U_B)


if __name__ == '__main__':
    main()




