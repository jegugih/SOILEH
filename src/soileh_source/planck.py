""" Planck function per micron, and its inverse """

import numpy as np

from soileh_source import phys_const as pc

MAX_EXPONENT = 700.0            # largest h c / (lambda k_B T) evaluated, short of overflow
PER_METER = 1e6                 # converts an intensity per um to one per m
MIN_INTENSITY = 1e-300          # floor in W m^-2 sr^-1 um^-1, so that a dark wavelength still has a brightness temperature


def calculate_planck_and_derivative(lam, T):
    """ returns B_lambda [W m^-2 sr^-1 um^-1] and dB/dT [per K] at lam [um] and T [K], with shapes (n_lam,) + T.shape """

    T = np.asarray(T, dtype=float)
    lam_m = lam.reshape((-1,) + (1,) * T.ndim) * pc.MICRON

    exponent = np.minimum(pc.H * pc.C / (lam_m * pc.K_B * T), MAX_EXPONENT)
    exp_minus_one = np.expm1(exponent)

    B = 2 * pc.H * pc.C**2 / lam_m**5 / exp_minus_one * pc.MICRON
    dB_dT = B * exponent / T * (1.0 + 1.0 / exp_minus_one)

    return B, dB_dT


def calculate_planck(lam, T):
    """ returns B_lambda alone, at about half the cost of calculate_planck_and_derivative """

    T = np.asarray(T, dtype=float)
    lam_m = lam.reshape((-1,) + (1,) * T.ndim) * pc.MICRON

    # every step in one array, (n_lam,) + T.shape, which saves a third of the time at the size of a disk point
    exponent = lam_m * pc.K_B * T
    np.divide(pc.H * pc.C, exponent, out=exponent)
    np.minimum(exponent, MAX_EXPONENT, out=exponent)
    B = np.expm1(exponent, out=exponent)
    np.divide(2 * pc.H * pc.C**2 / lam_m**5, B, out=B)
    B *= pc.MICRON

    return B


def calculate_brightness_temperature(lam, intensity):
    """ returns the temperature [K] whose Planck function equals the intensity [W m^-2 sr^-1 um^-1] at lam [um] """

    lam_m = lam * pc.MICRON
    intensity = np.maximum(intensity, MIN_INTENSITY)

    return pc.H * pc.C / (lam_m * pc.K_B) / np.log1p(2 * pc.H * pc.C**2 / (lam_m**5 * intensity * PER_METER))
