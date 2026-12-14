""" reads the input files onto the wavelength grid """

import json
import warnings

import numpy as np


def read_table(path):
    """ reads a text table and sorts its rows by the first column """

    table = np.loadtxt(path, comments="#")

    return table[np.argsort(table[:, 0])]


def read_stellar_flux(path, lam_edges, flux_scale=1.0):
    """ reads F_lambda at the stellar surface and averages it over the wavelength bins, conserving energy """

    table = read_table(path)
    lam_file, flux_file = table[:, 0], table[:, 1] * flux_scale

    # integrate the spectrum cumulatively, then take the difference between the bin edges
    trapezoids = 0.5 * (flux_file[1:] + flux_file[:-1]) * np.diff(lam_file)
    cumulative_flux = np.concatenate([[0.0], np.cumsum(trapezoids)])
    flux_at_edges = np.interp(lam_edges, lam_file, cumulative_flux, left=0.0, right=cumulative_flux[-1])

    return np.diff(flux_at_edges) / np.diff(lam_edges)


def read_metadata(path):
    """ reads {prefix}_metadata.json, what a run was, as a dict; its "parameters" are the run's params """

    with open(path) as file:
        return json.load(file)


def read_regolith_optics(path, lam):
    """ reads the single-scattering albedo omega* and the extinction length delta* [um], interpolated to lam [um] """

    table = read_table(path)
    lam_file, omega_star_file, delta_star_file = table[:, 0], table[:, 1], table[:, 2]

    # warn where the grid reaches beyond the table
    lower, upper = lam_file[0], lam_file[-1]
    if lam.min() < lower or lam.max() > upper:
        warnings.warn(f"optics table covers {lower}-{upper} um; edge values used outside "
                      f"(grid {lam.min():.2f}-{lam.max():.1f} um)")

    # linear in omega*, log-log in delta*
    omega_star = np.interp(lam, lam_file, omega_star_file)
    delta_star = np.exp(np.interp(np.log(lam), np.log(lam_file), np.log(delta_star_file)))

    return omega_star, delta_star
