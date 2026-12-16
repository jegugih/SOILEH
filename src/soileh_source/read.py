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


def read_optical_constants(path, lam):
    """
    reads the refractive index n and the extinction coefficient k of a material, interpolated to lam [um]
    only the lines with three numbers count: wavelength [um], n and k; any other line is skipped, so that a record of
    the refractiveindex.info database reads as it is downloaded
    """

    rows = []
    with open(path) as file:
        for line in file:
            fields = line.replace(",", " ").split()
            try:
                rows.append([float(field) for field in fields] if len(fields) == 3 else None)
            except ValueError:
                rows.append(None)
    table = np.array([row for row in rows if row is not None])
    if table.shape[0] < 2:
        raise ValueError(f"{path} has no table of wavelength, n and k")
    table = table[np.argsort(table[:, 0])]
    lam_file = table[:, 0]

    # warn where the grid reaches beyond the table
    if lam.min() < lam_file[0] or lam.max() > lam_file[-1]:
        warnings.warn(f"optical constants cover {lam_file[0]}-{lam_file[-1]} um; edge values used outside "
                      f"(grid {lam.min():.2f}-{lam.max():.1f} um)")

    # linear in the logarithm of the wavelength
    return np.interp(np.log(lam), np.log(lam_file), table[:, 1]), np.interp(np.log(lam), np.log(lam_file), table[:, 2])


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
