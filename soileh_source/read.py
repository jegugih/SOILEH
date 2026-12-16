""" reads the input files onto the wavelength grid """

import json
import re
import warnings

import numpy as np


def check_wavelengths(path, lam_file):
    """ raises an error if the wavelengths of a table, in rising order, are not positive or repeat """

    if not lam_file[0] > 0:
        raise ValueError(f"{path}: the wavelengths must be positive, in um")
    if np.any(np.diff(lam_file) == 0):
        raise ValueError(f"{path}: a wavelength is there more than once")


def read_table(path, n_columns=2):
    """
    reads a text table and sorts its rows by the first column, the wavelength [um]; raises an error unless it has two
    rows or more of n_columns finite numbers or more, at wavelengths that are positive and don't repeat
    """

    table = np.loadtxt(path, comments="#", ndmin=2)
    if table.shape[0] < 2 or table.shape[1] < n_columns:
        raise ValueError(f"{path}: needs two rows or more of {n_columns} columns or more")
    if not np.all(np.isfinite(table[:, :n_columns])):
        raise ValueError(f"{path}: has numbers that are not finite")
    table = table[np.argsort(table[:, 0])]
    check_wavelengths(path, table[:, 0])

    return table


def read_stellar_flux(path, lam_edges, flux_scale=1.0):
    """
    reads F_lambda at the stellar surface and averages it over the wavelength bins, conserving energy; the spectrum is
    linear between the rows of the file, and zero outside it
    """

    table = read_table(path)
    lam_file, flux_file = table[:, 0], table[:, 1] * flux_scale
    if np.any(flux_file < 0):
        raise ValueError(f"{path}: the stellar flux is negative at {lam_file[flux_file < 0][0]:g} um")

    # integrate the spectrum cumulatively up to each row of the file
    trapezoids = 0.5 * (flux_file[1:] + flux_file[:-1]) * np.diff(lam_file)
    cumulative_flux = np.concatenate([[0.0], np.cumsum(trapezoids)])

    # and from the row below each bin edge up to the edge, along the straight line to the next row
    row = np.clip(np.searchsorted(lam_file, lam_edges, side="right") - 1, 0, lam_file.size - 2)
    beyond_row = np.clip(lam_edges, lam_file[0], lam_file[-1]) - lam_file[row]
    slope = np.diff(flux_file) / np.diff(lam_file)
    flux_at_edges = cumulative_flux[row] + flux_file[row] * beyond_row + 0.5 * slope[row] * beyond_row**2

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
    check_wavelengths(path, lam_file)
    if np.any(table[:, 1] <= 0) or np.any(table[:, 2] < 0):
        raise ValueError(f"{path}: n must be positive and k not negative")

    # warn where the grid reaches beyond the table
    if lam.min() < lam_file[0] or lam.max() > lam_file[-1]:
        warnings.warn(f"optical constants cover {lam_file[0]}-{lam_file[-1]} um; edge values used outside "
                      f"(grid {lam.min():.2f}-{lam.max():.1f} um)")

    # linear in the logarithm of the wavelength
    return np.interp(np.log(lam), np.log(lam_file), table[:, 1]), np.interp(np.log(lam), np.log(lam_file), table[:, 2])


def read_table_properties(path):
    """
    reads what an optics table says of itself in its comment lines, as a dict: porosity and grain_size [um] of its grains,
    and inversion, the column solver that its omega* was inverted from a reflectance for, "exact" or "two-stream"; None
    where the table doesn't give one
    a comment line gives them as name = value, e.g. "# porosity = 0.7, grain_size = 40" or "# inversion = exact"; the
    last one counts
    """

    properties = dict(porosity=None, grain_size=None, inversion=None)
    with open(path, errors="replace") as file:
        for line in file:
            if line.lstrip().startswith("#"):
                for name in ("porosity", "grain_size"):
                    found = re.search(rf"\b{name}\s*=\s*([-+]?[0-9.]+(?:[eE][-+]?[0-9]+)?)", line)
                    if found:
                        properties[name] = float(found.group(1))
                found = re.search(r"\binversion\s*=\s*(exact|two-stream)\b", line)
                if found:
                    properties["inversion"] = found.group(1)

    return properties


def check_inversion(path, exact_angles):
    """
    warns if the optics table at path says that its omega* was inverted from a reflectance for the other column solver
    than the one in use: the column would then not return the reflectance that was measured
    """

    inversion = read_table_properties(path)["inversion"]
    solver = "exact" if exact_angles else "two-stream"
    if inversion is not None and inversion != solver:
        warnings.warn(f"{path} gives omega* inverted for the {inversion} column, and exact_angles = {bool(exact_angles)} "
                      f"solves the {solver} one")


def read_regolith_optics(path, lam):
    """ reads the single-scattering albedo omega* and the extinction length delta* [um], interpolated to lam [um] """

    table = read_table(path, n_columns=3)
    lam_file, omega_star_file, delta_star_file = table[:, 0], table[:, 1], table[:, 2]
    if np.any((omega_star_file < 0) | (omega_star_file > 1)):
        raise ValueError(f"{path}: the single-scattering albedo must lie within 0-1, not "
                         f"{omega_star_file.min():g}-{omega_star_file.max():g}")
    if np.any(delta_star_file <= 0):
        raise ValueError(f"{path}: the extinction length must be positive")

    # warn where the grid reaches beyond the table
    lower, upper = lam_file[0], lam_file[-1]
    if lam.min() < lower or lam.max() > upper:
        warnings.warn(f"optics table covers {lower}-{upper} um; edge values used outside "
                      f"(grid {lam.min():.2f}-{lam.max():.1f} um)")

    # linear in omega*, log-log in delta*
    omega_star = np.interp(lam, lam_file, omega_star_file)
    delta_star = np.exp(np.interp(np.log(lam), np.log(lam_file), np.log(delta_star_file)))

    return omega_star, delta_star
