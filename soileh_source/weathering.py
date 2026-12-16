"""
space weathering of the regolith: a dark agent in particles much smaller than the wavelength, such as nanophase iron or
fine graphite, adds absorption to the grains or to the medium between them (Hapke 2001, J. Geophys. Res. 106, 10039)
it changes the optics that the column is built from, omega* and delta*, not the radiative transfer
the agent's optical constants are an input file; the refractiveindex.info database has them, e.g. iron and graphite
from Querry (1985): https://refractiveindex.info/?shelf=main&book=Fe&page=Querry
symbols: n, k refractive index and extinction coefficient of the agent; alpha absorption coefficient [um^-1];
S_e, S_i share of diffuse light that the surface of a grain reflects, from outside and from inside; l wavelength
"""

import numpy as np

from soileh_source import sinter_melt
from soileh_source import read


def calculate_agent_absorption(lam, n, k, host_n):
    """
    returns the absorption coefficient [um^-1] that particles much smaller than the wavelength add to their host, per unit
    of their volume fraction: alpha = 36 pi z / lam, z = n_h^3 n k / [(n^2 - k^2 + 2 n_h^2)^2 + (2 n k)^2] (Hapke 2001)
    lam [um]; n, k: of the particles (l); host_n: refractive index n_h of the host, 1 for empty space
    """

    z = host_n**3 * n * k / ((n**2 - k**2 + 2 * host_n**2)**2 + (2 * n * k)**2)

    return 36 * np.pi * z / lam


def calculate_grain_reflectances(grain_n):
    """
    returns S_e and S_i of a grain with refractive index grain_n, from Fresnel's equations for diffuse light: S_e as a
    flat surface reflects it, and S_i = 1 - (1 - S_e) / n^2, since only the light within the critical angle leaves
    """

    S_e = sinter_melt.calculate_hemispherical_reflectance(grain_n)

    return S_e, 1.0 - (1.0 - S_e) / grain_n**2


def weather_inside(omega_star, added_depth, grain_n):
    """
    returns omega* of grains that hold an absorber (Hapke 2001); delta* stays, since the grains are as large as before
    a grain scatters omega = S_e + (1 - S_e) (1 - S_i) Theta / (1 - S_i Theta), Theta: share of the light inside that
    crosses it; the absorber multiplies Theta by exp(-added_depth)
    added_depth: absorption optical depth that the absorber adds along the mean path through a grain (l)
    a grain as dark as S_e or darker lets no light through, so it stays as it is
    """

    S_e, S_i = calculate_grain_reflectances(grain_n)

    # share of the light that crosses the fresh grain, from its omega*
    is_crossed = omega_star > S_e
    through = np.where(is_crossed, omega_star - S_e, 0.0)
    crossing = through / ((1 - S_e) * (1 - S_i) + S_i * through)

    crossing = crossing * np.exp(-added_depth)
    weathered = S_e + (1 - S_e) * (1 - S_i) * crossing / (1 - S_i * crossing)

    return np.where(is_crossed, weathered, omega_star)


def weather_between(omega_star, delta_star, added_absorption):
    """
    returns omega* and delta* [um] of a regolith with absorbing fines between its grains: the absorption coefficient
    (1 - omega*) / delta* grows by added_absorption [um^-1] (l), and the scattering coefficient omega* / delta* stays
    """

    scattering = omega_star / delta_star
    extinction = 1.0 / delta_star + added_absorption

    return scattering / extinction, 1.0 / extinction


def weather_optics(params, lam, omega_star, delta_star):
    """
    returns omega* and delta* [um] of the regolith after space weathering, unchanged if weathering_fraction is 0
    weathering_fraction: volume of the agent per volume of grains; weathering_file: its n and k (read.read_optical_constants)
    weathering_site "inside": the agent is inside the grains, of index grain_n and mean light path grain_size [um]
    weathering_site "between": it is fines in the empty space between the grains, which fill 1 - porosity of the regolith
    """

    fraction = params["weathering_fraction"]
    if fraction == 0:
        return omega_star, delta_star
    n, k = read.read_optical_constants(params["weathering_file"], lam)

    if params["weathering_site"] == "inside":
        absorption = fraction * calculate_agent_absorption(lam, n, k, host_n=params["grain_n"])
        return weather_inside(omega_star, absorption * params["grain_size"], params["grain_n"]), delta_star

    absorption = fraction * (1.0 - params["porosity"]) * calculate_agent_absorption(lam, n, k, host_n=1.0)

    return weather_between(omega_star, delta_star, absorption)
