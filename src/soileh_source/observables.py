""" sums the disk points into what is observed: planet flux, eclipse depth and albedos """

import numpy as np

from soileh_source import melting
from soileh_source import phys_const as pc


def calculate_system(params, F_star, dlam):
    """
    calculates the starlight and the internal heat at the planet, as a dict
    F_star: flux at the stellar surface [W m^-2 um^-1]; dlam [um]
    """

    R_star, R_planet, a = params["Rstar"] * pc.R_SUN, params["Rp"] * pc.R_EARTH, params["a"] * pc.AU

    S = F_star * (R_star / a)**2                                         # at the planet [W m^-2 um^-1]
    S_bol = np.sum(S * dlam)                                             # [W m^-2]
    T_max = (2.0 / 3.0 * S_bol / pc.SIGMA_SB)**0.25                      # zero-albedo bare-rock dayside [K]
    F_int = pc.SIGMA_SB * params["T_int"]**4                             # [W m^-2]

    return dict(S=S, S_bol=S_bol, T_max=T_max, F_int=F_int, radius_ratio_squared=(R_planet / R_star)**2)


def calculate_planet_flux(mu, mu_weight, disk_points, melt, alpha, S):
    """
    returns the thermal and the reflected flux toward the observer per unit disk area [W m^-2 um^-1], and the part of the
    geometric albedo that comes from the melt's specular reflection
    alpha: observer phase angle [rad]; S: starlight at the planet [W m^-2 um^-1]
    """

    I_thermal = np.array([point["I_thermal"] for point in disk_points])
    I_reflected = np.array([point["I_reflected"] for point in disk_points])
    F_thermal = 2 * np.pi * (mu_weight * mu) @ I_thermal
    F_reflected = 2 * np.pi * (mu_weight * mu) @ I_reflected
    if melt is None or not melt["replaced"].any():
        return F_thermal, F_reflected, 0.0

    # a mirror sphere reflects R(alpha/2) / 4 of S, from the point halfway between star and observer, if melt covers that point
    melt["glint"] = bool(np.cos(alpha / 2) >= melt["mu_edge"])
    if melt["glint"]:
        F_reflected = F_reflected + float(melting.calculate_fresnel_reflectance(np.cos(alpha / 2), melt["n"])) / 4 * S

    # at zero phase that is the substellar point, which is always melt
    A_g_glint = float(melting.calculate_fresnel_reflectance(1.0, melt["n"])) / 4

    return F_thermal, F_reflected, A_g_glint


def calculate_eclipse_depth(F_planet, F_star, radius_ratio_squared):
    """ returns (R_planet / R_star)^2 F_planet / F_star, nan where the star has no flux """

    has_flux = F_star > 0

    return np.where(has_flux, radius_ratio_squared * F_planet / np.where(has_flux, F_star, 1), np.nan)


def calculate_albedos(mu, mu_weight, disk_points, F_reflected, A_g_glint, system, dlam):
    """
    returns the albedos (README.md, "Albedos") as a dict: geometric A_g, spherical A_s, at the observer's phase angle
    A_obs, each per wavelength, and Bond A_B
    """

    S = np.where(system["S"] > 0, system["S"], np.nan)
    I_zero_phase = np.array([point["I_reflected_zero_phase"] for point in disk_points])
    F_to_sky = np.array([point["F_reflected_to_sky"] for point in disk_points])

    return dict(A_g=2 * np.pi * (mu_weight * mu) @ I_zero_phase / S + A_g_glint,
                A_s=2 * mu_weight @ F_to_sky / S,
                A_B=float(2 * mu_weight @ (F_to_sky @ dlam) / system["S_bol"]),
                A_obs=F_reflected / S)
