""" sums the disk points into what is observed: planet flux, eclipse depth and albedos """

from dataclasses import dataclass

import numpy as np

from soileh_source import contribution
from soileh_source import sinter_melt
from soileh_source import phys_const as pc
from soileh_source import planck


@dataclass
class PlanetSystem:
    """
    the starlight and the internal heat at the planet
        S                       starlight at the planet [W m^-2 um^-1], (l)
        S_bol                   its sum over wavelength [W m^-2]
        T_max                   dayside temperature of a bare rock without albedo or redistribution [K]
        F_int                   internal heat flux [W m^-2]
        radius_ratio_squared    (R_planet / R_star)^2
    """

    S: np.ndarray
    S_bol: float
    T_max: float
    F_int: float
    radius_ratio_squared: float


def calculate_system(params, F_star, dlam):
    """
    calculates the starlight and the internal heat at the planet, as a PlanetSystem
    F_star: flux at the stellar surface [W m^-2 um^-1]; dlam [um]
    """

    R_star, R_planet, a = params["Rstar"] * pc.R_SUN, params["Rp"] * pc.R_EARTH, params["a"] * pc.AU

    S = F_star * (R_star / a)**2                                         # at the planet [W m^-2 um^-1]
    S_bol = np.sum(S * dlam)                                             # [W m^-2]
    T_max = (2.0 / 3.0 * S_bol / pc.SIGMA_SB)**0.25                      # zero-albedo bare-rock dayside [K]
    F_int = pc.SIGMA_SB * params["T_int"]**4                             # [W m^-2]
    if not S_bol + F_int > 0:
        raise ValueError("neither the star nor the interior heats the planet: the stellar spectrum sums to "
                         f"{S_bol:g} W m^-2 on this wavelength grid and T_int = {params['T_int']:g} K")

    return PlanetSystem(S=S, S_bol=S_bol, T_max=T_max, F_int=F_int, radius_ratio_squared=(R_planet / R_star)**2)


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
        F_reflected = F_reflected + float(sinter_melt.calculate_fresnel_reflectance(np.cos(alpha / 2), melt["n"])) / 4 * S

    # at zero phase that is the substellar point, which is always melt
    A_g_glint = float(sinter_melt.calculate_fresnel_reflectance(1.0, melt["n"])) / 4

    return F_thermal, F_reflected, A_g_glint


def calculate_eclipse_depth(F_planet, F_star, radius_ratio_squared):
    """ returns (R_planet / R_star)^2 F_planet / F_star, nan where the star has no flux """

    has_flux = F_star > 0

    return np.where(has_flux, radius_ratio_squared * F_planet / np.where(has_flux, F_star, 1), np.nan)


def calculate_sky_albedos(disk, system, dlam):
    """
    returns, as a dict, the spherical albedo A_s (l) and the Bond albedo A_B of a disk solution: the starlight that its
    points reflect to the sky over the starlight that the planet catches
    starlight_caught: that catch, in units of what the planet's cross section takes from a point star: 1 for one; under
    a stellar disk the day side and the twilight zone add up to more, and the reflected light counts both too
    """

    S = np.where(system.S > 0, system.S, np.nan)
    F_to_sky = np.array([point["F_reflected_to_sky"] for point in disk.points])
    if not disk.lighting.soft_shadows:
        return dict(A_s=2 * disk.mu_weight @ F_to_sky / S, A_B=float(2 * disk.mu_weight @ (F_to_sky @ dlam) / system.S_bol),
                    starlight_caught=1.0)

    # horizontal flux of the stellar disk at each point, over S; a point of melt keeps the point star's
    reflected = 2 * disk.mu_weight @ F_to_sky
    caught = 2 * disk.mu_weight @ np.array([point.get("horizontal_flux", mu0) for mu0, point in zip(disk.mu, disk.points)])
    for weight, point in zip(disk.twilight_weight, disk.twilight_points):
        reflected = reflected + 2 * weight * point["F_reflected_to_sky"]
        caught += 2 * weight * point["horizontal_flux"]

    return dict(A_s=reflected / S / caught, A_B=float(reflected @ dlam / system.S_bol / caught), starlight_caught=float(caught))


def calculate_effective_f(F_thermal_bol, A_B, starlight_caught, system):
    """
    returns f_eff, the thermal flux toward an observer over the starlight that the planet absorbs, per unit disk area,
    (F_thermal_bol - F_int) / [(1 - A_B) starlight_caught S_bol]: 2/3 for a smooth sphere in local equilibrium at full
    phase, whatever its albedo, and 1 for a flat disk; nan without starlight
    F_thermal_bol: thermal flux summed over wavelength [W m^-2], a number or one per phase angle
    """

    absorbed = (1.0 - A_B) * starlight_caught * system.S_bol

    return (F_thermal_bol - system.F_int) / absorbed if absorbed > 0 else F_thermal_bol * np.nan


def calculate_albedos(disk, F_reflected, A_g_glint, system, dlam):
    """
    returns the albedos as a dict, the first three per wavelength: A_g geometric (zero phase, with the melt's glint
    A_g_glint), A_s spherical, A_obs = F_reflected / S at the observer's phase angle, and A_B Bond
    """

    S = np.where(system.S > 0, system.S, np.nan)
    I_zero_phase = np.array([point["I_reflected_zero_phase"] for point in disk.points])

    return dict(A_g=2 * np.pi * (disk.mu_weight * disk.mu) @ I_zero_phase / S + A_g_glint,
                **calculate_sky_albedos(disk, system, dlam), A_obs=F_reflected / S)


# ---------------------------------------------------------------- what a run returns of each solution of the disk
def summarize_disk(disk, system, dlam, *, return_albedos=False):
    """
    returns what describes a disk solution (disk.DiskSolution), as a dict: its lighting, nodes, points, sintering, melt and
    energy balance, and with return_albedos A_s, A_B and starlight_caught
    """

    summary = dict(lighting=disk.lighting._asdict(), lit_sky_fractions=disk.lighting.lit_sky_fractions,
                   soft_shadows=disk.lighting.soft_shadows, mu=disk.mu, wmu=disk.mu_weight, disk_points=disk.points,
                   sinter=disk.sinter, melt=disk.melt, facet_grid=disk.facet_grid, twilight_mu=disk.twilight_mu, twilight_points=disk.twilight_points,
                   energy_ratio=np.array([point["energy_ratio"] for point in disk.points]))
    if return_albedos:
        summary.update(calculate_sky_albedos(disk, system, dlam))

    return summary


def summarize_eclipse(params, response, disk, system, F_star, alpha):
    """
    returns the eclipse spectrum of a disk solution and its diagnostics, as a dict: depth = (Rp/R*)^2 Fp/F*, the planet's
    flux Fp [W m^-2 um^-1] and the brightness temperature Tb [K], each also for thermal light alone (_thermal; depth
    and Fp for reflected light too); beaming, the bolometric flux over a zero-albedo bare-rock dayside's; what
    summarize_disk returns; and, if asked for, the albedos with f_eff (calculate_effective_f) and the contributions
    F_star: flux at the stellar surface [W m^-2 um^-1]; alpha: phase angle of the reflected light [rad]
    """

    lam, dlam = response.lam, response.dlam

    # sum over the disk
    F_thermal, F_reflected, A_g_glint = calculate_planet_flux(disk.mu, disk.mu_weight, disk.points, disk.melt, alpha, system.S)
    F_planet = F_thermal + F_reflected
    depth, depth_thermal, depth_reflected = [calculate_eclipse_depth(F, F_star, system.radius_ratio_squared)
                                             for F in (F_planet, F_thermal, F_reflected)]

    summary = summarize_disk(disk, system, dlam)
    summary.update(depth=depth, depth_thermal=depth_thermal, depth_reflected=depth_reflected, Fp=F_planet, Fp_thermal=F_thermal,
                   Fp_reflected=F_reflected, Tb=planck.calculate_brightness_temperature(lam, F_planet / np.pi),
                   Tb_thermal=planck.calculate_brightness_temperature(lam, F_thermal / np.pi),
                   beaming_thermal=np.sum(F_thermal * dlam) / (2.0 / 3.0 * system.S_bol + system.F_int),
                   beaming=np.sum(F_planet * dlam) / (2.0 / 3.0 * system.S_bol + system.F_int), contributions=None)
    if params["return_contributions"]:
        summary["contributions"] = contribution.calculate_disk_contributions(
            disk.mu, disk.mu_weight, disk.points, response.z_int, F_thermal, twilight_weight=disk.twilight_weight,
            twilight_points=disk.twilight_points)
    if params["return_albedos"]:
        summary.update(calculate_albedos(disk, F_reflected, A_g_glint, system, dlam))
        summary["f_eff"] = float(calculate_effective_f(np.sum(F_thermal * dlam), summary["A_B"], summary["starlight_caught"], system))

    return summary
