"""
the planet seen at any phase angle alpha: what each disk point sends toward the observer, summed over the visible disk
symbols as in column.py and observer.py; psi: azimuth about the substellar point, 0 toward the observer
the disk points keep their temperatures, which depend on mu0 only; shadows are cast by a point star, or with soft
shadows by the stellar disk, which also lights a twilight zone past the terminator
array axes: a phase angles; l wavelength; j layers; n columns; e exit nodes
"""

import numpy as np

from soileh_source import grids
from soileh_source import melting
from soileh_source import observables
from soileh_source import observer
from soileh_source import planck
from soileh_source import scattering

# the names that moved to observer.py, kept here for the scripts that look for them in this module
from soileh_source.observer import (EXIT_PANEL_EDGES, N_EXIT_NODES, build_view_weights, calculate_interpolation_weights,
                                    calculate_point_intensity, calculate_seen_flux, make_exit_nodes, sum_seen_flux, sum_seen_pool,
                                    tabulate_emission, tabulate_single_scattering)

N_RING_NODES = 32               # Gauss nodes in psi on the part of each ring of constant mu0 that the observer sees


# ---------------------------------------------------------------- one ring of constant mu0
def make_ring_nodes(mu0, alpha):
    """
    returns mu, Delta [rad] and the weights of Gauss nodes on the part of the ring at mu0 that the observer sees, for each
    phase angle alpha [rad], (a, N_RING_NODES); the weights integrate over psi in [0, 2 pi), both halves of the ring
    """

    sin_zenith = np.sqrt(1 - mu0**2)
    cos_alpha, sin_alpha = np.cos(alpha)[:, None], np.sin(alpha)[:, None]

    # azimuth where the ring crosses the observer's horizon, mu = 0
    with np.errstate(divide="ignore", invalid="ignore"):
        cos_psi_max = np.where(sin_zenith * sin_alpha > 0, -mu0 * cos_alpha / (sin_zenith * sin_alpha),
                               np.where(mu0 * cos_alpha > 0, -1.0, 1.0))
    psi_max = np.arccos(np.clip(cos_psi_max, -1.0, 1.0))

    # Gauss nodes on the arc seen, twice for the mirror half
    node, node_weight = grids.make_gauss_nodes(N_RING_NODES)
    psi, weight = psi_max * node, 2 * psi_max * node_weight

    # observer's zenith cosine at each node, and the azimuth between star and observer there, from spherical triangles
    mu = np.clip(mu0 * cos_alpha + sin_zenith * sin_alpha * np.cos(psi), 0.0, 1.0)
    sin_view = np.sqrt(1 - mu**2)
    with np.errstate(divide="ignore", invalid="ignore"):
        cos_Delta = np.where(sin_zenith * sin_view > 0, (cos_alpha - mu0 * mu) / (sin_zenith * sin_view), 1.0)

    return mu, np.arccos(np.clip(cos_Delta, -1.0, 1.0)), weight


def calculate_ring_flux(response, exit_response, facet_grid, point, mu0, alpha, S, backscatter, phase_averages):
    """ returns the thermal and the reflected flux toward the observer of the ring of regolith at mu0, int I mu dpsi, (a, l) each """

    view_weights = observer.build_view_weights(facet_grid, point, *make_ring_nodes(mu0, alpha))

    return observer.calculate_seen_flux(response, exit_response, point, view_weights, S, backscatter, phase_averages)


def calculate_melt_ring_flux(point, mu0, alpha, n, lam):
    """ returns the thermal flux toward the observer of a ring of melt at mu0, (a, l): emissivity 1 - R(mu) """

    mu, _, ring_weight = make_ring_nodes(mu0, alpha)
    emission = np.sum(ring_weight * mu * (1.0 - melting.calculate_fresnel_reflectance(mu, n)), axis=1)

    return np.outer(emission, planck.calculate_planck(lam, np.array(point["T"][0, 0])))


def calculate_night_flux(response, exit_response, facet_grid, night_point, alpha, n_mu, night_edge=0.0):
    """
    returns the thermal flux toward the observer of the night side, (a, l), on n_mu Gauss rings in mu0 < -night_edge;
    its columns, heated from below only, are the same everywhere since nothing carries heat sideways
    """

    node, node_weight = grids.make_gauss_nodes(n_mu)
    view_weights = sum((1.0 - night_edge) * weight
                       * observer.build_view_weights(facet_grid, night_point, *make_ring_nodes(-(night_edge + (1.0 - night_edge) * mu0), alpha))
                       for mu0, weight in zip(node, node_weight))
    B = planck.calculate_planck(response.lam, night_point["T"])

    return (observer.sum_seen_flux(view_weights, observer.tabulate_emission(exit_response, B))
            + observer.sum_seen_pool(view_weights, night_point["exchange_fraction"], exit_response["per_E"],
                                     night_point["U_pool_thermal"]))


# ---------------------------------------------------------------- the phase curve
def calculate_phase_curve(params, response, exit_response, disk, system, F_star, backscatter, theta_star, map_points=map):
    """
    calculates the planet's flux toward the observer at each of params["phase_curve_angles"], as a dict (README.md, "Phase curves")
    disk: the disk points to look at (disk.DiskSolution); F_star: flux at the stellar surface [W m^-2 um^-1]
    exit_response: response.calculate_exit_response(observer.make_exit_nodes()); map_points: e.g. the map of a thread pool
    """

    alpha = np.radians(np.atleast_1d(np.asarray(params["phase_curve_angles"], dtype=float)))
    if not np.all((alpha >= 0) & (alpha <= np.pi)):
        raise ValueError(f"phase_curve_angles must lie within 0-180 deg, not {params['phase_curve_angles']}")
    lam, S = response.lam, system["S"]
    facet_grid, mu, mu_weight, disk_points, melt = disk.facet_grid, disk.mu, disk.mu_weight, disk.points, disk.melt

    # the phase function and surges at each phase angle
    phase_averages = None
    if backscatter is not None:
        averages = [scattering.calculate_phase_averages(backscatter, angle, theta_star, params["finite_star"], params["ld_u"])
                    for angle in alpha]
        phase_averages = (np.array([np.broadcast_to(single, lam.shape) for single, _ in averages]),
                          np.array([multiple for _, multiple in averages]))

    # the rings of the day side, regolith or melt
    replaced = np.zeros(mu.size, dtype=bool) if melt is None else melt["replaced"]

    def calculate_ring(index):
        """ returns the thermal and the reflected flux toward the observer of ring index """
        if replaced[index]:
            return calculate_melt_ring_flux(disk_points[index], mu[index], alpha, melt["n"], lam), np.zeros((alpha.size, lam.size))
        return calculate_ring_flux(response, exit_response, facet_grid, disk_points[index], mu[index], alpha, S, backscatter,
                                   phase_averages)

    rings = list(map_points(calculate_ring, range(mu.size)))
    F_thermal = np.einsum("k,kal->al", mu_weight, np.array([ring[0] for ring in rings]))
    F_reflected = np.einsum("k,kal->al", mu_weight, np.array([ring[1] for ring in rings]))

    # the twilight under a stellar disk: rings past the terminator where part of the disk is up
    night_edge, night_mu0 = 0.0, 0.0
    if facet_grid.disk_sources is not None:
        night_edge, night_mu0 = np.sin(theta_star), -1.0
        for mu0, weight, point in zip(disk.twilight_mu, disk.twilight_weight, disk.twilight_points):
            ring = calculate_ring_flux(response, exit_response, facet_grid, point, mu0, alpha, S, backscatter, phase_averages)
            F_thermal, F_reflected = F_thermal + weight * ring[0], F_reflected + weight * ring[1]

    # the night side, if heated from below; without internal heat it is dark
    has_night_side = bool(system["F_int"] > 0)
    if has_night_side:
        F_thermal = F_thermal + calculate_night_flux(response, exit_response, facet_grid, disk.solve_regolith(night_mu0), alpha,
                                                     params["n_mu"], night_edge)

    # the melt's glint: a mirror sphere reflects R(alpha/2) / 4 of S, if melt covers the point halfway between star and observer
    glint = np.zeros(alpha.size, dtype=bool)
    if replaced.any():
        glint = np.cos(alpha / 2) >= melt["mu_edge"]
        reflectance = melting.calculate_fresnel_reflectance(np.cos(alpha / 2), melt["n"])
        F_reflected = F_reflected + np.where(glint, reflectance, 0.0)[:, None] / 4 * S[None, :]

    # collect the results
    F_planet = F_thermal + F_reflected
    flux_ratio, flux_ratio_thermal, flux_ratio_reflected = [
        observables.calculate_eclipse_depth(F, F_star, system["radius_ratio_squared"]) for F in (F_planet, F_thermal, F_reflected)]

    return dict(phase_angle=np.degrees(alpha), Fp=F_planet, Fp_thermal=F_thermal, Fp_reflected=F_reflected, flux_ratio=flux_ratio,
                flux_ratio_thermal=flux_ratio_thermal, flux_ratio_reflected=flux_ratio_reflected, glint=glint,
                night_side=has_night_side)
