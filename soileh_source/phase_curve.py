"""
the planet seen at any phase angle alpha: what each disk point sends toward the observer, summed over the visible disk
symbols as in column.py and observer.py; psi: azimuth about the substellar point, 0 toward the observer
the disk points keep their temperatures, which depend on mu0 only, and what their ring sends toward each alpha; shadows
are cast by a point star, or with soft shadows by the stellar disk, which also lights a twilight zone past the terminator
array axes: a phase angles; l wavelength; j layers; n columns; e exit nodes
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from soileh_source import grids
from soileh_source import sinter_melt
from soileh_source import observables
from soileh_source import observer
from soileh_source import planck
from soileh_source import scattering

# the names that moved to observer.py, kept here for the scripts that look for them in this module
from soileh_source.observer import (EXIT_PANEL_EDGES, N_EXIT_NODES, N_RING_NODES, build_view_weights,
                                    calculate_interpolation_weights, make_exit_nodes, make_ring_nodes, sum_seen_flux,
                                    sum_seen_pool, tabulate_emission, tabulate_single_scattering)


# ---------------------------------------------------------------- the phase angles
@dataclass
class PhaseGeometry:
    """
    the phase angles of a phase curve (prepare_phases)
        alpha       the phase angles [rad], (a)
        averages    the single and the multiple scattering of the phase function and the surges at each, (a, l) each;
                    None if the scattering is isotropic
    """

    alpha: np.ndarray
    averages: Optional[tuple]


def prepare_phases(params, lam, backscatter, theta_star):
    """
    returns the PhaseGeometry of params["phase_curve_angles"], None without them; the disk points take it when they are
    solved (disk_point.solve_disk_point), and keep what each ring sends to every alpha
    backscatter: the corrections to the reflected light of the surface that the points are of (scattering.build_backscatter)
    """

    if params["phase_curve_angles"] is None:
        return None

    alpha = np.radians(np.atleast_1d(np.asarray(params["phase_curve_angles"], dtype=float)))
    if not np.all((alpha >= 0) & (alpha <= np.pi)):
        raise ValueError(f"phase_curve_angles must lie within 0-180 deg, not {params['phase_curve_angles']}")

    phase_averages = None
    if backscatter is not None:
        averages = [scattering.calculate_phase_averages(backscatter, angle, theta_star, params["finite_star"], params["ld_u"])
                    for angle in alpha]
        phase_averages = (np.array([np.broadcast_to(single, lam.shape) for single, _ in averages]),
                          np.array([multiple for _, multiple in averages]))

    return PhaseGeometry(alpha=alpha, averages=phase_averages)


# ---------------------------------------------------------------- one ring of constant mu0
def pick_ring_flux(point):
    """ returns the thermal and the reflected flux of a ring of regolith toward each phase angle, (a, l) each, as its point kept it """

    if "ring_flux" not in point:
        raise ValueError("the disk points were solved without the phase angles; pass seen_at_phases=True to disk.solve_disk")

    return point["ring_flux"]


def calculate_melt_ring_flux(point, mu0, alpha, n, lam):
    """ returns the thermal flux toward the observer of a ring of melt at mu0, (a, l): emissivity 1 - R(mu) """

    mu, _, ring_weight = make_ring_nodes(mu0, alpha)
    emission = np.sum(ring_weight * mu * (1.0 - sinter_melt.calculate_fresnel_reflectance(mu, n)), axis=1)

    return np.outer(emission, planck.calculate_planck(lam, np.array(point["T"][0, 0])))


def calculate_night_flux(response, exit_response, facet_grid, night_point, alpha, *, n_mu, night_edge=0.0):
    """
    returns the thermal flux toward the observer of the night side, (a, l), on n_mu Gauss rings in mu0 < -night_edge;
    its columns, heated from below only, are the same everywhere since nothing carries heat sideways
    night_point: one solved point of the night side (disk_point.solve_disk_point)
    """

    # the same columns seen on every ring of the night side: add up the view weights of the rings
    node, node_weight = grids.make_gauss_nodes(n_mu)
    view_weights = 0
    for node_mu, weight in zip(node, node_weight):
        ring_mu0 = -(night_edge + (1.0 - night_edge) * node_mu)
        ring_views = observer.build_view_weights(facet_grid, night_point["columns"], *make_ring_nodes(ring_mu0, alpha))
        view_weights = view_weights + (1.0 - night_edge) * weight * ring_views
    B = planck.calculate_planck(response.lam, night_point["T"])

    return (observer.sum_seen_flux(view_weights, observer.tabulate_emission(exit_response, B))
            + observer.sum_seen_pool(view_weights, night_point["exchange_fraction"], exit_response.scattered_per_E,
                                     night_point["U_pool_thermal"]))


# ---------------------------------------------------------------- the phase curve
def calculate_phase_curve(params, response, disk, system, F_star, phases, *, exit_response, theta_star):
    """
    calculates the planet's flux toward the observer at each of params["phase_curve_angles"], as a dict: phase_angle
    [deg] (a); Fp [W m^-2 um^-1] and flux_ratio = (Rp/R*)^2 Fp/F*, each also _thermal and _reflected, (a, l); glint,
    where the melt's mirror reflection is seen (a); night_side, whether internal heat lights the night side, and
    night_point, its one solved point (None if dark)
    disk: the disk points to look at (disk.DiskSolution), solved with phases, which is prepare_phases of the same params
    system: the starlight and the internal heat (observables.PlanetSystem); F_star: flux at the stellar surface [W m^-2 um^-1]
    exit_response: response.calculate_exit_response(observer.make_exit_nodes()); theta_star: angular radius of the star [rad]
    """

    alpha, lam, S = phases.alpha, response.lam, system.S
    facet_grid, mu, mu_weight, disk_points, melt = disk.facet_grid, disk.mu, disk.mu_weight, disk.points, disk.melt

    # the rings of the day side: regolith, whose flux toward each alpha the points have kept, or melt
    replaced = np.zeros(mu.size, dtype=bool) if melt is None else melt["replaced"]

    def pick_ring(index):
        """ returns the thermal and the reflected flux toward the observer of ring index """
        if replaced[index]:
            return calculate_melt_ring_flux(disk_points[index], mu[index], alpha, melt["n"], lam), np.zeros((alpha.size, lam.size))
        return pick_ring_flux(disk_points[index])

    rings = [pick_ring(index) for index in range(mu.size)]
    F_thermal = np.einsum("k,kal->al", mu_weight, np.array([ring[0] for ring in rings]))
    F_reflected = np.einsum("k,kal->al", mu_weight, np.array([ring[1] for ring in rings]))

    # the twilight under a stellar disk: rings past the terminator where part of the disk is up
    night_edge, night_mu0 = 0.0, 0.0
    if facet_grid.disk_sources is not None:
        night_edge, night_mu0 = np.sin(theta_star), -1.0
        for weight, point in zip(disk.twilight_weight, disk.twilight_points):
            ring = pick_ring_flux(point)
            F_thermal, F_reflected = F_thermal + weight * ring[0], F_reflected + weight * ring[1]

    # the night side, if heated from below; without internal heat it is dark
    has_night_side = bool(system.F_int > 0)
    night_point = disk.solve_regolith(night_mu0) if has_night_side else None
    if has_night_side:
        F_thermal = F_thermal + calculate_night_flux(response, exit_response, facet_grid, night_point, alpha,
                                                     n_mu=params["n_mu"], night_edge=night_edge)

    # the melt's glint: a mirror sphere reflects R(alpha/2) / 4 of S, if melt covers the point halfway between star and observer
    glint = np.zeros(alpha.size, dtype=bool)
    if replaced.any():
        glint = np.cos(alpha / 2) >= melt["mu_edge"]
        reflectance = sinter_melt.calculate_fresnel_reflectance(np.cos(alpha / 2), melt["n"])
        F_reflected = F_reflected + np.where(glint, reflectance, 0.0)[:, None] / 4 * S[None, :]

    # collect the results
    F_planet = F_thermal + F_reflected
    flux_ratio, flux_ratio_thermal, flux_ratio_reflected = [
        observables.calculate_eclipse_depth(F, F_star, system.radius_ratio_squared) for F in (F_planet, F_thermal, F_reflected)]

    return dict(phase_angle=np.degrees(alpha), Fp=F_planet, Fp_thermal=F_thermal, Fp_reflected=F_reflected, flux_ratio=flux_ratio,
                flux_ratio_thermal=flux_ratio_thermal, flux_ratio_reflected=flux_ratio_reflected, glint=glint,
                night_side=has_night_side, night_point=night_point)
