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
from soileh_source.parameters import list_phase_curve_angles

# the names that moved to observer.py, kept here for the scripts that look for them in this module
from soileh_source.observer import (EXIT_PANEL_EDGES, N_EXIT_NODES, N_RING_NODES, build_view_weights,
                                    calculate_interpolation_weights, make_exit_nodes, make_ring_nodes, sum_seen_flux,
                                    sum_seen_pool, tabulate_emission, tabulate_single_scattering)


# results of calculate_phase_curve whose first axis is the phase angle
BY_PHASE_ANGLE = ("phase_angle", "Fp", "Fp_thermal", "Fp_reflected", "flux_ratio", "flux_ratio_thermal", "flux_ratio_reflected",
                  "glint", "ring_weights", "crescent_weights", "ring_thermal", "night_thermal", "horizon_mu", "horizon_points",
                  "horizon_weights")

# weights of the rings toward a phase angle
N_WEIGHT_NODES = 64             # least number of Gauss nodes on each part of a zone of the disk
N_LOCAL_RINGS = 7               # rings that carry the intensity from node to node where the observer sees a zone in part
HORIZON_MARGIN = 1e-9           # in mu0; a ring closer than this below the horizon counts as hidden, whatever rounding does

# past a quarter phase, a ring solved at the horizon ends the polynomials there, so that they need not reach past the
# rings in sight, which would make the phase curve step wherever the horizon crosses a ring
HORIZON_OFFSET = 1e-4           # relative: the ring sits at mu0 = (1 - HORIZON_OFFSET) sin(alpha), where a sliver of it is seen
QUARTER_BLEND = np.radians(5.0)  # past a quarter phase, the sums before and after blend over this, so that 90 deg doesn't step
HORIZON_FADE = (0.1, 0.5)       # the disk's ring next below fades out between these distances from it, in the spacing of
                                # the disk's rings there, so that no two rings crowd the polynomials and nothing steps

# a crescent thinner than the disk nodes resolve gets rings of its own
N_RINGS_SEEN_MIN = 3            # rings that a crescent must hold to do without
N_CRESCENT_RINGS = 5            # rings solved between the terminator and the horizon of the thickest such crescent
MIN_CRESCENT_WIDTH = 1e-6       # in mu0; a thinner crescent, as at a phase angle of 180 deg, sends nothing


# ---------------------------------------------------------------- the phase angles
@dataclass
class PhaseGeometry:
    """
    the phase angles that the planet is seen at (prepare_phases)
        alpha       the phase angles [rad], (a)
        averages    the single and the multiple scattering of the phase function and the surges at each, (a, l) each;
                    None if the scattering is isotropic
    """

    alpha: np.ndarray
    averages: Optional[tuple]


def pick_phase_geometry(phases, index):
    """ returns a PhaseGeometry of one of the phase angles of phases, as a ring at the horizon is seen from """

    averages = None if phases.averages is None else tuple(average[index:index + 1] for average in phases.averages)

    return PhaseGeometry(alpha=phases.alpha[index:index + 1], averages=averages)


def prepare_phases(params, lam, backscatter, alpha_eclipse, theta_star):
    """
    returns the PhaseGeometry of a run: alpha_eclipse [rad], that of the eclipse spectrum, first (without return_eclipse,
    left out), then those of the phase curve (parameters.list_phase_curve_angles); the disk points take it when they are solved
    (disk_point.solve_disk_point), and keep what each ring sends to every alpha
    backscatter: the corrections to the reflected light of the surface that the points are of (scattering.build_backscatter)
    """

    curve_angles = list_phase_curve_angles(params)
    alpha = np.zeros(0) if curve_angles is None else np.radians(curve_angles)
    if not np.all((alpha >= 0) & (alpha <= np.pi)):
        raise ValueError(f"phase_curve_angles must lie within 0-180 deg, not {params['phase_curve_angles']}")
    if params["return_eclipse"]:
        alpha = np.r_[alpha_eclipse, alpha]

    phase_averages = None
    if backscatter is not None:
        averages = [scattering.calculate_phase_averages(backscatter, angle, theta_star, params["finite_star"], params["ld_u"])
                    for angle in alpha]
        phase_averages = (np.array([np.broadcast_to(single, lam.shape) for single, _ in averages]),
                          np.array([multiple for _, multiple in averages]))

    return PhaseGeometry(alpha=alpha, averages=phase_averages)


# ---------------------------------------------------------------- one ring of constant mu0
def pick_ring_flux(point):
    """
    returns the thermal and the reflected flux of a ring toward each phase angle, (a, l) each, as its point kept it: one
    row for each angle of prepare_phases, the eclipse's first with return_eclipse, then the phase curve's, so that
    out["phase_curve"]'s rows are these less the first with return_eclipse, and all of them without; a ring at the
    horizon (solve_horizon_rings) has one row, toward its own angle
    """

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


def calculate_melt_night_flux(night_point, alpha, n, lam, *, n_mu, night_edge=0.0):
    """ returns the thermal flux toward the observer of a night side of melt, (a, l), on n_mu Gauss rings in mu0 < -night_edge """

    node, node_weight = grids.make_gauss_nodes(n_mu)

    return sum((1.0 - night_edge) * weight * calculate_melt_ring_flux(night_point, -(night_edge + (1.0 - night_edge) * node_mu),
                                                                      alpha, n, lam)
               for node_mu, weight in zip(node, node_weight))


# ---------------------------------------------------------------- weights of the rings
def evaluate_lagrange_basis(nodes, points):
    """ returns the polynomials that are 1 at one of nodes and 0 at the others, at points, (points, nodes) """

    if nodes.size == 1:
        return np.ones((points.size, 1))

    # barycentric form, exact at the nodes themselves; an interval of length 4 keeps the products near 1
    scale = 4.0 / (nodes.max() - nodes.min())
    barycentric = 1.0 / np.prod(scale * (nodes[:, None] - nodes[None, :]) + np.eye(nodes.size), axis=1)
    distance = scale * (points[:, None] - nodes[None, :])
    at_node = distance == 0
    terms = barycentric / np.where(at_node, 1.0, distance)

    return np.where(at_node.any(axis=1, keepdims=True), at_node, terms / terms.sum(axis=1, keepdims=True))


def evaluate_local_basis(nodes, points, n_local):
    """ as evaluate_lagrange_basis, with each point on the polynomials through the n_local nodes around it (nodes rising) """

    if nodes.size <= n_local:
        return evaluate_lagrange_basis(nodes, points)

    first = np.clip(np.searchsorted(nodes, points) - n_local // 2, 0, nodes.size - n_local)
    basis = np.zeros((points.size, nodes.size))
    for start in np.unique(first):
        here = first == start
        basis[here, start:start + n_local] = evaluate_lagrange_basis(nodes[start:start + n_local], points[here])

    return basis


def weigh_zone(mu, mu_weight, zone, lower, upper, seen, node, node_weight, alpha, past_quarter, ring_mu):
    """
    returns the weights of the rings of one zone of the disk (zone, indices into mu) toward one phase angle alpha [rad],
    and that of the ring at the horizon ring_mu (0 if it is not in the zone): with past_quarter, the rings above the
    horizon are hidden and the polynomials end at ring_mu; without it, the sum of a quarter phase or less
    seen: the node-summed visibility of the zone's rings toward alpha (observer.calculate_ring_node_visibility)
    node, node_weight: Gauss nodes on [0, 1] for the integrals
    """

    zone_weights, horizon_weight = np.zeros(zone.size), 0.0
    horizon = np.sin(alpha)

    # every ring of the zone seen whole: the nodes' own weights
    if not past_quarter and horizon <= lower:
        return mu_weight[zone], horizon_weight

    # the rings that the observer sees any of, up to top; past a quarter phase, a ring at the horizon is hidden,
    # so that phase angles that differ by rounding, as 1/12 and 11/12 of an orbit, see the same rings
    top = min(upper, horizon) if past_quarter else upper
    limit = top - HORIZON_MARGIN if past_quarter and top == horizon else top
    inside = (mu[zone] < limit) & (seen > 0)

    # the ring at the horizon, if this zone holds it, and the share of the disk's ring next below it
    has_horizon = bool(past_quarter and lower < ring_mu < upper)
    if has_horizon:
        inside &= mu[zone] < ring_mu
    if not (inside.any() or has_horizon):
        return zone_weights, horizon_weight
    share = 1.0
    if has_horizon and inside.any():
        in_sight = mu[zone][inside]
        spacing = in_sight[-1] - (in_sight[-2] if in_sight.size > 1 else lower)
        ramp = np.clip(((ring_mu - in_sight[-1]) / spacing - HORIZON_FADE[0]) / (HORIZON_FADE[1] - HORIZON_FADE[0]), 0, 1)
        share = float(ramp * ramp * (3 - 2 * ramp))             # smooth at both ends, so the curve doesn't kink there
    nodes = np.r_[mu[zone][inside], ring_mu] if has_horizon else mu[zone][inside]

    # the visibility times each polynomial, integrated over the parts of the zone on either side of the horizon;
    # below it the visibility ends as the distance to the horizon to the power 3/2, which the square of the
    # node's distance turns into a polynomial
    parts = np.unique(np.clip([lower, horizon, top], lower, top))

    def integrate(nodes):
        """ returns the visibility times the polynomial of each node, integrated over the zone in sight """
        weight_nodes = np.zeros(nodes.size)
        for part_lower, part_upper in zip(parts[:-1], parts[1:]):
            width = part_upper - part_lower
            points, point_weight = part_lower + width * node, width * node_weight
            if part_upper == horizon:
                points, point_weight = part_upper - width * (1 - node)**2, width * 2 * (1 - node) * node_weight
            visibility = observer.calculate_ring_visibility(points, np.array([alpha]))[0]
            if past_quarter:
                basis = evaluate_local_basis(nodes, points, N_LOCAL_RINGS)
            else:
                basis = evaluate_lagrange_basis(nodes, points)
            weight_nodes += (point_weight * visibility) @ basis
        return weight_nodes

    weight_nodes = integrate(nodes) * share
    if share < 1.0:
        without = integrate(np.delete(nodes, -2))
        weight_nodes[:-2] += (1.0 - share) * without[:-1]
        weight_nodes[-1] += (1.0 - share) * without[-1]
    zone_weights[inside] = weight_nodes[:np.count_nonzero(inside)] / seen[inside]
    if has_horizon:
        horizon_weight = weight_nodes[-1] / observer.calculate_ring_node_visibility(ring_mu, alpha)[0, 0]

    return zone_weights, horizon_weight


def calculate_ring_weights(mu, mu_weight, mu_edges, alpha, horizon_mu=None):
    """
    returns the weights (a, k) that sum the fluxes of the rings at the disk nodes mu (k) into the flux of the day side
    toward each phase angle alpha [rad] (a); with horizon_mu, also those (a) of the ring at the horizon of each angle
    the observer's horizon cuts the rings at mu0 < sin(alpha), and past a quarter phase it hides those above, so the flux
    of a ring is not smooth in mu0 and the nodes' own weights mu_weight misjudge it, a thin crescent most of all
    the flux of a ring over what a smooth sphere of unit intensity shows of it, the mean intensity seen, is smooth:
    polynomials carry it from node to node, and the visibility (observer.calculate_ring_visibility) is integrated as it
    is; the ring's own flux is summed on the ring's nodes, and so is what it is divided by
    (observer.calculate_ring_node_visibility)
    mu_edges: the mu0 that bound the zones of the disk, each with its own nodes; a zone that the horizon doesn't reach
    keeps mu_weight
    horizon_mu: the mu0 of a ring just inside the horizon for each angle (a), nan for none (place_horizon_rings); the
    polynomials of the zone that the horizon cuts end at it, and the disk's ring next below fades out as it nears it
    (HORIZON_FADE, a smoothstep): the weights are those with it times its share, plus those without it times the rest;
    over QUARTER_BLEND past 90 deg, the sum of a quarter phase blends into that one by a smoothstep (weigh_zone)
    """

    weights, horizon_weights = np.zeros((alpha.size, mu.size)), np.zeros(alpha.size)
    for lower, upper in zip(mu_edges[:-1], mu_edges[1:]):
        zone = np.flatnonzero((mu > lower) & (mu < upper))
        seen = observer.calculate_ring_node_visibility(mu[zone], alpha)
        node, node_weight = grids.make_gauss_nodes(max(N_WEIGHT_NODES, 2 * zone.size))
        for index in range(alpha.size):
            ring_mu = np.nan if horizon_mu is None else horizon_mu[index]
            weigh = (mu, mu_weight, zone, lower, upper, seen[index], node, node_weight, alpha[index])

            # just past a quarter phase, the sum of a quarter phase blends into the one past it, so that nothing steps at 90 deg
            past = alpha[index] - np.pi / 2
            if 0 < past < QUARTER_BLEND:
                ramp = past / QUARTER_BLEND
                share = ramp * ramp * (3 - 2 * ramp)
                before, after = weigh_zone(*weigh, False, np.nan), weigh_zone(*weigh, True, ring_mu)
                zone_weights, horizon_weight = [(1 - share) * x + share * y for x, y in zip(before, after)]
            else:
                zone_weights, horizon_weight = weigh_zone(*weigh, past > 0, ring_mu)
            weights[index, zone] = zone_weights
            if np.isfinite(ring_mu) and lower < ring_mu < upper:
                horizon_weights[index] = horizon_weight

    return weights if horizon_mu is None else (weights, horizon_weights)


def find_thin_crescents(disk, alpha):
    """
    returns the indices of the phase angles alpha [rad] at which the day side is a crescent that holds fewer than
    N_RINGS_SEEN_MIN of the disk's rings, thickest first
    """

    horizon = np.sin(alpha)
    lowest = disk.mu[disk.mu < disk.mu_edges[1]]

    return [index for index in np.argsort(-horizon) if alpha[index] > np.pi / 2 and horizon[index] > MIN_CRESCENT_WIDTH
            and np.count_nonzero(lowest < horizon[index] - HORIZON_MARGIN) < N_RINGS_SEEN_MIN]


def place_horizon_rings(disk, alpha):
    """
    returns the mu0 of the ring at the horizon for each phase angle alpha [rad], (a): just inside the horizon past a
    quarter phase, where the disk's rings carry the crescent; nan where none is needed (before a quarter phase, at 180
    deg, and for the thin crescents that sum_thin_crescents gives rings of their own)
    """

    horizon_mu = np.full(alpha.size, np.nan)
    past_quarter = (alpha > np.pi / 2) & (np.sin(alpha) > MIN_CRESCENT_WIDTH)
    thin = find_thin_crescents(disk, alpha) if disk.solve_terminator is not None else []
    for index in np.flatnonzero(past_quarter):
        if index not in thin:
            horizon_mu[index] = (1.0 - HORIZON_OFFSET) * np.sin(alpha[index])

    return horizon_mu


def solve_horizon_rings(disk, horizon_mu, alpha, lam):
    """
    solves the rings at the horizon (place_horizon_rings), each of the surface of the zone that it lies in and seen
    from its own phase angle alone, and returns them as a list over the phase angles (None where none is) with the
    thermal and the reflected flux of each toward its angle, (a, l) each
    """

    replaced = np.zeros(disk.mu.size, dtype=bool) if disk.melt is None else disk.melt["replaced"]

    def solve(index):
        """ solves the ring at the horizon of phase angle index, of the surface of the zone that holds it: melt, rock or regolith """
        ring_mu = horizon_mu[index]
        edge = int(np.clip(np.searchsorted(disk.mu_edges, ring_mu) - 1, 0, disk.mu_edges.size - 2))
        zone = np.flatnonzero((disk.mu > disk.mu_edges[edge]) & (disk.mu < disk.mu_edges[edge + 1]))
        if zone.size and replaced[zone].all():
            return disk.solve_melt(ring_mu, phase_index=index)
        if zone.size and all(disk.points[k].get("sintered", False) for k in zone):
            return disk.solve_rock(ring_mu, phase_index=index)
        return disk.solve_regolith(ring_mu, phase_index=index)

    # one solve for each distinct angle, the eclipse's first, so that it keeps the contributions
    wanted = np.flatnonzero(np.isfinite(horizon_mu))
    first = {}
    for index in wanted:
        first.setdefault(float(alpha[index]), index)
    distinct = sorted(first.values())
    solved = dict(zip(distinct, disk.map_points(solve, distinct)))
    points = [solved[first[float(alpha[index])]] if index in wanted else None for index in range(alpha.size)]
    solved = {index: points[index] for index in wanted}
    F_thermal, F_reflected = np.zeros((alpha.size, lam.size)), np.zeros((alpha.size, lam.size))
    for index, point in solved.items():
        ring = pick_ring_flux(point)
        F_thermal[index], F_reflected[index] = ring[0][0], ring[1][0]

    return points, F_thermal, F_reflected


def sum_thin_crescents(disk, alpha, F_thermal, F_reflected):
    """
    replaces the day side's flux toward the phase angles alpha [rad] at which it is a crescent that holds fewer than
    N_RINGS_SEEN_MIN of the disk's rings: such a crescent gets N_CRESCENT_RINGS rings of its own, solved between the
    terminator and the observer's horizon, mu0 = sin(alpha); the thinner crescents that hold enough of those share them
    F_thermal, F_reflected: the day side's flux from the disk's rings, (a, l) each, changed in place
    returns the mu0 and the points solved, and their weights toward each phase angle (a, k), zero where the disk's rings serve
    """

    horizon = np.sin(alpha)
    thin = find_thin_crescents(disk, alpha)
    crescent_mu, crescent_points, crescent_weights = [], [], [np.zeros((alpha.size, 0))]
    node, node_weight = grids.make_gauss_nodes(N_CRESCENT_RINGS)
    while thin and disk.solve_terminator is not None:

        # rings for the thickest crescent left, which also serve the thinner ones that hold enough of them
        top = horizon[thin[0]]
        mu, mu_weight = top * node, top * node_weight
        points = list(disk.map_points(disk.solve_terminator, mu))
        served = [index for index in thin
                  if np.count_nonzero(mu < horizon[index] - HORIZON_MARGIN) >= min(N_RINGS_SEEN_MIN, N_CRESCENT_RINGS)]
        weights = calculate_ring_weights(mu, mu_weight, np.array([0.0, top]), alpha[served])
        rings = [pick_ring_flux(point) for point in points]
        F_thermal[served] = np.einsum("ak,kal->al", weights, np.array([ring[0][served] for ring in rings]))
        F_reflected[served] = np.einsum("ak,kal->al", weights, np.array([ring[1][served] for ring in rings]))
        thin = [index for index in thin if index not in served]
        crescent_mu.extend(mu)
        crescent_points.extend(points)
        crescent_weights.append(np.zeros((alpha.size, mu.size)))
        crescent_weights[-1][served] = weights

    return np.array(crescent_mu), crescent_points, np.concatenate(crescent_weights, axis=1)


# ---------------------------------------------------------------- the phase curve
def calculate_phase_curve(params, response, disk, system, F_star, phases, *, exit_response, theta_star):
    """
    calculates the planet's flux toward the observer at each phase angle of phases, as a dict: phase_angle [deg] (a); Fp [W m^-2 um^-1] and flux_ratio = (Rp/R*)^2 Fp/F*, each also _thermal and _reflected, (a, l); glint,
    where the melt's mirror reflection is seen (a); night_side, whether internal heat lights the night side, and
    night_point, its one solved point (None if dark); crescent_mu, crescent_points: the rings solved for crescents too
    thin for the disk's own (sum_thin_crescents); and for the contributions ring_weights and crescent_weights, of the disk's
    rings and of those (a, k), horizon_mu, horizon_points and horizon_weights, the rings at the horizon (a; nan, None and 0
    where none is, place_horizon_rings; each ring's ring_flux has one row, toward its own angle), ring_thermal, the thermal flux of each of the disk's rings (a, k, l), and night_thermal, that of
    the night side (a, l)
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

    # and past a quarter phase a ring at the horizon of each angle, which ends the polynomials there
    rings = [pick_ring(index) for index in range(mu.size)]
    horizon_mu = place_horizon_rings(disk, alpha)
    explain = (lambda reason: None) if disk.progress is None else disk.progress.explain
    explain("horizon")
    horizon_points, horizon_thermal, horizon_reflected = solve_horizon_rings(disk, horizon_mu, alpha, lam)
    ring_weights, horizon_weights = calculate_ring_weights(mu, mu_weight, disk.mu_edges, alpha, horizon_mu)
    ring_thermal = np.array([ring[0] for ring in rings])
    F_thermal = np.einsum("ak,kal->al", ring_weights, ring_thermal) + horizon_weights[:, None] * horizon_thermal
    F_reflected = np.einsum("ak,kal->al", ring_weights, np.array([ring[1] for ring in rings])) + horizon_weights[:, None] * horizon_reflected
    explain("thin crescents")
    crescent_mu, crescent_points, crescent_weights = sum_thin_crescents(disk, alpha, F_thermal, F_reflected)
    served = crescent_weights.any(axis=1)
    ring_weights, horizon_weights = np.where(served[:, None], 0.0, ring_weights), np.where(served, 0.0, horizon_weights)

    # the twilight under a stellar disk: rings past the terminator where part of the disk is up
    night_edge, night_mu0 = 0.0, 0.0
    if facet_grid.disk_sources is not None:
        night_edge, night_mu0 = np.sin(theta_star), -1.0
        for weight, point in zip(disk.twilight_weight, disk.twilight_points):
            ring = pick_ring_flux(point)
            F_thermal, F_reflected = F_thermal + weight * ring[0], F_reflected + weight * ring[1]

    # the night side, if heated from below, of the surface that the caps leave past the terminator; without internal
    # heat it is dark
    has_night_side = bool(system.F_int > 0)
    solve_night = disk.solve_regolith if disk.solve_past_terminator is None else disk.solve_past_terminator
    explain("night side")
    night_point = solve_night(night_mu0) if has_night_side else None
    night_thermal = np.zeros(F_thermal.shape)
    if has_night_side:
        if night_point.get("melt", False):
            night_thermal = calculate_melt_night_flux(night_point, alpha, params["melt_n"], lam, n_mu=params["n_mu"],
                                                      night_edge=night_edge)
        else:
            rock = night_point.get("sintered", False)
            night_thermal = calculate_night_flux(disk.rock.response if rock else response,
                                                 disk.rock.exit_response if rock else exit_response,
                                                 night_point.get("facet_grid", facet_grid), night_point, alpha,
                                                 n_mu=params["n_mu"], night_edge=night_edge)
        F_thermal = F_thermal + night_thermal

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
                ring_weights=ring_weights, crescent_weights=crescent_weights, ring_thermal=ring_thermal.transpose(1, 0, 2), night_thermal=night_thermal,
                horizon_mu=horizon_mu, horizon_points=horizon_points, horizon_weights=horizon_weights,
                night_side=has_night_side, night_point=night_point, crescent_mu=crescent_mu, crescent_points=crescent_points)


def pick_phase_angles(seen, which):
    """ returns the results of calculate_phase_curve at some of its phase angles; which: an index or a slice """

    return {name: value[which] if name in BY_PHASE_ANGLE else value for name, value in seen.items()}
