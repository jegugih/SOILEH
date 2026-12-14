"""
the planet seen at any phase angle alpha: what each disk point sends toward the observer, summed over the visible disk
symbols as in column.py; mu0, mu: cosines of the stellar and observer zenith angles at a point of the surface
psi: azimuth about the substellar point, 0 toward the observer; Delta: azimuth between star and observer seen from a point
the disk points keep the temperatures solved for the eclipse, which depend on mu0 only; shadows are cast by a point star,
or with soft shadows by the stellar disk, which also lights a twilight zone past the terminator
array axes: a phase angles; l wavelength; j layers; n columns; e exit nodes
"""

import numpy as np

from soileh_source import facets
from soileh_source import grids
from soileh_source import melting
from soileh_source import observables
from soileh_source import planck
from soileh_source import scattering

# exit cosines at which each column's intensity is tabulated: Gauss nodes on panels that crowd toward grazing exit
EXIT_PANEL_EDGES = np.array([0.0, 0.002, 0.01, 0.04, 0.15, 0.4, 1.0])
N_EXIT_NODES = 8                # per panel; interpolation in a panel is within 1e-5 of the formal solution at any exit

N_RING_NODES = 32               # Gauss nodes in psi on the part of each ring of constant mu0 that the observer sees
N_TWILIGHT_RINGS = 4            # Gauss rings in mu0 across the twilight zone of a stellar disk


# ---------------------------------------------------------------- exit cosines
def make_exit_nodes():
    """ returns the exit cosines at which intensities are tabulated, N_EXIT_NODES per panel """

    node, _ = grids.make_gauss_nodes(N_EXIT_NODES)
    lower, upper = EXIT_PANEL_EDGES[:-1, None], EXIT_PANEL_EDGES[1:, None]

    return (lower + (upper - lower) * node).ravel()


def calculate_interpolation_weights(exit_cosines):
    """
    returns, for each exit cosine, the indices of the exit nodes of its panel and the weights of Lagrange interpolation
    through them, (n, N_EXIT_NODES) each
    """

    node, _ = grids.make_gauss_nodes(N_EXIT_NODES)
    barycentric = 1.0 / np.prod(node[:, None] - node[None, :] + np.eye(N_EXIT_NODES), axis=1)

    # panel of each exit cosine, and its position there in [0, 1]
    panel = np.clip(np.searchsorted(EXIT_PANEL_EDGES, exit_cosines, side="right") - 1, 0, EXIT_PANEL_EDGES.size - 2)
    position = (exit_cosines - EXIT_PANEL_EDGES[panel]) / (EXIT_PANEL_EDGES[panel + 1] - EXIT_PANEL_EDGES[panel])

    # barycentric form, exact at the nodes themselves
    distance = position[:, None] - node[None, :]
    at_node = distance == 0
    terms = barycentric / np.where(at_node, 1.0, distance)
    weights = np.where(at_node.any(axis=1, keepdims=True), at_node, terms / terms.sum(axis=1, keepdims=True))

    return panel[:, None] * N_EXIT_NODES + np.arange(N_EXIT_NODES), weights


# ---------------------------------------------------------------- what the observer sees of one ring of constant mu0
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


def build_view_weights(facet_grid, point, mu, Delta, view_weight):
    """
    returns the weights (a, n, e) that turn the columns' intensities at the exit nodes into the flux toward observers at
    zenith cosines mu and azimuths Delta [rad] from the star's, sum over m of view_weight I mu, all (a, m)
    point: the columns of a disk point (facets.FacetGrid.build_columns); with make_ring_nodes, the flux of a ring
    each half bin shows G2 of its area lit, if it faces the star, and the rest of Smith's G(mu) in the shade; the lit
    area of a level, between two lit shares G, shows the difference of G2 between them
    """

    exit_cosine = facet_grid.calculate_exit_cosines(mu, Delta)                     # (a, m, theta, phi, 2)
    G_view = facet_grid.calculate_masking(mu, exit_cosine)
    G_both = np.array([facets.calculate_joint_visibility(edge, G_view, Delta) for edge in point["level_edges"]])
    level_share = np.diff(G_both, axis=0).transpose(1, 2, 0)                       # (a, m, k)

    # the lit columns, each a level of a star-facing bin, and the shaded column of each tilt (-1 if there is none: dark)
    lit = point["cos_incidence"] > 0
    lit_level, lit_tilt, lit_azimuth = point["level"][lit], point["tilt_bin"][lit], point["azimuth_bin"][lit]
    lit_share = np.zeros(mu.shape + facet_grid.bin_area.shape)
    np.add.at(lit_share, (slice(None), slice(None), lit_tilt, lit_azimuth), level_share[:, :, lit_level])
    shaded_column = np.full(facet_grid.theta.size, -1)
    shaded_column[point["tilt_bin"][~lit]] = np.flatnonzero(~lit)

    # projected area seen of each half bin per unit horizontal area, summed over the views: lit, and in the shade
    seen_area = 0.5 * facet_grid.bin_area[:, :, None] * np.maximum(exit_cosine, 0.0) * view_weight[:, :, None, None, None]
    seen_lit = seen_area[:, :, lit_tilt, lit_azimuth, :] * level_share[:, :, lit_level, None]
    seen_shaded = seen_area * (G_view[:, :, None, None, None] - lit_share[:, :, :, :, None])

    # pairs of phase angle, column, exit cosine and weight
    angle = np.arange(mu.shape[0])
    which_angle = np.r_[np.broadcast_to(angle[:, None, None, None], seen_lit.shape).ravel(),
                        np.broadcast_to(angle[:, None, None, None, None], seen_shaded.shape).ravel()]
    which_column = np.r_[np.broadcast_to(np.flatnonzero(lit)[None, None, :, None], seen_lit.shape).ravel(),
                         np.broadcast_to(shaded_column[None, None, :, None, None], seen_shaded.shape).ravel()]
    pair_exit = np.r_[exit_cosine[:, :, lit_tilt, lit_azimuth, :].ravel(), exit_cosine.ravel()]
    pair_weight = np.r_[seen_lit.ravel(), seen_shaded.ravel()]

    # spread the weight of each pair seen over the exit nodes around its exit cosine
    kept = (pair_weight > 0) & (which_column >= 0)
    node_index, node_weight = calculate_interpolation_weights(pair_exit[kept])
    n_columns, n_nodes = lit.size, (EXIT_PANEL_EDGES.size - 1) * N_EXIT_NODES
    flat_index = (which_angle[kept] * n_columns + which_column[kept])[:, None] * n_nodes + node_index
    view_weights = np.bincount(flat_index.ravel(), weights=(pair_weight[kept][:, None] * node_weight).ravel(),
                               minlength=mu.shape[0] * n_columns * n_nodes)

    return view_weights.reshape(mu.shape[0], n_columns, n_nodes)


# ---------------------------------------------------------------- intensities at the exit nodes, and their sums
def tabulate_emission(exit_response, B):
    """ returns the intensity of each column's emission and of what it scatters of it, at the exit nodes, (l, n, e) """

    return B.transpose(0, 2, 1) @ exit_response["emitted_per_B"].transpose(0, 2, 1)


def tabulate_single_scattering(response, cos_incidence, S, backscatter, beam_weights=None):
    """
    returns the exact single scattering out of the beam at the exit nodes, (l, n_lit, e), for a phase function of 1:
    omega S / (4 pi) mu0 / (mu0 + mu) [1 - exp(-tau (1/mu0 + 1/mu))], divided by N_S if the surge conserves energy
    beam_weights: for several beams per column, with cos_incidence then (n_lit, beams) too
    """

    if beam_weights is not None:
        return sum(weight[None, :, None] * tabulate_single_scattering(response, cosine, S, backscatter)
                   for cosine, weight in zip(cos_incidence.T, beam_weights.T))

    # true albedo and optical depth behind the scaled ones, as in column.RegolithResponse.calculate_emergent_intensity
    if backscatter is None:
        omega, tau = response.omega, response.tau_int[:, -1]
    else:
        omega, tau = backscatter["omega"], response.tau_int[:, -1] * backscatter["tau_scale"]
    prefactor = (omega * S / (4 * np.pi))[:, None]
    if backscatter is not None and backscatter["surge_gain_table"] is not None:
        M = np.interp(cos_incidence, *backscatter["surge_gain_table"])
        prefactor = prefactor / (1.0 + np.reshape(backscatter["B_S0"], (-1, 1)) * M[None, :])

    mu, cos_incidence = make_exit_nodes()[None, None, :], cos_incidence[None, :, None]

    return prefactor[:, :, None] * cos_incidence / (cos_incidence + mu) * -np.expm1(-tau[:, None, None] * (1 / cos_incidence + 1 / mu))


def sum_seen_flux(view_weights, table):
    """ returns the flux seen, sum over columns and exit nodes of view_weights (a, n, e) times table (l, n, e), (a, l) """

    return view_weights.reshape(view_weights.shape[0], -1) @ table.reshape(table.shape[0], -1).T


def sum_seen_pool(view_weights, exchange_fraction, per_E, U_pool):
    """ returns the flux seen of the pool's light, which falls as E = U_pool v on each column, (a, l); per_E (l, e) """

    return (np.einsum("ane,n->ae", view_weights, exchange_fraction) @ per_E.T) * U_pool


# ---------------------------------------------------------------- flux of each kind of ring
def calculate_seen_flux(response, exit_response, facet_grid, point, view_weights, S, backscatter, phase_averages):
    """
    returns the thermal and the reflected flux that a disk point of regolith sends through view_weights (a, n, e), (a, l)
    each; phase_averages: single and multiple scattering at each a, (a, l) each, None if the scattering is isotropic
    """

    lit = point["cos_incidence"] > 0
    v = point["exchange_fraction"]
    cos_incidence, beam_weights = facets.pick_beams(point)

    # thermal photons: emitted by the columns, or scattered by them out of the pool
    B = planck.calculate_planck(response.lam, point["T"])
    F_thermal = (sum_seen_flux(view_weights, tabulate_emission(exit_response, B))
                 + sum_seen_pool(view_weights, v, exit_response["per_E"], point["U_pool_thermal"]))

    # stellar photons: multiple and single scattering of the beam in the lit columns, and the pool's starlight in all
    B_eq = response.calculate_beam_response(cos_incidence, S, beam_weights)[0]
    F_multiple = sum_seen_flux(view_weights[:, lit], B_eq.transpose(0, 2, 1) @ exit_response["scattered_per_B"].transpose(0, 2, 1))
    F_single = sum_seen_flux(view_weights[:, lit],
                             tabulate_single_scattering(response, cos_incidence, S, backscatter, beam_weights))
    F_pool = sum_seen_pool(view_weights, v, exit_response["per_E"], point["U_pool_stellar"])

    if phase_averages is None:
        return F_thermal, F_multiple + F_single + F_pool
    single_scattering, multiple_scattering = phase_averages
    return F_thermal, F_multiple * multiple_scattering + F_single * single_scattering + F_pool


def calculate_ring_flux(response, exit_response, facet_grid, point, mu0, alpha, S, backscatter, phase_averages):
    """ returns the thermal and the reflected flux toward the observer of the ring of regolith at mu0, int I mu dpsi, (a, l) each """

    view_weights = build_view_weights(facet_grid, point, *make_ring_nodes(mu0, alpha))

    return calculate_seen_flux(response, exit_response, facet_grid, point, view_weights, S, backscatter, phase_averages)


def calculate_point_intensity(response, exit_response, facet_grid, point, mu0, S, backscatter):
    """
    returns the thermal and the reflected intensity (l) of a disk point toward an observer in line with the star's
    center, through the same exit nodes as the phase curve; under a stellar disk that observer sees penumbra too
    backscatter: its single and multiple scattering are those of the observer's phase angle
    """

    if mu0 <= 0:
        return np.zeros(response.lam.size), np.zeros(response.lam.size)

    view_weights = build_view_weights(facet_grid, point, np.array([[mu0]]), np.zeros((1, 1)), np.array([[1.0 / mu0]]))
    phase_averages = None
    if backscatter is not None:
        phase_averages = (np.broadcast_to(backscatter["single_scattering"], response.lam.shape)[None],
                          np.broadcast_to(backscatter["multiple_scattering"], response.lam.shape)[None])
    F_thermal, F_reflected = calculate_seen_flux(response, exit_response, facet_grid, point, view_weights, S, backscatter,
                                                 phase_averages)

    return F_thermal[0], F_reflected[0]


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
                       * build_view_weights(facet_grid, night_point, *make_ring_nodes(-(night_edge + (1.0 - night_edge) * mu0), alpha))
                       for mu0, weight in zip(node, node_weight))
    B = planck.calculate_planck(response.lam, night_point["T"])

    return (sum_seen_flux(view_weights, tabulate_emission(exit_response, B))
            + sum_seen_pool(view_weights, night_point["exchange_fraction"], exit_response["per_E"], night_point["U_pool_thermal"]))


# ---------------------------------------------------------------- the phase curve
def calculate_phase_curve(params, response, exit_response, facet_grid, mu, mu_weight, disk_points, melt, system, F_star,
                          backscatter, theta_star, solve_regolith, map_points=map):
    """
    calculates the planet's flux toward the observer at each of params["phase_curve_angles"], as a dict (README.md, "Phase curves")
    mu, mu_weight, disk_points, melt: as solved for the eclipse; F_star: flux at the stellar surface [W m^-2 um^-1]
    exit_response: response.calculate_exit_response(make_exit_nodes())
    solve_regolith(mu0): solves a disk point, here the twilight and the night side if heated; map_points: e.g. the map of a thread pool
    """

    alpha = np.radians(np.atleast_1d(np.asarray(params["phase_curve_angles"], dtype=float)))
    if not np.all((alpha >= 0) & (alpha <= np.pi)):
        raise ValueError(f"phase_curve_angles must lie within 0-180 deg, not {params['phase_curve_angles']}")
    lam, S = response.lam, system["S"]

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
        node, node_weight = grids.make_gauss_nodes(N_TWILIGHT_RINGS)
        twilight_mu = -night_edge * node
        for mu0, weight, point in zip(twilight_mu, night_edge * node_weight, map_points(solve_regolith, twilight_mu)):
            ring = calculate_ring_flux(response, exit_response, facet_grid, point, mu0, alpha, S, backscatter, phase_averages)
            F_thermal, F_reflected = F_thermal + weight * ring[0], F_reflected + weight * ring[1]

    # the night side, if heated from below
    has_night_side = bool(params["rerad"] and system["F_int"] > 0)
    if has_night_side:
        F_thermal = F_thermal + calculate_night_flux(response, exit_response, facet_grid, solve_regolith(night_mu0), alpha,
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
