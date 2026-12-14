"""
what an observer sees of the columns of one disk point: their intensities, tabulated at exit cosines, and the weights that
turn those into the flux toward an observer anywhere; the eclipse under a stellar disk, the phase curve and the
contribution functions all look through these
symbols as in column.py; mu0, mu: cosines of the stellar and observer zenith angles at a point of the surface
Delta: azimuth between star and observer seen from a point
array axes: a phase angles; m views; l wavelength; j layers; n columns; e exit nodes
"""

import numpy as np

from soileh_source import facets
from soileh_source import grids
from soileh_source import planck
from soileh_source import scattering

# exit cosines at which each column's intensity is tabulated: Gauss nodes on panels that crowd toward grazing exit
EXIT_PANEL_EDGES = np.array([0.0, 0.002, 0.01, 0.04, 0.15, 0.4, 1.0])
N_EXIT_NODES = 8                # per panel; interpolation in a panel is within 1e-5 of the formal solution at any exit

THICK_EXPONENT = 40.0           # optical path beyond which 1 - exp(-path) is 1 to rounding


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


# ---------------------------------------------------------------- weights of the columns toward observers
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
        nothing = np.zeros((response.lam.size, cos_incidence.shape[0], (EXIT_PANEL_EDGES.size - 1) * N_EXIT_NODES))
        return sum((weight[None, :, None] * tabulate_single_scattering(response, cosine, S, backscatter)
                    for cosine, weight in zip(cos_incidence.T, beam_weights.T) if weight.any()), nothing)

    # true albedo and optical depth behind the scaled ones, as in column.RegolithResponse.calculate_emergent_intensity
    omega, tau, normalization = scattering.pick_single_scattering(response.omega, response.tau_int[:, -1], backscatter, cos_incidence)
    prefactor = (omega * S / (4 * np.pi))[:, None] / normalization

    mu, cos_incidence = make_exit_nodes()[None, None, :], cos_incidence[None, :, None]

    # share of the beam's path that the column holds, which is all of it to rounding where the column is thick
    exponent = tau[:, None, None] * (1 / cos_incidence + 1 / mu)
    held = np.ones(exponent.shape)
    thin = exponent < THICK_EXPONENT
    held[thin] = -np.expm1(-exponent[thin])

    return prefactor[:, :, None] * cos_incidence / (cos_incidence + mu) * held


def sum_seen_flux(view_weights, table):
    """ returns the flux seen, sum over columns and exit nodes of view_weights (a, n, e) times table (l, n, e), (a, l) """

    return view_weights.reshape(view_weights.shape[0], -1) @ table.reshape(table.shape[0], -1).T


def sum_seen_pool(view_weights, exchange_fraction, per_E, U_pool):
    """ returns the flux seen of the pool's light, which falls as E = U_pool v on each column, (a, l); per_E (l, e) """

    return (np.einsum("ane,n->ae", view_weights, exchange_fraction) @ per_E.T) * U_pool


# ---------------------------------------------------------------- flux of one disk point
def calculate_seen_flux(response, exit_response, point, view_weights, S, backscatter, phase_averages, B_eq=None):
    """
    returns the thermal and the reflected flux that a disk point of regolith sends through view_weights (a, n, e), (a, l)
    each; phase_averages: single and multiple scattering at each a, (a, l) each, None if the scattering is isotropic
    B_eq: the equivalent source of the beam in the lit columns (l, j, n_lit), if at hand
    """

    lit = point["cos_incidence"] > 0
    v = point["exchange_fraction"]
    cos_incidence, beam_weights = facets.pick_beams(point)

    # thermal photons: emitted by the columns, or scattered by them out of the pool
    B = planck.calculate_planck(response.lam, point["T"])
    F_thermal = (sum_seen_flux(view_weights, tabulate_emission(exit_response, B))
                 + sum_seen_pool(view_weights, v, exit_response["per_E"], point["U_pool_thermal"]))

    # stellar photons: multiple and single scattering of the beam in the lit columns, and the pool's starlight in all
    if B_eq is None:
        B_eq = response.calculate_beam_source(cos_incidence, S, beam_weights)
    F_multiple = sum_seen_flux(view_weights[:, lit], B_eq.transpose(0, 2, 1) @ exit_response["scattered_per_B"].transpose(0, 2, 1))
    F_single = sum_seen_flux(view_weights[:, lit],
                             tabulate_single_scattering(response, cos_incidence, S, backscatter, beam_weights))
    F_pool = sum_seen_pool(view_weights, v, exit_response["per_E"], point["U_pool_stellar"])

    if phase_averages is None:
        return F_thermal, F_multiple + F_single + F_pool
    single_scattering, multiple_scattering = phase_averages
    return F_thermal, F_multiple * multiple_scattering + F_single * single_scattering + F_pool


def calculate_point_intensity(response, exit_response, facet_grid, point, mu0, S, backscatter, B_eq=None):
    """
    returns the thermal and the reflected intensity (l) of a disk point toward an observer in line with the star's
    center, through the same exit nodes as the phase curve; under a stellar disk that observer sees penumbra too
    backscatter: its single and multiple scattering are those of the observer's phase angle; B_eq: as calculate_seen_flux
    """

    if mu0 <= 0:
        return np.zeros(response.lam.size), np.zeros(response.lam.size)

    view_weights = build_view_weights(facet_grid, point, np.array([[mu0]]), np.zeros((1, 1)), np.array([[1.0 / mu0]]))
    phase_averages = None
    if backscatter is not None:
        phase_averages = (np.broadcast_to(backscatter["single_scattering"], response.lam.shape)[None],
                          np.broadcast_to(backscatter["multiple_scattering"], response.lam.shape)[None])
    F_thermal, F_reflected = calculate_seen_flux(response, exit_response, point, view_weights, S, backscatter, phase_averages, B_eq)

    return F_thermal[0], F_reflected[0]
