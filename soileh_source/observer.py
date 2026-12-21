"""
what an observer sees of the columns of one disk point: their intensities, tabulated at exit cosines, and the weights that
turn those into the flux toward an observer anywhere; the eclipse under a stellar disk, the phase curve and the
contribution functions all look through these
symbols as in column.py; mu0, mu: cosines of the stellar and observer zenith angles at a point of the surface
mu_inc: cosine of the beam's incidence angle on a column, which the code spells cos_incidence
Delta: azimuth between star and observer seen from a point; psi: azimuth about the substellar point, 0 toward the observer
array axes: a phase angles; m views; l wavelength; j layers; n columns; e exit nodes
"""

import numpy as np

from soileh_source import facets
from soileh_source import grids
from soileh_source import scattering

# exit cosines at which each column's intensity is tabulated: Gauss nodes on panels that crowd toward grazing exit
EXIT_PANEL_EDGES = np.array([0.0, 0.002, 0.01, 0.04, 0.15, 0.4, 1.0])
N_EXIT_NODES = 8                # per panel; interpolation in a panel is within 1e-5 of the formal solution at any exit

THICK_EXPONENT = 40.0           # optical path beyond which 1 - exp(-path) is 1 to rounding

N_RING_NODES = 32               # Gauss nodes in psi on the part of each ring of constant mu0 that the observer sees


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


# ---------------------------------------------------------------- where the observers stand
def find_horizon_azimuth(mu0, alpha):
    """
    returns the azimuth psi_max [rad] at which the ring at mu0 crosses the horizon of the observer at phase angle alpha
    [rad], mu = 0: the observer sees the arc |psi| < psi_max; pi for a ring seen whole, 0 for one not seen
    mu0 and alpha must broadcast against each other
    """

    sin_zenith = np.sqrt(1 - mu0**2)
    cos_alpha, sin_alpha = np.cos(alpha), np.sin(alpha)
    with np.errstate(divide="ignore", invalid="ignore"):
        cos_psi_max = np.where(sin_zenith * sin_alpha > 0, -mu0 * cos_alpha / (sin_zenith * sin_alpha),
                               np.where(mu0 * cos_alpha > 0, -1.0, 1.0))

    return np.arccos(np.clip(cos_psi_max, -1.0, 1.0))


def calculate_ring_visibility(mu0, alpha):
    """
    returns what the observer at each phase angle alpha [rad] (a) sees of the rings at mu0 (k) of a smooth sphere of unit
    intensity, (a, k): the integral of mu over the arc of the ring above the observer's horizon; 2 pi mu0 at zero phase
    """

    mu0, alpha = np.asarray(mu0, dtype=float)[None, :], np.asarray(alpha, dtype=float)[:, None]
    psi_max = find_horizon_azimuth(mu0, alpha)

    return 2 * (mu0 * np.cos(alpha) * psi_max + np.sqrt(1 - mu0**2) * np.sin(alpha) * np.sin(psi_max))


def calculate_ring_node_visibility(mu0, alpha):
    """
    returns calculate_ring_visibility summed on the nodes of make_ring_nodes, (a, k): what a ring of unit intensity sends
    in the sums of the disk points, so that a ring's flux over it stays a mean intensity even where the horizon leaves
    a sliver of the ring, which the closed form gives as a difference of nearly equal terms
    """

    mu0, alpha = np.atleast_1d(np.asarray(mu0, dtype=float)), np.atleast_1d(np.asarray(alpha, dtype=float))
    seen = np.zeros((alpha.size, mu0.size))
    for k, ring_mu0 in enumerate(mu0):
        mu, _, weight = make_ring_nodes(ring_mu0, alpha)
        seen[:, k] = np.sum(weight * mu, axis=1)

    return seen


def make_ring_nodes(mu0, alpha):
    """
    returns mu, Delta [rad] and the weights of Gauss nodes on the part of the ring at mu0 that the observer sees, for each
    phase angle alpha [rad], (a, N_RING_NODES); the weights integrate over psi in [0, 2 pi), both halves of the ring
    """

    sin_zenith = np.sqrt(1 - mu0**2)
    cos_alpha, sin_alpha = np.cos(alpha)[:, None], np.sin(alpha)[:, None]

    # azimuth where the ring crosses the observer's horizon, mu = 0
    psi_max = find_horizon_azimuth(mu0, alpha[:, None])

    # Gauss nodes on the arc seen, twice for the mirror half
    node, node_weight = grids.make_gauss_nodes(N_RING_NODES)
    psi, weight = psi_max * node, 2 * psi_max * node_weight

    # observer's zenith cosine at each node, and the azimuth between star and observer there, from spherical triangles
    mu = np.clip(mu0 * cos_alpha + sin_zenith * sin_alpha * np.cos(psi), 0.0, 1.0)
    sin_view = np.sqrt(1 - mu**2)
    with np.errstate(divide="ignore", invalid="ignore"):
        cos_Delta = np.where(sin_zenith * sin_view > 0, (cos_alpha - mu0 * mu) / (sin_zenith * sin_view), 1.0)

    return mu, np.arccos(np.clip(cos_Delta, -1.0, 1.0)), weight


def build_point_views(facet_grid, columns, mu0, *, looks_from_star, alpha=None):
    """
    returns the view weights (a, n, e) of the observers of one disk point through the exit nodes, as a dict:
        "star"      the observer in line with the star's center, who under a stellar disk sees penumbra too, if looks_from_star
        "ring"      the observers at phase angles alpha [rad], who see the whole ring at mu0, if alpha is given
    columns: the facets.FacetColumns of the point
    """

    views = {}
    if looks_from_star and mu0 > 0:
        views["star"] = build_view_weights(facet_grid, columns, np.array([[mu0]]), np.zeros((1, 1)), np.array([[1.0 / mu0]]))
    if alpha is not None:
        views["ring"] = build_view_weights(facet_grid, columns, *make_ring_nodes(mu0, alpha))

    return views


# ---------------------------------------------------------------- weights of the columns toward observers
VIEW_BLOCK = 8                  # observer angles whose view weights are built at once: the arrays in between grow with it


def build_view_weights(facet_grid, columns, mu, Delta, view_weight):
    """
    returns the weights (a, n, e) that turn the columns' intensities at the exit nodes into the flux toward observers,
    as build_block_weights, VIEW_BLOCK phase angles at a time, each of which is independent of the others
    """

    blocks = range(0, mu.shape[0], VIEW_BLOCK)
    if len(blocks) == 1:
        return build_block_weights(facet_grid, columns, mu, Delta, view_weight)

    return np.concatenate([build_block_weights(facet_grid, columns, *(array[start:start + VIEW_BLOCK] for array in (mu, Delta, view_weight)))
                           for start in blocks])


def build_block_weights(facet_grid, columns, mu, Delta, view_weight):
    """
    returns the weights (a, n, e) that turn the columns' intensities at the exit nodes into the flux toward observers at
    zenith cosines mu and azimuths Delta [rad] from the star's, sum over m of view_weight I mu, all (a, m)
    columns: the facets.FacetColumns of a disk point; with make_ring_nodes, the flux of a ring
    each half bin shows G2 of its area lit, if it faces the star, and the rest of Smith's G(mu) in the shade; the lit
    area of a level, between two lit shares G, shows the difference of G2 between them
    """

    exit_cosine = facet_grid.calculate_exit_cosines(mu, Delta)                     # (a, m, theta, phi, 2)
    G_view = facet_grid.calculate_masking(mu, exit_cosine)
    G_both = np.array([facets.calculate_joint_visibility(edge, G_view, Delta) for edge in columns.level_edges])
    level_share = np.diff(G_both, axis=0).transpose(1, 2, 0)                       # (a, m, k)

    # the lit columns, each a level of a star-facing bin, and the shaded column of each tilt (-1 if there is none: dark)
    lit = columns.lit
    lit_level, lit_tilt, lit_azimuth = columns.level[lit], columns.tilt_bin[lit], columns.azimuth_bin[lit]
    lit_share = np.zeros(mu.shape + facet_grid.bin_area.shape)
    np.add.at(lit_share, (slice(None), slice(None), lit_tilt, lit_azimuth), level_share[:, :, lit_level])
    shaded_column = np.full(facet_grid.theta.size, -1)
    shaded_column[columns.tilt_bin[~lit]] = np.flatnonzero(~lit)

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

    return B.transpose(0, 2, 1) @ exit_response.emitted_per_B.transpose(0, 2, 1)


def tabulate_single_scattering(response, cos_incidence, S, backscatter, beam_weights=None):
    """
    returns the exact single scattering out of the beam at the exit nodes, (l, n_lit, e), for a phase function of 1:
    omega S / (4 pi) mu_inc / (mu_inc + mu) [1 - exp(-tau (1/mu_inc + 1/mu))], divided by N_S if the surge conserves energy
    cos_incidence: mu_inc of each lit column (n_lit); beam_weights: for several beams per column, with cos_incidence
    then (n_lit, beams) too
    """

    # several beams per column: the columns that a beam meets at the same cosine share its table
    if beam_weights is not None:
        table = np.zeros((response.lam.size, cos_incidence.shape[0], (EXIT_PANEL_EDGES.size - 1) * N_EXIT_NODES))
        for cosine, weight in zip(cos_incidence.T, beam_weights.T):
            lit = np.flatnonzero(weight)
            if lit.size:
                distinct, cosine_index = np.unique(cosine[lit], return_inverse=True)
                of_beam = tabulate_single_scattering(response, distinct, S, backscatter)[:, cosine_index, :]
                of_beam *= weight[lit][None, :, None]
                table[:, lit, :] += of_beam
        return table

    # true albedo and optical depth behind the scaled ones, as in column.RegolithResponse.calculate_emergent_intensity
    omega, tau, normalization = scattering.pick_single_scattering(response.omega, response.tau_int[:, -1], backscatter, cos_incidence)
    prefactor = (omega * S / (4 * np.pi))[:, None] / normalization

    mu, cos_incidence = make_exit_nodes()[None, None, :], cos_incidence[None, :, None]

    # fraction of the path, in along the beam and out along mu, that the column intercepts: all of it to rounding where
    # the column is thick
    exponent = tau[:, None, None] * (1 / cos_incidence + 1 / mu)
    intercepted_fraction = np.ones(exponent.shape)
    thin = exponent < THICK_EXPONENT
    intercepted_fraction[thin] = -np.expm1(-exponent[thin])

    return prefactor[:, :, None] * cos_incidence / (cos_incidence + mu) * intercepted_fraction


def sum_seen_flux(view_weights, table):
    """ returns the flux seen, sum over columns and exit nodes of view_weights (a, n, e) times table (l, n, e), (a, l) """

    return view_weights.reshape(view_weights.shape[0], -1) @ table.reshape(table.shape[0], -1).T


def sum_seen_pool(view_weights, exchange_fraction, scattered_per_E, U_pool):
    """
    returns the flux seen of the pool's light U_pool (l), which falls as E = U_pool exchange_fraction on each column, (a, l)
    scattered_per_E: what a column sends along the exit nodes per unit E, (l, e) (column.ExitResponse)
    """

    return (np.einsum("ane,n->ae", view_weights, exchange_fraction) @ scattered_per_E.T) * U_pool


# ---------------------------------------------------------------- flux of one disk point
def sum_seen_source(exit_response, source, seen):
    """
    returns the flux seen of the beam's multiple scattering through view weights seen (a, n_lit, e), (a, l), for a
    column.BeamSource in two factors: summed over columns before wavelengths, without the intensities of every column
    at the exit nodes
    """

    # the profile as the observers see it, (a, e, j), then the sum over exit nodes and layers at each wavelength
    n_lam = exit_response.scattered_per_B.shape[0]
    seen_profile = seen.transpose(0, 2, 1) @ source.profile.T

    return (exit_response.scattered_per_B.reshape(n_lam, -1) @ seen_profile.reshape(seen.shape[0], -1).T).T * source.spectrum


def sum_seen_single_scattering(response, cos_incidence, S, backscatter, beam_weights, seen):
    """
    returns the flux seen of the exact single scattering out of the beam (tabulate_single_scattering) through view
    weights seen (a, n_lit, e), (a, l), without its table, where that is a spectrum times a factor of the geometry:
    with one optical depth at every wavelength, or with columns so thick at every wavelength that the intercepted
    fraction is 1 to rounding; None otherwise
    """

    # one beam per column for a point star
    if beam_weights is None:
        cos_incidence, beam_weights = cos_incidence[:, None], np.ones((cos_incidence.size, 1))
    used = beam_weights != 0
    if not used.any():
        return np.zeros((seen.shape[0], response.lam.size))
    cosine = np.where(used, cos_incidence, 1.0)

    # true albedo and optical depth behind the scaled ones, and N_S of each beam, (l, n beams) or 1
    omega, tau, normalization = scattering.pick_single_scattering(response.omega, response.tau_int[:, -1], backscatter, cosine.ravel())
    tau = np.broadcast_to(tau, response.lam.shape)
    mu = make_exit_nodes()
    one_depth = bool(np.all(tau == tau[0]))
    if not one_depth and tau.min() * (1 / cosine[used].max() + 1 / mu.max()) < THICK_EXPONENT:
        return None

    # mu_inc / (mu_inc + mu) of each beam at the exit nodes, (n, beams, e), times the fraction of the path that the
    # column intercepts, which is 1 where it is thick
    geometry = np.where(used, beam_weights, 0.0)[:, :, None] * cosine[:, :, None] / (cosine[:, :, None] + mu)
    if one_depth:
        exponent = tau[0] * (1 / cosine[:, :, None] + 1 / mu)
        geometry = geometry * np.where(exponent < THICK_EXPONENT, -np.expm1(-exponent), 1.0)

    # what the observers see of each beam, (a, n beams), then the sum over the beams at each wavelength
    seen_beams = np.einsum("ane,nbe->anb", seen, geometry).reshape(seen.shape[0], -1)
    prefactor = omega * S / (4 * np.pi)
    if np.ndim(normalization) == 0:
        return np.outer(seen_beams.sum(axis=1), prefactor / normalization)

    return (seen_beams @ (1.0 / normalization).T) * prefactor


def sum_seen_beam(response, exit_response, columns, views, S, *, backscatter, source):
    """
    returns the flux of the starlight that the lit columns scatter out of the beam toward each of views, as a dict of
    the multiple and the single scattering for a phase function of 1, (a, l) each; it doesn't depend on the temperatures
    views: from build_point_views; source: the column.BeamSource of the beam in the lit columns
    """

    lit = columns.lit
    cos_incidence, beam_weights = facets.pick_beams(columns)

    # a source kept as one array: the intensities of the lit columns at the exit nodes, (l, n_lit, e), once for all views
    multiple_table = None
    if source.full is not None:
        multiple_table = source.full.transpose(0, 2, 1) @ exit_response.scattered_per_B.transpose(0, 2, 1)

    seen_flux, single_table = {}, None
    for name, view_weights in views.items():
        seen = view_weights[:, lit]
        multiple = sum_seen_source(exit_response, source, seen) if multiple_table is None else sum_seen_flux(seen, multiple_table)

        # the single scattering in two factors, or from its table at the exit nodes, (l, n_lit, e), once for all views
        single = sum_seen_single_scattering(response, cos_incidence, S, backscatter, beam_weights, seen)
        if single is None:
            if single_table is None:
                single_table = tabulate_single_scattering(response, cos_incidence, S, backscatter, beam_weights)
            single = sum_seen_flux(seen, single_table)
        seen_flux[name] = (multiple, single)

    return seen_flux


def calculate_seen_flux(exit_response, point, view_weights, emission, *, observed_beam, phase_averages=None):
    """
    returns the thermal and the reflected flux that a disk point of regolith sends through view_weights (a, n, e), (a, l) each
    point: the solved point, for its exchange fractions and the pool's spectra; emission: tabulate_emission of its columns
    observed_beam: the beam's multiple and single scattering through the same view (sum_seen_beam)
    phase_averages: single and multiple scattering at each a, (a, l) each, None if isotropic
    """

    exchange_fraction, scattered_per_E = point["exchange_fraction"], exit_response.scattered_per_E

    # thermal photons: emitted by the columns, or scattered by them out of the pool
    F_thermal = (sum_seen_flux(view_weights, emission)
                 + sum_seen_pool(view_weights, exchange_fraction, scattered_per_E, point["U_pool_thermal"]))

    # stellar photons: multiple and single scattering of the beam in the lit columns, and the pool's starlight in all
    F_multiple, F_single = observed_beam
    F_pool = sum_seen_pool(view_weights, exchange_fraction, scattered_per_E, point["U_pool_stellar"])

    if phase_averages is None:
        return F_thermal, F_multiple + F_single + F_pool
    single_scattering, multiple_scattering = phase_averages
    return F_thermal, F_multiple * multiple_scattering + F_single * single_scattering + F_pool


def pick_phase_averages(backscatter, n_lam):
    """ returns the single and the multiple scattering of a backscatter setup for one view, (1, l) each; None if isotropic """

    if backscatter is None:
        return None

    return (np.broadcast_to(backscatter["single_scattering"], (n_lam,))[None],
            np.broadcast_to(backscatter["multiple_scattering"], (n_lam,))[None])
