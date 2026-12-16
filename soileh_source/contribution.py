"""
where the starlight is absorbed and where the thermal light that the observer sees is emitted, layer by layer
symbols as in column.py; array axes: l wavelength; i, j layers; n columns
"""

import numpy as np

DEPTH_FRACTIONS = (0.1, 0.5, 0.9)       # shares of a contribution that lie above the depths reported


def calculate_point_contributions(response, columns, B, E_thermal, heating_beam, U_pool_stellar, *, view_weights=None,
                                  exit_response=None):
    """
    returns the contributions of one disk point, as a dict:
        stellar_heating     starlight absorbed in each layer of each column [W m^-2], from the beam and from other facets, (i, n)
        emission_by_layer   thermal intensity toward the observer that each layer emits, summed over the visible columns (l, i)
        emission_from_pool  the rest of the thermal intensity: light from other facets that the columns scatter (l)
    a layer's emission counts wherever it is scattered on the way out
    columns: the facets.FacetColumns of the point; B: Planck function of the layers (l, j, n); E_thermal: the pool's
    thermal light on each column (l, n); heating_beam: of the lit columns (i, n_lit)
    view_weights: what the observer sees of every column at the exit nodes of exit_response (n, e), under a stellar disk
    """

    lit = columns.lit

    # starlight absorbed: the beam in the lit columns, and the pool's starlight in all
    stellar_heating = np.outer(response.heating_per_E.T @ U_pool_stellar, columns.exchange_fraction)
    stellar_heating[:, lit] += heating_beam

    # thermal light toward the observer under a stellar disk: every column, through the exit nodes
    if view_weights is not None:
        emission_by_layer = np.einsum("lje,lej->lj", B @ view_weights, exit_response.emitted_per_B)
        emission_from_pool = np.sum(exit_response.scattered_per_E * (E_thermal @ view_weights), axis=1)
        return dict(stellar_heating=stellar_heating, emission_by_layer=emission_by_layer, emission_from_pool=emission_from_pool)

    # thermal light toward the observer: each lit column along its own exit cosine, which at zero phase is its incidence
    visible_weight = columns.visible_weight[lit]
    along_incidence = response.calculate_exit_response(columns.cos_incidence[lit])
    emission_by_layer = np.einsum("n,lnj,ljn->lj", visible_weight, along_incidence.emitted_per_B, B[:, :, lit])
    emission_from_pool = (along_incidence.scattered_per_E * E_thermal[:, lit]) @ visible_weight

    return dict(stellar_heating=stellar_heating, emission_by_layer=emission_by_layer, emission_from_pool=emission_from_pool)


def find_contribution_depths(z_int, contribution):
    """
    returns the depths [m] above which DEPTH_FRACTIONS of a contribution lie, linear within a layer; nan where it is zero
    z_int: layer interfaces [m]; contribution (..., i); the depths come out as (..., len(DEPTH_FRACTIONS))
    """

    cumulative = np.concatenate([np.zeros(contribution.shape[:-1] + (1,)), np.cumsum(contribution, axis=-1)], axis=-1)
    total = cumulative[..., -1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        cumulative = np.where(total > 0, cumulative / total, np.nan)

    depths = []
    for fraction in DEPTH_FRACTIONS:
        layer = np.clip(np.sum(cumulative < fraction, axis=-1) - 1, 0, contribution.shape[-1] - 1)[..., None]
        below, above = np.take_along_axis(cumulative, layer + 1, -1), np.take_along_axis(cumulative, layer, -1)
        with np.errstate(divide="ignore", invalid="ignore"):
            position = np.where(below > above, (fraction - above) / (below - above), 0.0)
        depths.append((z_int[layer] + position * (z_int[layer + 1] - z_int[layer]))[..., 0])

    return np.where(total > 0, np.stack(depths, axis=-1), np.nan)


def calculate_disk_contributions(mu, mu_weight, disk_points, z_int, F_thermal, *, twilight_weight=(), twilight_points=()):
    """
    sums the contributions over the disk, as a dict:
        heating             starlight absorbed in each layer per unit area of the planet's disk [W m^-2], (i); with the
                            twilight zone of a stellar disk, which the observer of the eclipse doesn't see
        emission            thermal flux toward the observer from each layer [W m^-2 um^-1], (l, i)
        emission_other      the rest of F_thermal: light of other facets scattered by the columns, sintered rock and melt (l)
        emission_pool, emission_sintered, emission_melt     those three, each summed over the disk on its own (l)
        emission_closure    (emission + emission_pool + emission_sintered + emission_melt) / F_thermal - 1, a check of the sums (l)
        emission_fraction   share of F_thermal that the layers account for, which the depths then describe (l)
        heating_fraction    share of the absorbed starlight that the regolith's layers account for; the rest is melt's
        heating_depth, emission_depth       depths [m] above which DEPTH_FRACTIONS of each lie, (3) and (l, 3)
    disk points of melt have no layers, and those of sintered rock other layers than the regolith's: both count in
    emission_melt and emission_sintered, and their absorbed starlight outside heating
    """

    n_layers = z_int.size - 1
    heating, emission = np.zeros(n_layers), np.zeros((F_thermal.size, n_layers))
    emission_pool, emission_sintered, emission_melt = np.zeros(F_thermal.size), np.zeros(F_thermal.size), np.zeros(F_thermal.size)
    melt_heating = 0.0
    for mu0, weight, point in zip(mu, mu_weight, disk_points):
        if "emission_by_layer" in point and not point.get("sintered", False):
            heating += 2 * weight * (point["stellar_heating"] @ point["area"])
            emission += 2 * np.pi * weight * mu0 * point["emission_by_layer"]
            emission_pool += 2 * np.pi * weight * mu0 * point["emission_from_pool"]
        else:
            emission_unlayered = emission_sintered if point.get("sintered", False) else emission_melt
            emission_unlayered += 2 * np.pi * weight * mu0 * point["I_thermal"]
            absorbed = np.sum(point["stellar_heating"] @ point["area"]) if "stellar_heating" in point else point.get("absorbed_starlight", 0.0)
            melt_heating += 2 * weight * absorbed

    # the twilight zone under a stellar disk: loose regolith past the terminator, which absorbs starlight too
    for weight, point in zip(twilight_weight, twilight_points):
        heating += 2 * weight * (point["stellar_heating"] @ point["area"])

    # how much of the thermal light and of the absorbed starlight the layers account for
    by_layers = emission.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        emission_fraction = np.where(F_thermal > 0, by_layers / F_thermal, np.nan)
        emission_closure = np.where(F_thermal > 0, (by_layers + emission_pool + emission_sintered + emission_melt) / F_thermal - 1,
                                    np.nan)
    absorbed = heating.sum() + melt_heating

    return dict(z_int=z_int, fractions=np.array(DEPTH_FRACTIONS), heating=heating, emission=emission,
                emission_other=F_thermal - emission.sum(axis=1), emission_pool=emission_pool,
                emission_sintered=emission_sintered, emission_melt=emission_melt,
                emission_closure=emission_closure, emission_fraction=emission_fraction,
                heating_fraction=float(heating.sum() / absorbed) if absorbed > 0 else np.nan,
                heating_depth=find_contribution_depths(z_int, heating), emission_depth=find_contribution_depths(z_int, emission))
