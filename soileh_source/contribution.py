"""
where the starlight is absorbed and where the thermal light that the observer sees is emitted, layer by layer
symbols as in column.py; array axes: l wavelength; i, j layers; n columns
"""

import numpy as np

DEPTH_FRACTIONS = (0.1, 0.5, 0.9)       # shares of a contribution that lie above the depths reported


def calculate_point_contributions(response, columns, B, E_thermal, heating_beam, U_pool_stellar, *, view_weights, exit_response):
    """
    returns the contributions of one disk point, as a dict:
        stellar_heating     starlight absorbed in each layer of each column [W m^-2], from the beam and from other facets, (i, n)
        emission_by_layer   thermal flux of the point's ring toward the eclipse's observer that each layer emits (l, i)
        emission_from_pool  the rest of that flux: light from other facets that the columns scatter (l)
    a layer's emission counts wherever it is scattered on the way out
    columns: the facets.FacetColumns of the point; B: Planck function of the layers (l, j, n); E_thermal: the pool's
    thermal light on each column (l, n); heating_beam: of the lit columns (i, n_lit)
    view_weights: what the observer sees of every column at the exit nodes of exit_response (n, e)
    """

    # starlight absorbed: the beam in the lit columns, and the pool's starlight in all
    stellar_heating = np.outer(response.heating_per_E.T @ U_pool_stellar, columns.exchange_fraction)
    stellar_heating[:, columns.lit] += heating_beam

    # thermal light toward the observer, through the exit nodes
    emission_by_layer = np.einsum("lje,lej->lj", B @ view_weights, exit_response.emitted_per_B)
    emission_from_pool = np.sum(exit_response.scattered_per_E * (E_thermal @ view_weights), axis=1)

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


def calculate_disk_contributions(disk, z_int, seen):
    """
    sums the contributions over the disk, as a dict:
        heating             starlight absorbed in each layer per unit area of the planet's disk [W m^-2], (i), with the
                            twilight zone of a stellar disk
        emission            thermal flux toward the observer from each layer [W m^-2 um^-1], (l, i)
        emission_other      the rest of F_thermal: light of other facets scattered by the columns, sintered rock, melt and
                            the night side (l)
        emission_pool, emission_sintered, emission_melt, emission_night     those four, each summed on its own (l)
        emission_closure    (emission + those four) / F_thermal - 1, a check of the sums (l)
        emission_fraction   share of F_thermal that the layers account for, which the depths then describe (l)
        heating_fraction    share of the absorbed starlight that the regolith's layers account for; the rest is melt's
        heating_depth, emission_depth       depths [m] above which DEPTH_FRACTIONS of each lie, (3) and (l, 3)
    disk: the solution (disk.DiskSolution); seen: the planet at the phase angle of the eclipse (phase_curve.pick_phase_angles),
    whose Fp_thermal is F_thermal
    disk points of melt have no layers, and those of sintered rock other layers than the regolith's: both count in
    emission_melt and emission_sintered, and their absorbed starlight outside heating
    """

    F_thermal, n_layers = seen["Fp_thermal"], z_int.size - 1
    heating, emission = np.zeros(n_layers), np.zeros((F_thermal.size, n_layers))
    emission_pool, emission_sintered, emission_melt = np.zeros(F_thermal.size), np.zeros(F_thermal.size), np.zeros(F_thermal.size)
    melt_heating = 0.0
    for weight, point, ring_weight, ring_thermal in zip(disk.mu_weight, disk.points, seen["ring_weights"], seen["ring_thermal"]):
        if "emission_by_layer" in point and not point.get("sintered", False):
            heating += 2 * weight * (point["stellar_heating"] @ point["area"])
            emission += ring_weight * point["emission_by_layer"]
            emission_pool += ring_weight * point["emission_from_pool"]
        else:
            emission_unlayered = emission_sintered if point.get("sintered", False) else emission_melt
            emission_unlayered += ring_weight * ring_thermal
            absorbed = np.sum(point["stellar_heating"] @ point["area"]) if "stellar_heating" in point else point.get("absorbed_starlight", 0.0)
            melt_heating += 2 * weight * absorbed

    # the rings that a thin crescent has in place of the disk's, next to the terminator; seen only, their heating is the disk's
    for point, crescent_weight in zip(seen["crescent_points"], seen["crescent_weights"]):
        if point.get("sintered", False):
            emission_sintered += crescent_weight * point["ring_flux"][0][0]
        else:
            emission += crescent_weight * point["emission_by_layer"]
            emission_pool += crescent_weight * point["emission_from_pool"]

    # the ring at the horizon past a quarter phase, which ends the polynomials there
    horizon_point, horizon_weight = seen.get("horizon_points"), seen.get("horizon_weights", 0.0)
    if horizon_point is not None and horizon_weight != 0:
        if "emission_by_layer" in horizon_point and not horizon_point.get("sintered", False):
            emission += horizon_weight * horizon_point["emission_by_layer"]
            emission_pool += horizon_weight * horizon_point["emission_from_pool"]
        else:
            emission_unlayered = emission_sintered if horizon_point.get("sintered", False) else emission_melt
            emission_unlayered += horizon_weight * horizon_point["ring_flux"][0][0]

    # the twilight zone under a stellar disk: past the terminator, loose regolith, or the rock or melt of a cap that reaches it
    for weight, point in zip(disk.twilight_weight, disk.twilight_points):
        if "emission_by_layer" in point and not point.get("sintered", False):
            heating += 2 * weight * (point["stellar_heating"] @ point["area"])
            emission += weight * point["emission_by_layer"]
            emission_pool += weight * point["emission_from_pool"]
        else:
            emission_unlayered = emission_sintered if point.get("sintered", False) else emission_melt
            emission_unlayered += weight * point["ring_flux"][0][0]
            absorbed = np.sum(point["stellar_heating"] @ point["area"]) if "stellar_heating" in point else point.get("absorbed_starlight", 0.0)
            melt_heating += 2 * weight * absorbed

    # how much of the thermal light and of the absorbed starlight the layers account for
    by_layers = emission.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        emission_fraction = np.where(F_thermal > 0, by_layers / F_thermal, np.nan)
        counted = by_layers + emission_pool + emission_sintered + emission_melt + seen["night_thermal"]
        emission_closure = np.where(F_thermal > 0, counted / F_thermal - 1, np.nan)
    absorbed = heating.sum() + melt_heating

    return dict(z_int=z_int, fractions=np.array(DEPTH_FRACTIONS), heating=heating, emission=emission,
                emission_other=F_thermal - emission.sum(axis=1), emission_pool=emission_pool,
                emission_sintered=emission_sintered, emission_melt=emission_melt, emission_night=seen["night_thermal"],
                emission_closure=emission_closure, emission_fraction=emission_fraction,
                heating_fraction=float(heating.sum() / absorbed) if absorbed > 0 else np.nan,
                heating_depth=find_contribution_depths(z_int, heating), emission_depth=find_contribution_depths(z_int, emission))
