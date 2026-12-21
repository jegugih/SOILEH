"""
solves one point of the disk: all its facets as regolith columns, coupled through a well-mixed pool of diffuse light
and through the heat that they conduct sideways (lateral.py)
symbols as in column.py; mu0: cosine of the stellar zenith angle; l wavelength, i layers, n columns
"""

import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np

from soileh_source import column
from soileh_source import contribution
from soileh_source import facets
from soileh_source import lateral
from soileh_source import observer
from soileh_source import phys_const as pc
from soileh_source import planck
from soileh_source.column import ConvergenceWarning

POOL_TOLERANCE = 1e-6           # largest change of the pool's spectrum between iterations, relative to its power, and largest
                                # heat that the facets' exchange may create, relative to their mean heating
N_POOL_MAX = 30
T_FLOOR = 20.0                  # lowest first-guess temperature, in K
GUESS_EMISSIVITY = 0.9          # factor on the absorbed flux in the first guess of the column temperatures


@dataclass
class BeamSolution:
    """
    what the starlight does at a disk point, whatever its temperatures (calculate_point_beam)
        heating         flux that each layer of the lit columns absorbs from the beam [W m^-2], (i, n_lit)
        U_top           starlight scattered out of their tops [W m^-2 um^-1], (l, n_lit)
        bottom_leak     flux lost through their bottoms [W m^-2], (n_lit)
        emergent        the beam's light back along each column's incidence (column.calculate_emergent_beam), which an
                        observer in line with a point star sees; None if nobody looks that way
        observed_flux   the beam's multiple and single scattering toward each view through the exit nodes, by the name
                        of the view (observer.sum_seen_beam)
    """

    heating: np.ndarray
    U_top: np.ndarray
    bottom_leak: np.ndarray
    emergent: Optional[tuple]
    observed_flux: dict


@dataclass
class RadiationPool:
    """
    the diffuse light that the facets of a disk point exchange, well mixed (build_pool)
        U_thermal, U_stellar    its thermal and its stellar part [W m^-2 um^-1], (l) each
        exchanges               False if no facet sees another or nothing heats them: the pool is dark, and the rest unset
        weight                  area times exchange fraction of each column, (n)
        reflection_sum          1 - beta R, which sums the reflections between facets, (l)
        beta                    mean share of the pool's light that the columns send back into it
        power, power_thermal    power of the pool and of its thermal part [W m^-2]
        power_radiative         power of the pool if no heat moves sideways [W m^-2]
    """

    U_thermal: np.ndarray
    U_stellar: np.ndarray
    exchanges: bool = False
    weight: Optional[np.ndarray] = None
    reflection_sum: Optional[np.ndarray] = None
    beta: float = 0.0
    power: float = 0.0
    power_thermal: float = 0.0
    power_radiative: float = 0.0


# ---------------------------------------------------------------- the starlight
def calculate_point_beam(response, columns, S, *, backscatter=None, exit_response=None, views=None, seen_along_incidence=False,
                         uniform_beam=None):
    """
    returns what the starlight does at a disk point whatever its temperatures, as a BeamSolution; worked out once, it
    serves the temperature solve and every observer of the point
    columns: its facets.FacetColumns; views: who looks through the exit nodes of exit_response (observer.build_point_views)
    seen_along_incidence: somebody looks back along each lit column's incidence, in line with a point star
    uniform_beam: response.build_uniform_beam(S), which the points of a disk share, where the response has uniform_depths;
    None builds it here
    """

    cos_incidence, beam_weights = facets.pick_beams(columns)

    # one extinction length at every wavelength: the beam in two factors, without arrays by wavelength, layer and column
    if response.uniform_depths:
        if uniform_beam is None:
            uniform_beam = response.build_uniform_beam(S)
        profile, heating, U_top, bottom_leak = response.calculate_uniform_beam_response(cos_incidence, uniform_beam, beam_weights)
        source = column.BeamSource(spectrum=uniform_beam.spectrum, profile=profile)
    else:
        B_eq, heating, U_top, bottom_leak = response.calculate_beam_response(cos_incidence, S, beam_weights)
        source = column.BeamSource(full=B_eq)

    emergent = None
    if seen_along_incidence:
        emergent = response.calculate_emergent_beam(cos_incidence, source.expand(), backscatter)
    observed_flux = {}
    if views:
        observed_flux = observer.sum_seen_beam(response, exit_response, columns, views, S, backscatter=backscatter, source=source)

    return BeamSolution(heating=heating, U_top=U_top, bottom_leak=bottom_leak, emergent=emergent, observed_flux=observed_flux)


def spread_over_columns(columns, of_lit_columns):
    """ returns an array over all columns (..., n) that holds of_lit_columns (..., n_lit) in the lit ones and zero in the shade """

    of_all_columns = np.zeros(of_lit_columns.shape[:-1] + (columns.lit.size,))
    of_all_columns[..., columns.lit] = of_lit_columns

    return of_all_columns


# ---------------------------------------------------------------- the temperatures and the pool
def build_pool(response, columns, beam, F_int):
    """
    builds the RadiationPool at the start of its iteration; a dark one if no facet sees another or nothing heats them
    its stellar part is exact, U_stellar = <U_beam> / (1 - beta R), with beta = <exchange_fraction>
        <>: mean over the columns, weighted by area and exchange fraction; R: diffuse reflectance
        U_beam: starlight scattered out of the columns [W m^-2 um^-1], beam.U_top in the lit ones
    its thermal part starts with the right power but a Planck spectrum; F_int: internal heat flux [W m^-2]
    """

    dark = RadiationPool(U_thermal=np.zeros(response.lam.size), U_stellar=np.zeros(response.lam.size))
    weight = columns.area * columns.exchange_fraction
    if not weight.sum() > 0:
        return dark

    # the multiple reflections between facets sum to 1 / (1 - beta R)
    beta = np.sum(weight * columns.exchange_fraction) / weight.sum()
    reflection_sum = 1.0 - beta * response.R_diffuse
    U_stellar = spread_over_columns(columns, beam.U_top) @ weight / weight.sum() / reflection_sum

    # power of the pool [W m^-2], from what each column receives from outside it: the beam, absorbed or scattered, and the interior
    power_in = spread_over_columns(columns, beam.heating.sum(axis=0) + beam.U_top.T @ response.dlam)
    power = np.sum(weight * (power_in + F_int * columns.cos_theta)) / weight.sum() / (1.0 - beta)
    if not power > 0:
        return dark
    power_thermal = max(power - np.sum(U_stellar * response.dlam), 0.0)

    # first guess of the thermal spectrum
    U_thermal = planck.calculate_planck(response.lam, np.array(max((power_thermal / pc.SIGMA_SB)**0.25, T_FLOOR)))
    U_thermal *= power_thermal / np.sum(U_thermal * response.dlam)

    return RadiationPool(U_thermal=U_thermal, U_stellar=U_stellar, exchanges=True, weight=weight, reflection_sum=reflection_sum,
                         beta=beta, power=power, power_thermal=power_thermal, power_radiative=power)


def update_thermal_pool(response, pool, T_lay, lateral_gain=None):
    """
    updates the pool's thermal spectrum from the column temperatures, and returns its relative change
    lateral_gain: heat that each column gains sideways and radiates too [W m^-2], (n)
    """

    # the heat that moves sideways adds up to zero over the facets, but not over what each of them sends into the pool
    if lateral_gain is not None:
        pool.power = pool.power_radiative + np.sum(pool.weight * lateral_gain) / pool.weight.sum() / (1.0 - pool.beta)
        pool.power_thermal = max(pool.power - np.sum(pool.U_stellar * response.dlam), 0.0)

    # the columns' thermal flux, with the Planck function from its table: no array by wavelength, layer and column
    U_thermal = response.sum_thermal_flux(T_lay, pool.weight) / pool.weight.sum() / pool.reflection_sum
    U_thermal *= pool.power_thermal / np.sum(U_thermal * response.dlam)

    change = np.sum(np.abs(U_thermal - pool.U_thermal) * response.dlam) / pool.power
    pool.U_thermal = U_thermal

    return change


def solve_temperatures(response, columns, pool, heating_fixed, mu0, lateral_conductance=None):
    """
    solves the column temperatures, the pool's thermal spectrum and the mean column in turn, until none of them changes
    heating_fixed: what heats each layer whatever the pool does, the beam and the interior [W m^-2], (i, n)
    lateral_conductance: of each layer to the mean column [W m^-2 K^-1], (i); None: no heat moves sideways
    returns T_lay (i, n), the largest residual of the last temperature solve relative to a column's heating, the number
    of iterations and the last relative change of the pool, or the heat that the facets' exchange created if that is larger
    """

    def calculate_heating():
        """ returns the fixed heating plus the pool's, (i, n) """
        U_pool = pool.U_thermal + pool.U_stellar
        return heating_fixed + np.outer(response.heating_per_E.T @ U_pool, columns.exchange_fraction)

    # first guess: isothermal columns
    heating = calculate_heating() if pool.exchanges else heating_fixed
    T_guess = np.maximum((GUESS_EMISSIVITY * heating.sum(axis=0) / pc.SIGMA_SB)**0.25, T_FLOOR)
    T_lay = np.broadcast_to(T_guess, heating.shape).copy()

    # without exchange of any kind, one solve is enough
    exchanges_heat = lateral_conductance is not None and columns.area.size > 1 and heating.sum() > 0
    if not pool.exchanges and not exchanges_heat:
        return *response.solve_temperature(heating_fixed, T_lay, return_residual=True), 1, 0.0

    # the mean column that the facets exchange heat with
    if exchanges_heat:
        mean_heating = np.sum(columns.area * heating.sum(axis=0)) / columns.area.sum()
        mean_column = lateral.MeanColumn(response, lateral_conductance, columns.area, T_lay, mean_heating)

    def solve_columns(T_guess):
        """ solves the columns in the light of the pool and beside the mean column as they stand """
        if not exchanges_heat:
            return response.solve_temperature(calculate_heating(), T_guess, return_residual=True)
        return response.solve_temperature(calculate_heating() + mean_column.calculate_heating(), T_guess,
                                          lateral_conductance=lateral_conductance, mean_heating=mean_heating,
                                          return_residual=True)

    # otherwise iterate, with one last solve once the pool and the mean column have converged
    change, created_heat = 0.0, 0.0
    for n_iterations in range(1, N_POOL_MAX + 1):
        T_lay, residual = solve_columns(T_lay)
        if pool.exchanges:
            change = update_thermal_pool(response, pool, T_lay, mean_column.calculate_gain(T_lay) if exchanges_heat else None)
        if exchanges_heat:
            created_heat = mean_column.update(T_lay)
        if change < POOL_TOLERANCE and created_heat < POOL_TOLERANCE:
            return *solve_columns(T_lay), n_iterations, max(change, created_heat)

    warnings.warn(f"facets not converged at mu0d = {mu0:.3f}: change of the pool {change:.2e}, heat created between them "
                  f"{created_heat:.2e}", ConvergenceWarning)

    return T_lay, residual, n_iterations, max(change, created_heat)


def calculate_energy_balance(response, columns, U_top, *, mu0, S, F_int, bottom_leak):
    """
    returns the energy that the point sends to the sky over what it receives from the star and the interior, and the
    share of that lost through the bottoms of the lit columns, both per unit horizontal area
    U_top: flux out of the top of each column [W m^-2 um^-1], (l, n); bottom_leak [W m^-2], (n_lit)
    """

    # a horizontal surface catches mu0 of S from a point star, and under a stellar disk what its sources add up to
    starlight_caught = columns.horizontal_flux if columns.has_beams else mu0
    energy_in = starlight_caught * np.sum(S * response.dlam) + F_int
    energy_out = np.sum(columns.area * columns.sky_fraction * (response.dlam @ U_top))
    if not energy_in > 0:
        return np.nan, 0.0

    return energy_out / energy_in, np.sum(columns.area[columns.lit] * bottom_leak) / energy_in


# ---------------------------------------------------------------- what is seen in line with the star, at zero phase
def observe_along_incidence(response, columns, S, B, E_thermal, E_stellar, *, emergent_beam, backscatter):
    """
    returns what an observer in line with a point star sees of a disk point, the lit columns each along its own
    incidence: the thermal and the reflected intensity (l)
    B: Planck function of the layers (l, j, n); E_thermal, E_stellar: the pool's light on each column (l, n)
    emergent_beam: BeamSolution.emergent
    """

    lit = columns.lit
    cos_incidence, visible_weight = columns.cos_incidence[lit], columns.visible_weight[lit]
    I_thermal, I_pool = response.calculate_emergent_thermal(cos_incidence, B[:, :, lit], E_thermal[:, lit], E_stellar[:, lit])
    I_reflected = response.calculate_emergent_starlight(cos_incidence, S, emergent_beam, I_pool, backscatter)

    return I_thermal @ visible_weight, I_reflected @ visible_weight


def observe_through_exit_nodes(exit_response, point, view_weights, emission, *, observed_beam, backscatter):
    """
    returns what an observer in line with the center of a stellar disk sees of a disk point, every column through the exit
    nodes and so penumbra too: the thermal and the reflected intensity (l)
    view_weights: of that one observer (1, n, e); emission, observed_beam: as observer.calculate_seen_flux
    """

    F_thermal, F_reflected = observer.calculate_seen_flux(exit_response, point, view_weights, emission, observed_beam=observed_beam,
                                                          phase_averages=observer.pick_phase_averages(backscatter, emission.shape[0]))

    return F_thermal[0], F_reflected[0]


# ---------------------------------------------------------------- one disk point
def solve_disk_point(response, facet_grid, mu0, S, *, F_int=0.0, rerad=True, lateral_conductance=None, backscatter=None,
                     backscatter_zero_phase=None, exit_response=None, phases=None, return_intensity=True, return_albedos=False, return_contributions=False,
                     uniform_beam=None):
    """
    solves one disk point and returns it as a dict: its columns (the fields of facets.FacetColumns, and "columns"
    itself), their temperatures T (i, n), the pool's spectra, the energy balance, the convergence, and area_ratio, the
    true area of all facets per unit horizontal area, with the shade that has no columns
    S: starlight at the planet [W m^-2 um^-1]; F_int: internal heat flux [W m^-2]; rerad: the facets exchange light
    lateral_conductance: of each layer to the mean column, lateral.calculate_lateral_conductance (i); None: no heat moves sideways
    backscatter, backscatter_zero_phase: corrections to the reflected light for the observers of phases and for zero phase
    (scattering.build_backscatter_for_run); they change only what is seen
    exit_response: response.calculate_exit_response(observer.make_exit_nodes()), needed under a stellar disk and for phases
    phases: a phase_curve.PhaseGeometry; adds ring_flux, the thermal and the reflected flux of the ring at mu0 toward
    each phase angle, (a, l) each
    uniform_beam: response.build_uniform_beam(S), which the points of a disk share (calculate_point_beam)
    return_intensity: adds I_thermal and I_reflected (l), what an observer in line with the star sees, at zero phase
    return_albedos: adds F_reflected_to_sky (l)
    return_contributions: adds where starlight is absorbed and which layers emit the thermal light seen at the first phase
    angle of phases (contribution.py)
    """

    n_lam = response.lam.size

    # the facets as columns; the shadowed area keeps its own if anything heats them: other facets, or the interior
    columns = facet_grid.build_columns(mu0, rerad=rerad, keep_shaded=rerad or F_int > 0 or lateral_conductance is not None)

    # who looks through the exit nodes: those at the phase angles, and under a stellar disk the one in line with the star
    views = observer.build_point_views(facet_grid, columns, mu0, alpha=None if phases is None else phases.alpha,
                                       looks_from_star=columns.has_beams and return_intensity)

    # what the starlight does here, once for the temperatures and for every observer
    beam = calculate_point_beam(response, columns, S, backscatter=backscatter, exit_response=exit_response, views=views,
                                seen_along_incidence=return_intensity and not columns.has_beams, uniform_beam=uniform_beam)

    # what heats each layer whatever the pool does: the beam, and at the bottom the interior
    heating_fixed = spread_over_columns(columns, beam.heating)
    heating_fixed[-1] += F_int * columns.cos_theta

    # temperatures, together with the light and the heat that the facets exchange
    pool = build_pool(response, columns, beam, F_int)
    T_lay, newton_residual, n_pool_iterations, pool_change = solve_temperatures(response, columns, pool, heating_fixed, mu0,
                                                                               lateral_conductance)

    # what leaves the top of each column: its own emission, the beam's scattered light and the pool's
    B = planck.calculate_planck(response.lam, T_lay)
    E_thermal, E_stellar = np.outer(pool.U_thermal, columns.exchange_fraction), np.outer(pool.U_stellar, columns.exchange_fraction)
    U_beam = spread_over_columns(columns, beam.U_top)
    U_top = response.calculate_thermal_flux(B) + U_beam + response.R_diffuse[:, None] * (E_thermal + E_stellar)
    energy_ratio, leak_ratio = calculate_energy_balance(response, columns, U_top, mu0=mu0, S=S, F_int=F_int,
                                                        bottom_leak=beam.bottom_leak)

    point = dict(columns.list_fields(), columns=columns, T=T_lay, energy_ratio=energy_ratio, bottom_leak=leak_ratio,
                 U_pool=pool.U_thermal + pool.U_stellar, U_pool_thermal=pool.U_thermal, U_pool_stellar=pool.U_stellar,
                 n_pool_iterations=n_pool_iterations, pool_change=pool_change, newton_residual=newton_residual,
                 area_ratio=facet_grid.area_ratio)

    # the thermal light of the columns along the exit nodes, for every view through them
    emission = observer.tabulate_emission(exit_response, B) if views else None

    # what an observer in line with the star sees, for the geometric albedo
    if return_intensity:
        if not columns.has_beams:
            I_thermal, I_reflected = observe_along_incidence(response, columns, S, B, E_thermal, E_stellar,
                                                             emergent_beam=beam.emergent, backscatter=backscatter_zero_phase)
        elif "star" in views:
            I_thermal, I_reflected = observe_through_exit_nodes(exit_response, point, views["star"], emission,
                                                                observed_beam=beam.observed_flux["star"],
                                                                backscatter=backscatter_zero_phase)
        else:
            I_thermal, I_reflected = np.zeros(n_lam), np.zeros(n_lam)
        point["I_thermal"], point["I_reflected"] = I_thermal, I_reflected

    # the starlight reflected to the sky, for the albedos
    if return_albedos:
        point["F_reflected_to_sky"] = (U_beam + response.R_diffuse[:, None] * E_stellar) @ (columns.area * columns.sky_fraction)

    # what the observers at the phase angles see of the ring at mu0
    if phases is not None:
        point["ring_flux"] = observer.calculate_seen_flux(exit_response, point, views["ring"], emission,
                                                          observed_beam=beam.observed_flux["ring"],
                                                          phase_averages=phases.averages)

    # where the starlight is absorbed, and where the thermal light seen is emitted
    if return_contributions:
        point.update(contribution.calculate_point_contributions(
            response, columns, B, E_thermal, beam.heating, pool.U_stellar, exit_response=exit_response,
            view_weights=views["ring"][0]))

    return point
