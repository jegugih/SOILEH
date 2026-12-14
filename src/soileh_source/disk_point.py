"""
solves one point of the disk: all its facets as regolith columns, coupled through a well-mixed pool of diffuse light
symbols as in column.py; mu0: cosine of the stellar zenith angle; l wavelength, i layers, n columns
"""

import warnings

import numpy as np

from soileh_source import contribution
from soileh_source import facets
from soileh_source import observer
from soileh_source import phys_const as pc
from soileh_source import planck
from soileh_source.column import ConvergenceWarning

POOL_TOLERANCE = 1e-6           # largest change of the pool's spectrum between iterations, relative to its power
N_POOL_MAX = 30
T_FLOOR = 20.0                  # lowest first-guess temperature, in K
GUESS_EMISSIVITY = 0.9          # factor on the absorbed flux in the first guess of the column temperatures


def build_pool(response, columns, lit, heating_beam, U_beam_lit, U_beam, F_interior):
    """
    builds the pool at the start of its iteration, as a dict; None if no facet sees another or nothing heats them
    its stellar part is exact, U_stellar = <U_beam> / (1 - beta R), with beta = <v>
        <>: mean over the columns, weighted by area and exchange fraction v; R: diffuse reflectance
        U_beam: starlight scattered out of the columns [W m^-2 um^-1] (U_beam_lit: of the lit ones only)
    its thermal part starts with the right power but a Planck spectrum; F_interior: internal heat per column [W m^-2]
    """

    v = columns["exchange_fraction"]
    weight = columns["area"] * v
    if not weight.sum() > 0:
        return None

    # the multiple reflections between facets sum to 1 / (1 - beta R)
    beta = np.sum(weight * v) / weight.sum()
    reflection_sum = 1.0 - beta * response.R_diffuse
    U_stellar = U_beam @ weight / weight.sum() / reflection_sum

    # power of the pool [W m^-2], from what each column receives from outside it
    power_in = np.zeros(lit.size)
    power_in[lit] = heating_beam.sum(axis=0) + U_beam_lit.T @ response.dlam
    power = np.sum(weight * (power_in + F_interior)) / weight.sum() / (1.0 - beta)
    if not power > 0:
        return None
    power_thermal = max(power - np.sum(U_stellar * response.dlam), 0.0)

    # first guess of the thermal spectrum
    U_thermal = planck.calculate_planck(response.lam, np.array(max((power_thermal / pc.SIGMA_SB)**0.25, T_FLOOR)))
    U_thermal *= power_thermal / np.sum(U_thermal * response.dlam)

    return dict(weight=weight, reflection_sum=reflection_sum, power=power, power_thermal=power_thermal,
                U_stellar=U_stellar, U_thermal=U_thermal)


def update_thermal_pool(response, pool, T_lay):
    """ updates the pool's thermal spectrum from the column temperatures, and returns its relative change """

    B = planck.calculate_planck(response.lam, T_lay)
    U_thermal = response.calculate_thermal_flux(B) @ pool["weight"] / pool["weight"].sum() / pool["reflection_sum"]
    U_thermal *= pool["power_thermal"] / np.sum(U_thermal * response.dlam)

    change = np.sum(np.abs(U_thermal - pool["U_thermal"]) * response.dlam) / pool["power"]
    pool["U_thermal"] = U_thermal

    return change


def pool_loop(response, columns, pool, heating_fixed, mu0):
    """
    solves the column temperatures and the pool's thermal spectrum in turn
    returns T_lay (i, n), the number of iterations, the last relative change of the pool and the largest residual of the
    last temperature solve, relative to a column's heating; heating_fixed [W m^-2], (i, n)
    """

    def calculate_heating():
        """ returns the fixed heating plus the pool's, (i, n) """
        U_pool = pool["U_thermal"] + pool["U_stellar"]
        return heating_fixed + np.outer(response.heating_per_E.T @ U_pool, columns["exchange_fraction"])

    # first guess: isothermal columns
    heating = heating_fixed if pool is None else calculate_heating()
    T_guess = np.maximum((GUESS_EMISSIVITY * heating.sum(axis=0) / pc.SIGMA_SB)**0.25, T_FLOOR)
    T_lay = np.broadcast_to(T_guess, heating.shape).copy()

    # without a pool, one solve is enough
    if pool is None:
        return *response.solve_temperature(heating_fixed, T_lay, return_residual=True), 1, 0.0

    # otherwise iterate, with one last solve once the pool has converged
    for n_iterations in range(1, N_POOL_MAX + 1):
        T_lay, residual = response.solve_temperature(calculate_heating(), T_lay, return_residual=True)
        change = update_thermal_pool(response, pool, T_lay)
        if change < POOL_TOLERANCE:
            return *response.solve_temperature(calculate_heating(), T_lay, return_residual=True), n_iterations, change

    warnings.warn(f"pool not converged at mu0d = {mu0:.3f}: change {change:.2e}", ConvergenceWarning)

    return T_lay, residual, n_iterations, change


def solve_disk_point(response, facet_grid, mu0, S, F_int=0.0, rerad=True, backscatter=None, return_albedos=False,
                     backscatter_zero_phase=None, return_contributions=False, exit_response=None, return_intensity=True):
    """
    solves the temperatures at one disk point and returns its intensity toward the observer and its columns, as a dict
    S [W m^-2 um^-1]; F_int: internal heat flux [W m^-2]; backscatter only changes what the observer sees
    return_albedos: adds the starlight reflected to the sky per unit horizontal area and, with the intensity, the
    reflected intensity at zero phase
    return_contributions: adds where the starlight is absorbed and which layers emit the thermal light seen (contribution.py)
    exit_response: response.calculate_exit_response(observer.make_exit_nodes()), needed under a stellar disk
    return_intensity: False leaves out what the observer of the eclipse sees, e.g. for a phase curve alone
    """

    # the shadowed area keeps its columns if anything heats them: other facets, or the interior
    columns = facet_grid.build_columns(mu0, rerad=rerad, keep_shaded=rerad or F_int > 0)
    cos_incidence, area, v = columns["cos_incidence"], columns["area"], columns["exchange_fraction"]
    lit = cos_incidence > 0
    n_lam, n_columns = response.lam.size, cos_incidence.size

    # heating by the direct beam and from the interior, and the starlight scattered out of the top
    soft_shadows = "beam_cosines" in columns
    beam_cosines, beam_weights = facets.pick_beams(columns)
    B_eq, heating_beam, U_beam_lit, bottom_leak = response.calculate_beam_response(beam_cosines, S, beam_weights)
    F_interior = F_int * columns["cos_theta"]
    heating_fixed = np.zeros((response.n_layers, n_columns))
    heating_fixed[:, lit] = heating_beam
    heating_fixed[-1] += F_interior
    U_beam = np.zeros((n_lam, n_columns))
    U_beam[:, lit] = U_beam_lit

    # temperatures, together with the light that the facets exchange
    pool = build_pool(response, columns, lit, heating_beam, U_beam_lit, U_beam, F_interior)
    T_lay, newton_residual, n_pool_iterations, pool_change = pool_loop(response, columns, pool, heating_fixed, mu0)
    no_light = np.zeros(n_lam)
    U_pool_thermal, U_pool_stellar = (no_light, no_light) if pool is None else (pool["U_thermal"], pool["U_stellar"])

    # outgoing flux of each column, and the energy budget per unit horizontal area
    B = planck.calculate_planck(response.lam, T_lay)
    E_thermal, E_stellar = np.outer(U_pool_thermal, v), np.outer(U_pool_stellar, v)
    U_top = response.calculate_thermal_flux(B) + U_beam + response.R_diffuse[:, None] * (E_thermal + E_stellar)
    energy_out = np.sum(area * columns["sky_fraction"] * (response.dlam @ U_top))
    energy_in = columns["horizontal_flux"] * np.sum(S * response.dlam) + F_int if soft_shadows else mu0 * np.sum(S * response.dlam) + F_int
    energy_ratio, leak_ratio = ((energy_out / energy_in, np.sum(area[lit] * bottom_leak) / energy_in) if energy_in > 0
                                else (np.nan, 0.0))
    point = dict(columns, T=T_lay, energy_ratio=energy_ratio, bottom_leak=leak_ratio, U_pool=U_pool_thermal + U_pool_stellar,
                 U_pool_thermal=U_pool_thermal, U_pool_stellar=U_pool_stellar, n_pool_iterations=n_pool_iterations,
                 pool_change=pool_change, newton_residual=newton_residual)

    def calculate_visible_intensity(backscatter_setup):
        """ returns the thermal and stellar intensity of the point: its lit columns, each seen along its own incidence """
        if soft_shadows:
            return observer.calculate_point_intensity(response, exit_response, facet_grid, point, mu0, S, backscatter_setup, B_eq)
        I_thermal, I_stellar = response.calculate_emergent_intensity(cos_incidence[lit], S, B[:, :, lit], B_eq, E_thermal[:, lit],
                                                                     E_stellar[:, lit], backscatter_setup)
        return I_thermal @ columns["visible_weight"][lit], I_stellar @ columns["visible_weight"][lit]

    if return_intensity:
        point["I_thermal"], point["I_reflected"] = calculate_visible_intensity(backscatter)

    # for the albedos
    if return_albedos:
        point["F_reflected_to_sky"] = (U_beam + response.R_diffuse[:, None] * E_stellar) @ (area * columns["sky_fraction"])
    if return_albedos and return_intensity:
        point["I_reflected_zero_phase"] = (point["I_reflected"] if backscatter_zero_phase is None
                                           else calculate_visible_intensity(backscatter_zero_phase)[1])

    # where the starlight is absorbed, and where the thermal light seen is emitted
    if return_contributions:
        view_weights = None
        if soft_shadows and mu0 > 0:
            view_weights = observer.build_view_weights(facet_grid, point, np.array([[mu0]]), np.zeros((1, 1)),
                                                       np.array([[1.0 / mu0]]))[0]
        point.update(contribution.calculate_point_contributions(response, columns, lit, B, E_thermal, heating_beam, U_pool_stellar,
                                                                view_weights, exit_response))

    return point
