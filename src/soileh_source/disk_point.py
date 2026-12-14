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


def calculate_point_beam(response, exit_response, columns, S, backscatter, views, seen_along_incidence):
    """
    returns what the starlight does at a disk point whatever its temperatures, as a dict:
        heating         flux that each layer of the lit columns absorbs from the beam [W m^-2], (i, n_lit)
        U_top           starlight scattered out of their tops [W m^-2 um^-1], (l, n_lit)
        bottom_leak     flux lost through their bottoms [W m^-2], (n_lit)
        emergent        the beam's light back along each column's incidence (column.calculate_emergent_beam), if
                        seen_along_incidence: what the eclipse's observer sees of a point star
        seen            the beam's light toward each of views (observer.sum_seen_beam)
    worked out once, it serves the temperature solve and every observer of the point
    """

    beam_cosines, beam_weights = facets.pick_beams(columns)
    B_eq, heating, U_top, bottom_leak = response.calculate_beam_response(beam_cosines, S, beam_weights)

    emergent = None
    if seen_along_incidence:
        emergent = response.calculate_emergent_beam(beam_cosines, B_eq, backscatter)
    seen = observer.sum_seen_beam(response, exit_response, columns, views, S, backscatter, B_eq) if views else {}

    return dict(heating=heating, U_top=U_top, bottom_leak=bottom_leak, emergent=emergent, seen=seen)


def solve_disk_point(response, facet_grid, mu0, S, F_int=0.0, rerad=True, backscatter=None, return_albedos=False,
                     backscatter_zero_phase=None, return_contributions=False, exit_response=None, return_intensity=True,
                     phases=None):
    """
    solves the temperatures at one disk point and returns its intensity toward the observer and its columns, as a dict
    S [W m^-2 um^-1]; F_int: internal heat flux [W m^-2]; backscatter only changes what the observer sees
    return_albedos: adds the starlight reflected to the sky per unit horizontal area and, with the intensity, the
    reflected intensity at zero phase
    return_contributions: adds where the starlight is absorbed and which layers emit the thermal light seen (contribution.py)
    exit_response: response.calculate_exit_response(observer.make_exit_nodes()), needed under a stellar disk and for phases
    return_intensity: False leaves out what the observer of the eclipse sees, e.g. for a phase curve alone
    phases: the phase angles of a phase curve (phase_curve.prepare_phases); adds ring_flux, the thermal and the reflected
    flux of the ring at mu0 toward each, (a, l) each
    """

    # the shadowed area keeps its columns if anything heats them: other facets, or the interior
    columns = facet_grid.build_columns(mu0, rerad=rerad, keep_shaded=rerad or F_int > 0)
    cos_incidence, area, v = columns["cos_incidence"], columns["area"], columns["exchange_fraction"]
    lit = cos_incidence > 0
    n_lam, n_columns = response.lam.size, cos_incidence.size

    # who looks through the exit nodes: the eclipse's observer under a stellar disk, and those of a phase curve
    soft_shadows = "beam_cosines" in columns
    views = observer.build_point_views(facet_grid, columns, mu0, soft_shadows and (return_intensity or return_contributions),
                                       None if phases is None else phases["alpha"])

    # what the starlight does here, once for the temperatures and for every observer
    beam = calculate_point_beam(response, exit_response, columns, S, backscatter, views, return_intensity and not soft_shadows)

    # heating by the direct beam and from the interior, and the starlight scattered out of the top
    heating_beam, U_beam_lit, bottom_leak = beam["heating"], beam["U_top"], beam["bottom_leak"]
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

    # the thermal light of the columns along the exit nodes, for every view
    emission = observer.tabulate_emission(exit_response, B) if views else None

    def calculate_seen_flux(view, phase_averages):
        """ returns the thermal and the reflected flux through a view, (a, l) each """
        return observer.calculate_seen_flux(exit_response, point, views[view], emission, beam["seen"][view], phase_averages)

    # what the observer of the eclipse sees: under a stellar disk through the exit nodes, penumbra too; of a point star
    # the lit columns, each along its own incidence
    if return_intensity and soft_shadows:
        point["I_thermal"], point["I_reflected"] = np.zeros(n_lam), np.zeros(n_lam)
        if "eclipse" in views:
            I_thermal, I_reflected = calculate_seen_flux("eclipse", observer.pick_phase_averages(backscatter, n_lam))
            point["I_thermal"], point["I_reflected"] = I_thermal[0], I_reflected[0]
    elif return_intensity:
        visible_weight = columns["visible_weight"][lit]
        I_thermal, I_pool = response.calculate_emergent_thermal(cos_incidence[lit], B[:, :, lit], E_thermal[:, lit], E_stellar[:, lit])
        I_stellar = response.calculate_emergent_starlight(cos_incidence[lit], S, beam["emergent"], I_pool, backscatter)
        point["I_thermal"], point["I_reflected"] = I_thermal @ visible_weight, I_stellar @ visible_weight

    # for the albedos; at zero phase only the phase function and the surges differ
    if return_albedos:
        point["F_reflected_to_sky"] = (U_beam + response.R_diffuse[:, None] * E_stellar) @ (area * columns["sky_fraction"])
    if return_albedos and return_intensity:
        point["I_reflected_zero_phase"] = point["I_reflected"]
        if backscatter_zero_phase is not None and soft_shadows and "eclipse" in views:
            point["I_reflected_zero_phase"] = calculate_seen_flux("eclipse", observer.pick_phase_averages(backscatter_zero_phase, n_lam))[1][0]
        elif backscatter_zero_phase is not None and not soft_shadows:
            point["I_reflected_zero_phase"] = response.calculate_emergent_starlight(cos_incidence[lit], S, beam["emergent"], I_pool,
                                                                                    backscatter_zero_phase) @ visible_weight

    # what the observers of a phase curve see of the ring at mu0
    if phases is not None:
        point["ring_flux"] = calculate_seen_flux("ring", phases["averages"])

    # where the starlight is absorbed, and where the thermal light seen is emitted
    if return_contributions:
        view_weights = views["eclipse"][0] if "eclipse" in views else None
        point.update(contribution.calculate_point_contributions(response, columns, lit, B, E_thermal, heating_beam, U_pool_stellar,
                                                                view_weights, exit_response))

    return point
