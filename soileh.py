#!/usr/bin/env python3
"""
soileh.py: 1.5D radiative-conductive model of a rough, semi-transparent regolith. Dayside emission and secondary-eclipse
spectrum of a bare, tidally locked rocky planet, with zero-phase scattering based on the Hapke model, subsurface temperature 
gradient, internal temperature, surface roughness, and molten patches. 

See README.md for a quick start, the input files, the main parameters and the outputs.

Author: Jegug Ih
email: jih@stsci.edu

I acknowledge the use of Claude by Anthropic, which helped me write this code and its docstrings and README.
"""
import os
import warnings
from concurrent.futures import ThreadPoolExecutor

# the scripts reach all modules through this file, e.g. so.read, so.pc and so.PARAMS
from soileh_source import column
from soileh_source import contribution
from soileh_source import disk
from soileh_source import disk_point
from soileh_source import facets
from soileh_source import grids
from soileh_source import lateral
from soileh_source import sinter_melt
from soileh_source import observables
from soileh_source import observer
from soileh_source import phase_curve
from soileh_source import phys_const as pc
from soileh_source import planck
from soileh_source import read
from soileh_source import scattering
from soileh_source import stellar_disk
from soileh_source import weathering
from soileh_source import write
from soileh_source.parameters import (PARAMS, TABLE_PROPERTIES, Lighting, check_parameter_names, check_parameters,
                                      fill_table_properties, list_blackbody_parameters, list_sintered_parameters,
                                      pick_light_options)

# results of the eclipse spectrum that have no meaning without one, and those that describe the disk behind any result
ECLIPSE_RESULTS = ("depth", "depth_thermal", "depth_reflected", "Fp", "Fp_thermal", "Fp_reflected", "Tb", "Tb_thermal", "beaming",
                   "beaming_thermal", "contributions")
DISK_RESULTS = ("lighting", "lit_sky_fractions", "soft_shadows", "mu", "wmu", "disk_points", "sinter", "melt", "facet_grid", "energy_ratio",
                "twilight_mu", "twilight_points", "A_s", "A_B", "starlight_caught")


def run_soileh(params, response=None, verbose=True, check_response=True, sintered_response=None):
    """
    runs soileh for params (start from dict(PARAMS, ...)) and returns a dict: lam, dlam [um]; the eclipse spectrum depth
    = (Rp/R*)^2 Fp/F* with depth_thermal and depth_reflected, the planet's flux Fp [W m^-2 um^-1], Tb [K] and the albedos;
    disk_points, the solved columns of each disk point; and "eclipse" and "phase_curve", the two solutions of the disk,
    each with its own lighting and diagnostics (None if not asked for)
    alpha: phase angle [rad] of the eclipse spectrum's reflected light; alpha_contact: that of first contact, the orbit's alone
    response: a RegolithResponse to reuse between models with the same optics, grids and column parameters; build it from
    the optics after weathering (weathering.weather_optics)
    check_response: False accepts a response built from something else, e.g. optics that are not in a file, though never
    one on another wavelength grid; the optics
    that it was built from then stand for those of optics_file and its weathering everywhere, also in what the observer sees
    sintered_response: with sinter_T, a RegolithResponse of the sintered rock to reuse, built for list_sintered_parameters(params)
    blackbody = True in params runs a smooth blackbody instead, whatever the optics, the surface settings and the responses
    """

    # a blackbody has its own parameters in place of those of the regolith, and its own response
    check_parameter_names(params)
    if params["blackbody"]:
        params, response, sintered_response = list_blackbody_parameters(params), None, None
    check_parameters(params)
    if not params["strict"]:
        return solve_planet(params, response, verbose, check_response, sintered_response)

    # strict: a solve that doesn't converge is an error
    with warnings.catch_warnings():
        warnings.simplefilter("error", column.ConvergenceWarning)
        return solve_planet(params, response, verbose, check_response, sintered_response)


def solve_planet(params, response, verbose, check_response, sintered_response):
    """ runs soileh for parameters that have passed their check; arguments and results as run_soileh """

    # read the star and the regolith optics onto the wavelength grid [um], then weather the regolith; a response that is
    # not to be checked brings its own optics
    lam, dlam, lam_edges = grids.make_wavelength_grid(params)
    F_star = read.read_stellar_flux(params["stellar_file"], lam_edges, params["stellar_flux_scale"])
    for prebuilt in (response, sintered_response):
        if prebuilt is not None:
            column.check_response_grid(prebuilt, lam, dlam)
    # the porosity and the grain size as the optics table gives them, where "file" asks for that
    if any(isinstance(params[name], str) for name in TABLE_PROPERTIES):
        if params["optics_file"] is None:
            raise ValueError("porosity or grain_size = 'file' needs optics_file, the table that gives them")
        params = fill_table_properties(params, read.read_table_properties(params["optics_file"]), params["optics_file"])

    if params["blackbody"]:
        omega_star, delta_star = column.make_blackbody_optics(lam)
    elif response is not None and not check_response:
        omega_star, delta_star = response.omega_star, response.delta_star
    else:
        read.check_inversion(params["optics_file"], params["exact_angles"])
        omega_star, delta_star = read.read_regolith_optics(params["optics_file"], lam)
        omega_star, delta_star = weathering.weather_optics(params, lam, omega_star, delta_star)

    # build what all disk points share: the column response and the corrections to the reflected light
    if response is None:
        response = column.build_regolith_response(params, lam, dlam, omega_star, delta_star)
    elif check_response:
        column.check_response(response, params, lam, dlam, omega_star, delta_star)
    system = observables.calculate_system(params, F_star, dlam)
    alpha, theta_star = scattering.calculate_eclipse_geometry(params)
    backscatter, backscatter_zero_phase = scattering.build_backscatter_for_run(params, lam, omega_star, delta_star, alpha, theta_star)

    # the sky fractions and the shadows to use for the eclipse spectrum and for the phase curve
    eclipse_lighting, phase_lighting = pick_light_options(params)
    has_eclipse, has_phase_curve = bool(params["return_eclipse"]), params["phase_curve_angles"] is not None

    # what a column sends along the exit nodes per unit source, for an observer away from the star or under a stellar disk
    looks_through_exit_nodes = (has_eclipse and eclipse_lighting.soft_shadows) or has_phase_curve
    exit_response = response.calculate_exit_response(observer.make_exit_nodes()) if looks_through_exit_nodes else None
    regolith = disk.RegolithSurface(response=response, exit_response=exit_response, backscatter=backscatter,
                                    backscatter_zero_phase=backscatter_zero_phase, rms=params["roughness_rms"],
                                    roughness_length=params["roughness_length"],
                                    phases=phase_curve.prepare_phases(params, lam, backscatter, theta_star))

    # the rock that the regolith sinters into where it is hot enough, a regolith of its own
    sintered = None
    if params["sinter_T"] is not None:
        sintered = build_sintered_surface(params, lam, dlam, alpha, theta_star, sintered_response, check_response,
                                          looks_through_exit_nodes)

    # the eclipse's disk serves the phase curve too if the lighting is the same
    shares_disk = has_eclipse and has_phase_curve and phase_lighting == eclipse_lighting

    # solve the disk points in parallel threads (NumPy releases the GIL)
    n_threads = params["n_threads"] or min(params["n_mu"], os.cpu_count())
    with ThreadPoolExecutor(n_threads) as threads:

        def solve_disk(lighting, *, seen_at_eclipse, seen_at_phases):
            """ solves the disk points for one Lighting, for the eclipse spectrum, the phase curve or both """
            return disk.solve_disk(params, regolith, system, lighting, theta_star=theta_star, sintered=sintered,
                                   seen_at_eclipse=seen_at_eclipse, seen_at_phases=seen_at_phases, map_points=threads.map)

        eclipse_disk = None
        if has_eclipse:
            eclipse_disk = solve_disk(eclipse_lighting, seen_at_eclipse=True, seen_at_phases=shares_disk)

        # the disk points seen from each phase angle of a phase curve, solved again if its lighting differs from the eclipse's
        phase_disk, observed_phases = None, None
        if has_phase_curve:
            phase_disk = eclipse_disk if shares_disk else solve_disk(phase_lighting, seen_at_eclipse=False, seen_at_phases=True)
            observed_phases = phase_curve.calculate_phase_curve(params, response, phase_disk, system, F_star, regolith.phases,
                                                                exit_response=exit_response, theta_star=theta_star)
            observed_phases.update(observables.summarize_disk(phase_disk, system, dlam))
            observed_phases["f_eff"] = observables.calculate_effective_f(
                observed_phases["Fp_thermal"] @ dlam, observed_phases["A_B"], observed_phases["starlight_caught"], system)

    # collect the results: what the run shares, then each solution of the disk with its own lighting and diagnostics
    out = dict(lam=lam, dlam=dlam, Fstar=F_star, ssa=omega_star, delta=delta_star, T_max=system.T_max, S_bol=system.S_bol,
               F_int=system.F_int, z=response.z_lay, response=response, alpha=alpha,
               alpha_contact=scattering.calculate_contact_angle(params), theta_star=theta_star, backscatter=backscatter,
               sintered_response=None if sintered is None else sintered.response, eclipse=None, phase_curve=observed_phases)
    if has_eclipse:
        out["eclipse"] = observables.summarize_eclipse(params, response, eclipse_disk, system, F_star, alpha)

    # the eclipse's results at the top level too; without an eclipse, the disk of the phase curve and no spectrum
    out.update(dict.fromkeys(ECLIPSE_RESULTS + ("A_g", "A_obs", "f_eff")))
    if has_eclipse:
        out.update(out["eclipse"])
    else:
        out.update({name: observed_phases[name] for name in DISK_RESULTS if name in observed_phases})

    # report
    if verbose:
        write.print_summary(params, out)
    if params["out_prefix"]:
        write.write_outputs(params, out)

    return out


def build_sintered_surface(params, lam, dlam, alpha, theta_star, sintered_response, check_response, looks_through_exit_nodes):
    """
    builds the rock that the regolith sinters into, as a disk.RegolithSurface: its response from sinter_optics_file and
    sinter_k_cond, or sintered_response after a check, its corrections to the reflected light at the eclipse and at the
    phase angles, and its roughness; a sintered_response that is not to be checked brings its own optics
    """

    rock = list_sintered_parameters(params)
    if sintered_response is not None and not check_response:
        omega_star, delta_star = sintered_response.omega_star, sintered_response.delta_star
    else:
        read.check_inversion(rock["optics_file"], rock["exact_angles"])
        omega_star, delta_star = read.read_regolith_optics(rock["optics_file"], lam)
    if sintered_response is None:
        sintered_response = column.build_regolith_response(rock, lam, dlam, omega_star, delta_star)
    elif check_response:
        column.check_response(sintered_response, rock, lam, dlam, omega_star, delta_star)
    backscatter, backscatter_zero_phase = scattering.build_backscatter_for_run(rock, lam, omega_star, delta_star, alpha, theta_star)
    exit_response = sintered_response.calculate_exit_response(observer.make_exit_nodes()) if looks_through_exit_nodes else None

    return disk.RegolithSurface(response=sintered_response, exit_response=exit_response, backscatter=backscatter,
                                backscatter_zero_phase=backscatter_zero_phase, rms=rock["roughness_rms"],
                                roughness_length=rock["roughness_length"],
                                phases=phase_curve.prepare_phases(rock, lam, backscatter, theta_star))

