#!/usr/bin/env python3
"""
soileh.py: 1.5D radiative-conductive model of a rough, semi-transparent regolith. Dayside emission and secondary-eclipse
spectrum of a bare, tidally locked rocky planet, with zero-phase scattering based on the Hapke model, subsurface temperature 
gradient, internal temperature, surface roughness, and molten patches. 

See README.md for usage, parameters (PARAMS), input files, outputs and model notes. 

Author: Jegug Ih
email: jih@stsci.edu

I acknowledge the use of Claude by Anthropic, which helped me write this code and its docstrings and README.
"""
import os
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np

# the scripts reach all modules through this file, e.g. so.read, so.pc and so.PARAMS
from soileh_source import column
from soileh_source import contribution
from soileh_source import disk_point
from soileh_source import facets
from soileh_source import grids
from soileh_source import melting
from soileh_source import observables
from soileh_source import phase_curve
from soileh_source import phys_const as pc
from soileh_source import planck
from soileh_source import read
from soileh_source import scattering
from soileh_source import stellar_disk
from soileh_source import write
from soileh_source.parameters import PARAMS, check_parameter_names


def run_soileh(params, response=None, verbose=True, check_response=True):
    """
    runs soileh for params (start from dict(PARAMS, ...)) and returns the spectrum and diagnostics (keys in README.md)
    response: a RegolithResponse to reuse between models with the same optics, grids and column parameters
    check_response: False accepts a response built from something else, e.g. optics that are not in a file
    """

    check_parameter_names(params)
    if params["strict"]:
        with warnings.catch_warnings():
            warnings.simplefilter("error", column.ConvergenceWarning)
            return run_soileh(dict(params, strict=False), response, verbose, check_response)

    # read the star and the regolith optics onto the wavelength grid [um]
    lam, dlam, lam_edges = grids.make_wavelength_grid(params)
    F_star = read.read_stellar_flux(params["stellar_file"], lam_edges, params["stellar_flux_scale"])
    omega_star, delta_star = read.read_regolith_optics(params["optics_file"], lam)

    # build what all disk points share: the column response, the facets and the corrections to the reflected light
    if response is None:
        response = column.build_regolith_response(params, lam, dlam, omega_star, delta_star)
    elif check_response:
        column.check_response(response, params, lam, omega_star, delta_star)
    system = observables.calculate_system(params, F_star, dlam)
    alpha, theta_star = scattering.calculate_eclipse_geometry(params)
    backscatter, backscatter_zero_phase = scattering.build_backscatter_for_run(params, lam, omega_star, delta_star, alpha, theta_star)
    disk_sources = stellar_disk.make_disk_sources(theta_star, params["ld_u"]) if params["soft_shadows"] else None
    facet_grid = facets.FacetGrid(params["rms"], params["n_theta"], params["n_phi"], lit_sky_fractions=params["lit_sky_fractions"],
                                  disk_sources=disk_sources)

    # what a column sends along the exit nodes per unit source, for an observer away from the star or under a stellar disk
    exit_response = None
    if params["soft_shadows"] or params["phase_curve_angles"] is not None:
        exit_response = response.calculate_exit_response(phase_curve.make_exit_nodes())

    def solve_regolith(mu0):
        """ solves a disk point of regolith with stellar zenith cosine mu0 """
        return disk_point.solve_disk_point(response, facet_grid, mu0, system["S"], system["F_int"], params["rerad"],
                                           backscatter, params["return_albedos"], backscatter_zero_phase,
                                           params["return_contributions"], exit_response)

    # solve the disk points in parallel threads (NumPy releases the GIL), then replace those above the solidus by melt
    mu, mu_weight = grids.make_gauss_nodes(params["n_mu"])
    n_threads = params["n_threads"] or min(params["n_mu"], os.cpu_count())
    with ThreadPoolExecutor(n_threads) as threads:
        disk_points = list(threads.map(solve_regolith, mu))
        melt = None
        if params["melt_T"] is not None:
            mu, mu_weight, disk_points, melt = melting.apply_melt(params, response, mu, mu_weight, disk_points, solve_regolith,
                                                                  system["S"], system["F_int"], threads.map)

        # the same disk points seen from each phase angle of a phase curve
        observed_phases = None
        if params["phase_curve_angles"] is not None:
            observed_phases = phase_curve.calculate_phase_curve(params, response, exit_response, facet_grid, mu, mu_weight,
                                                                disk_points, melt, system, F_star, backscatter, theta_star,
                                                                solve_regolith, threads.map)

    # sum over the disk
    F_thermal, F_reflected, A_g_glint = observables.calculate_planet_flux(mu, mu_weight, disk_points, melt, alpha, system["S"])
    F_planet = F_thermal + F_reflected

    # collect the results
    depth, depth_thermal, depth_reflected = [observables.calculate_eclipse_depth(F, F_star, system["radius_ratio_squared"])
                                             for F in (F_planet, F_thermal, F_reflected)]
    out = dict(lam=lam, dlam=dlam, depth=depth, depth_thermal=depth_thermal, depth_reflected=depth_reflected, Fp=F_planet,
               Tb=planck.calculate_brightness_temperature(lam, F_planet / np.pi),
               Tb_thermal=planck.calculate_brightness_temperature(lam, F_thermal / np.pi),
               beaming_thermal=np.sum(F_thermal * dlam) / (2.0 / 3.0 * system["S_bol"] + system["F_int"]),
               Fstar=F_star, ssa=omega_star, delta=delta_star, T_max=system["T_max"], S_bol=system["S_bol"], F_int=system["F_int"],
               beaming=np.sum(F_planet * dlam) / (2.0 / 3.0 * system["S_bol"] + system["F_int"]),
               energy_ratio=np.array([point["energy_ratio"] for point in disk_points]),
               mu=mu, wmu=mu_weight, disk_points=disk_points, z=response.z_lay, facet_grid=facet_grid, response=response,
               alpha=alpha, theta_star=theta_star, backscatter=backscatter, melt=melt, phase_curve=observed_phases)
    out["contributions"] = None
    if params["return_contributions"]:
        out["contributions"] = contribution.calculate_disk_contributions(mu, mu_weight, disk_points, response.z_int, F_thermal)
    if params["return_albedos"]:
        out.update(observables.calculate_albedos(mu, mu_weight, disk_points, F_reflected, A_g_glint, system, dlam))

    # report
    if verbose:
        write.print_summary(params, out)
    if params["out_prefix"]:
        write.write_outputs(params, out)

    return out
