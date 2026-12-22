"""
solves the disk points of the planet for one choice of lighting, and keeps them with what they share
mu0: cosine of the stellar zenith angle at a disk point, of the disk's center under a stellar disk
"""

import ctypes
import ctypes.util
import sys
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from soileh_source import disk_point
from soileh_source import facets
from soileh_source import grids
from soileh_source import lateral
from soileh_source import phase_curve
from soileh_source import sinter_melt
from soileh_source import stellar_disk
from soileh_source.parameters import Lighting

N_TWILIGHT_RINGS = 4            # Gauss rings in mu0 across the twilight zone of a stellar disk


def load_memory_release():
    """
    returns a function that hands the memory that the C allocator keeps after arrays are freed back to the system, or
    None where there is none: macOS keeps it (4.7 of 5.7 GB in a run of 1,600 wavelengths on one thread), Linux's glibc in part
    """

    try:
        if sys.platform == "darwin":
            release = ctypes.CDLL("/usr/lib/libSystem.B.dylib").malloc_zone_pressure_relief
            release.argtypes, release.restype = [ctypes.c_void_p, ctypes.c_size_t], ctypes.c_size_t
            return lambda: release(None, 0)
        if sys.platform.startswith("linux"):
            trim = ctypes.CDLL(ctypes.util.find_library("c")).malloc_trim
            trim.argtypes, trim.restype = [ctypes.c_size_t], ctypes.c_int
            return lambda: trim(0)
    except (OSError, AttributeError, TypeError):
        pass

    return None


RELEASE_MEMORY = load_memory_release()


def release_memory():
    """ hands freed memory back to the system, where the allocator keeps it (load_memory_release) """

    if RELEASE_MEMORY is not None:
        RELEASE_MEMORY()


@dataclass
class RegolithSurface:
    """
    a regolith as the disk points are solved with it
        response            its column response (column.RegolithResponse)
        exit_response       response.calculate_exit_response(observer.make_exit_nodes()), which every observer looks through
        backscatter, backscatter_zero_phase     its corrections to the reflected light (scattering.build_backscatter_for_run)
        rms                 its roughness: one-directional RMS slope [deg]
        roughness_length    distance between the crests of the roughness [m]; None: no heat moves between facets
        phases              the phase angles that it is seen at, with its scattering at each (phase_curve.prepare_phases)
    """

    response: object
    exit_response: Optional[object]
    backscatter: Optional[dict]
    backscatter_zero_phase: Optional[dict]
    rms: float
    roughness_length: Optional[float] = None
    phases: Optional[object] = None


@dataclass
class DiskSolution:
    """
    the disk points solved for one lighting, as the eclipse spectrum or the phase curve looks at them
    lighting, facet_grid: the parameters.Lighting and the facets.FacetGrid of the loose regolith
    mu, mu_weight: Gauss nodes in mu0 on the day side and their weights; points: the solved point at each (regolith,
    sintered rock or melt); mu_edges: the mu0 that bound the zones of regolith, rock and melt, each with its own nodes
    sinter, melt: the diagnostics of the sintering and of the melt (sinter_melt.replace_hot_surface), None without one
    solve_regolith(mu0, observed=True): solves one more point of loose regolith; observed=False for its temperatures alone
    solve_terminator(mu0): solves one more point of the surface that reaches the terminator, regolith or rock; None if it is melt
    map_points: applies a function to several mu0, e.g. the map of a thread pool; progress: the write.Progress of the run, or None
    twilight_mu, twilight_weight, twilight_points: the rings past the terminator that a stellar disk still lights
    solve_past_terminator(mu0): solves a point past the terminator, of the surface that the caps leave there
    (sinter_melt.solve_past_terminator), for the twilight and the night side; a point of melt has melt = True
    solve_rock(mu0), solve_melt(mu0): solve one more point of rock or of melt, as the rings at the horizon need (None
    without sintering for solve_rock)
    rock: the RegolithSurface of the sintered rock, None without sinter_T
    """

    lighting: Lighting
    facet_grid: facets.FacetGrid
    solve_regolith: Callable
    mu: np.ndarray
    mu_weight: np.ndarray
    points: list
    mu_edges: np.ndarray = field(default_factory=lambda: np.array([0.0, 1.0]))
    sinter: Optional[dict] = None
    melt: Optional[dict] = None
    twilight_mu: np.ndarray = field(default_factory=lambda: np.zeros(0))
    twilight_weight: np.ndarray = field(default_factory=lambda: np.zeros(0))
    twilight_points: list = field(default_factory=list)
    solve_terminator: Optional[Callable] = None
    map_points: Callable = map
    progress: Optional[object] = None
    solve_past_terminator: Optional[Callable] = None
    rock: Optional[RegolithSurface] = None
    solve_rock: Optional[Callable] = None
    solve_melt: Optional[Callable] = None


def solve_disk(params, regolith, system, lighting, *, theta_star, sintered=None, seen_at_eclipse=True, seen_at_phases=False,
               map_points=map, progress=None):
    """
    solves the disk points for one Lighting, then replaces those too hot to stay regolith by sintered rock and by melt;
    returns a DiskSolution
    regolith, sintered: the loose regolith and the rock it sinters into (RegolithSurface); sintered is None without sinter_T
    system: the starlight and the internal heat (observables.PlanetSystem); theta_star: angular radius of the star [rad]
    seen_at_eclipse: False leaves out what comes with the eclipse spectrum only, the geometric albedo and the contributions
    seen_at_phases: True keeps what each point sends toward the phase angles of its surface's phases
    map_points: applies a function to several mu0, e.g. the map of a thread pool
    progress: a write.Progress that counts the points as they are solved; None counts nothing
    """

    disk_sources = stellar_disk.make_disk_sources(theta_star, params["ld_u"]) if lighting.soft_shadows else None

    def build_solver(surface):
        """ returns the facets of a surface and solve(mu0), which solves one of its disk points """
        facet_grid = facets.FacetGrid(surface.rms, n_theta=params["n_theta"], n_phi=params["n_phi"],
                                      lit_sky_fractions=lighting.lit_sky_fractions, disk_sources=disk_sources)
        lateral_conductance = lateral.calculate_lateral_conductance(surface.response.z_int, surface.response.k_cond,
                                                                    surface.roughness_length if surface.rms > 0 else None)

        # with one extinction length at every wavelength, what the starlight does in a column, once for all points
        uniform_beam = surface.response.build_uniform_beam(system.S) if surface.response.uniform_depths else None

        def solve(mu0, observed=True, phase_index=None):
            """
            solves a disk point of the surface with stellar zenith cosine mu0; observed=False leaves out what the
            observers need, for a point that only its temperatures are wanted of; phase_index: the one phase angle
            that the point is seen from, as a ring at the horizon is (phase_curve.pick_phase_geometry), which then
            keeps only its flux toward that angle, and its contributions if that is the eclipse's
            """
            phases = surface.phases if seen_at_phases and observed else None
            ring_only = phase_index is not None
            if progress is not None:
                progress.start_point()
            if phases is not None and ring_only:
                phases = phase_curve.pick_phase_geometry(phases, phase_index)
            point = disk_point.solve_disk_point(
                surface.response, facet_grid, mu0, system.S, F_int=system.F_int, rerad=params["rerad"],
                lateral_conductance=lateral_conductance,
                backscatter=surface.backscatter, backscatter_zero_phase=surface.backscatter_zero_phase,
                exit_response=surface.exit_response, phases=phases,
                return_intensity=seen_at_eclipse and observed and not ring_only,
                return_albedos=observed and not ring_only,
                return_contributions=(params["return_contributions"] and seen_at_eclipse and observed
                                      and (not ring_only or phase_index == 0)),
                uniform_beam=uniform_beam)

            # the arrays of the solve are gone: without this, the memory that they took stays with the process
            release_memory()
            if progress is not None:
                progress.finish_point()
            return point

        return facet_grid, solve

    facet_grid, solve_regolith = build_solver(regolith)

    # a point of rock keeps its own depths and facets, which are not the regolith's
    solve_sintered = None
    if sintered is not None:
        rock_facet_grid, solve_rock = build_solver(sintered)

        def solve_sintered(mu0, observed=True, phase_index=None):
            """ solves a disk point of sintered rock with stellar zenith cosine mu0; observed, phase_index: as for the regolith """
            return dict(solve_rock(mu0, observed, phase_index), sintered=True, z=sintered.response.z_lay, facet_grid=rock_facet_grid)

    # the points known from the start: the nodes of the day side, and the twilight rings under a stellar disk
    if progress is not None:
        progress.expect(params["n_mu"] + (N_TWILIGHT_RINGS if disk_sources is not None else 0))
    mu, mu_weight = grids.make_gauss_nodes(params["n_mu"])
    points = list(map_points(solve_regolith, mu))
    sinter, melt, mu_edges = None, None, np.array([0.0, 1.0])
    if params["sinter_T"] is not None or params["melt_T"] is not None:
        if progress is not None:
            progress.explain("hot cap")
        mu, mu_weight, mu_edges, points, sinter, melt = sinter_melt.replace_hot_surface(
            params, regolith.response, mu, mu_weight, points, solve_regolith, solve_sintered, S=system.S, F_int=system.F_int,
            sintered_response=None if sintered is None else sintered.response, map_points=map_points, disk_sources=disk_sources)
    solution = DiskSolution(lighting=lighting, facet_grid=facet_grid, solve_regolith=solve_regolith, mu=mu, mu_weight=mu_weight,
                            points=points, mu_edges=mu_edges, sinter=sinter, melt=melt, map_points=map_points, rock=sintered,
                            progress=progress)

    # the surface next to the terminator, which a thin crescent is made of
    if not (melt is not None and melt["replaced"][0]):
        solution.solve_terminator = solve_sintered if sinter is not None and sinter["sintered"][0] else solve_regolith

    # past the terminator: the regolith, or what a cap that reaches the terminator turns it into where it is hot enough
    alpha = regolith.phases.alpha if seen_at_phases and regolith.phases is not None else None

    def solve_melt(mu0, phase_index=None):
        """
        solves a point of melt, lit as the regolith is (by the stellar disk with soft_shadows, also past the terminator),
        as it sees the phases, or the one of phase_index
        """
        point = dict(sinter_melt.solve_melt_point(regolith.response, mu0, system.S, system.F_int, params["melt_n"], disk_sources),
                     melt=True)
        if alpha is not None:
            seen = alpha if phase_index is None else alpha[phase_index:phase_index + 1]
            point["ring_flux"] = (phase_curve.calculate_melt_ring_flux(point, mu0, seen, params["melt_n"], regolith.response.lam),
                                  np.zeros((seen.size, regolith.response.lam.size)))
        return point

    solution.solve_rock, solution.solve_melt = solve_sintered, solve_melt
    if sinter_melt.reaches_terminator(sinter) or sinter_melt.reaches_terminator(melt):
        layers = sinter_melt.find_tested_layers(regolith.response, system.S, system.F_int, warn=False)
        rock_layers = None if sintered is None else sinter_melt.find_tested_layers(sintered.response, system.S, system.F_int, warn=False)

        def solve_past_terminator(mu0):
            """ solves a point past the terminator, of the surface that the caps leave there """
            return sinter_melt.solve_past_terminator(params, mu0, sinter, melt, solve_regolith, solve_sintered, solve_melt,
                                                     layers=layers, rock_layers=rock_layers)

        solution.solve_past_terminator = solve_past_terminator
    else:
        solution.solve_past_terminator = solve_regolith

    # the twilight under a stellar disk: rings past the terminator where part of the disk is up
    if disk_sources is not None:
        node, node_weight = grids.make_gauss_nodes(N_TWILIGHT_RINGS)
        night_edge = np.sin(theta_star)
        solution.twilight_mu, solution.twilight_weight = -night_edge * node, night_edge * node_weight
        solution.twilight_points = list(map_points(solution.solve_past_terminator, solution.twilight_mu))

    return solution
