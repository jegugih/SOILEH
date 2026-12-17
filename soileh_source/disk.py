"""
solves the disk points of the planet for one choice of lighting, and keeps them with what they share
mu0: cosine of the stellar zenith angle at a disk point, of the disk's center under a stellar disk
"""

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from soileh_source import disk_point
from soileh_source import facets
from soileh_source import grids
from soileh_source import lateral
from soileh_source import sinter_melt
from soileh_source import stellar_disk
from soileh_source.parameters import Lighting

N_TWILIGHT_RINGS = 4            # Gauss rings in mu0 across the twilight zone of a stellar disk


@dataclass
class RegolithSurface:
    """
    a regolith as the disk points are solved with it
        response            its column response (column.RegolithResponse)
        exit_response       response.calculate_exit_response(observer.make_exit_nodes()), needed under a stellar disk
                            and for a phase curve; None if nobody looks through the exit nodes
        backscatter, backscatter_zero_phase     its corrections to the reflected light (scattering.build_backscatter_for_run)
        rms                 its roughness: one-directional RMS slope [deg]
        roughness_length    distance between the crests of the roughness [m]; None: no heat moves between facets
        phases              the phase angles of a phase curve with its scattering at each (phase_curve.prepare_phases);
                            None without a phase curve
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
    map_points: applies a function to several mu0, e.g. the map of a thread pool
    twilight_mu, twilight_weight, twilight_points: the rings past the terminator that a stellar disk still lights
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


def solve_disk(params, regolith, system, lighting, *, theta_star, sintered=None, seen_at_eclipse=True, seen_at_phases=False,
               map_points=map):
    """
    solves the disk points for one Lighting, then replaces those too hot to stay regolith by sintered rock and by melt;
    returns a DiskSolution
    regolith, sintered: the loose regolith and the rock it sinters into (RegolithSurface); sintered is None without sinter_T
    system: the starlight and the internal heat (observables.PlanetSystem); theta_star: angular radius of the star [rad]
    seen_at_eclipse: False leaves out what only the eclipse spectrum needs, the intensities at zero phase and the contributions
    seen_at_phases: True keeps what each point sends toward the phase angles of a phase curve, with its surface's phases
    map_points: applies a function to several mu0, e.g. the map of a thread pool
    """

    disk_sources = stellar_disk.make_disk_sources(theta_star, params["ld_u"]) if lighting.soft_shadows else None

    def build_solver(surface):
        """ returns the facets of a surface and solve(mu0), which solves one of its disk points """
        facet_grid = facets.FacetGrid(surface.rms, n_theta=params["n_theta"], n_phi=params["n_phi"],
                                      lit_sky_fractions=lighting.lit_sky_fractions, disk_sources=disk_sources)
        lateral_conductance = lateral.calculate_lateral_conductance(surface.response.z_int, surface.response.k_cond,
                                                                    surface.roughness_length if surface.rms > 0 else None)

        def solve(mu0, observed=True):
            """
            solves a disk point of the surface with stellar zenith cosine mu0; observed=False leaves out what the
            observers need, for a point that only its temperatures are wanted of
            """
            return disk_point.solve_disk_point(
                surface.response, facet_grid, mu0, system.S, F_int=system.F_int, rerad=params["rerad"],
                lateral_conductance=lateral_conductance,
                backscatter=surface.backscatter, backscatter_zero_phase=surface.backscatter_zero_phase,
                exit_response=surface.exit_response, phases=surface.phases if seen_at_phases and observed else None,
                return_intensity=seen_at_eclipse and observed,
                return_albedos=observed,
                return_contributions=params["return_contributions"] and seen_at_eclipse and observed)

        return facet_grid, solve

    facet_grid, solve_regolith = build_solver(regolith)

    # a point of rock keeps its own depths and facets, which are not the regolith's
    solve_sintered = None
    if sintered is not None:
        rock_facet_grid, solve_rock = build_solver(sintered)

        def solve_sintered(mu0, observed=True):
            """ solves a disk point of sintered rock with stellar zenith cosine mu0; observed: as for the regolith """
            return dict(solve_rock(mu0, observed), sintered=True, z=sintered.response.z_lay, facet_grid=rock_facet_grid)

    mu, mu_weight = grids.make_gauss_nodes(params["n_mu"])
    points = list(map_points(solve_regolith, mu))
    sinter, melt, mu_edges = None, None, np.array([0.0, 1.0])
    if params["sinter_T"] is not None or params["melt_T"] is not None:
        mu, mu_weight, mu_edges, points, sinter, melt = sinter_melt.replace_hot_surface(
            params, regolith.response, mu, mu_weight, points, solve_regolith, solve_sintered, S=system.S, F_int=system.F_int,
            map_points=map_points)
    solution = DiskSolution(lighting=lighting, facet_grid=facet_grid, solve_regolith=solve_regolith, mu=mu, mu_weight=mu_weight,
                            points=points, mu_edges=mu_edges, sinter=sinter, melt=melt, map_points=map_points)

    # the surface next to the terminator, which a thin crescent is made of
    if not (melt is not None and melt["replaced"][0]):
        solution.solve_terminator = solve_sintered if sinter is not None and sinter["sintered"][0] else solve_regolith

    # the twilight under a stellar disk: rings past the terminator where part of the disk is up
    if disk_sources is not None:
        node, node_weight = grids.make_gauss_nodes(N_TWILIGHT_RINGS)
        night_edge = np.sin(theta_star)
        solution.twilight_mu, solution.twilight_weight = -night_edge * node, night_edge * node_weight
        solution.twilight_points = list(map_points(solve_regolith, solution.twilight_mu))

    return solution
