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
from soileh_source import melting
from soileh_source import stellar_disk
from soileh_source.parameters import Lighting

N_TWILIGHT_RINGS = 4            # Gauss rings in mu0 across the twilight zone of a stellar disk


@dataclass
class DiskSolution:
    """
    the disk points solved for one lighting, as the eclipse spectrum or the phase curve looks at them
    mu, mu_weight: Gauss nodes in mu0 on the day side and their weights; points: the solved point at each (regolith or melt)
    melt: the diagnostics of the melt step, None without one; solve_regolith(mu0): solves one more point of regolith
    twilight_mu, twilight_weight, twilight_points: the rings past the terminator that a stellar disk still lights
    """

    lighting: Lighting
    facet_grid: facets.FacetGrid
    solve_regolith: Callable
    mu: np.ndarray
    mu_weight: np.ndarray
    points: list
    melt: Optional[dict] = None
    twilight_mu: np.ndarray = field(default_factory=lambda: np.zeros(0))
    twilight_weight: np.ndarray = field(default_factory=lambda: np.zeros(0))
    twilight_points: list = field(default_factory=list)


def solve_disk(params, response, exit_response, system, backscatter, backscatter_zero_phase, theta_star, lighting,
               map_points=map, seen_at_eclipse=True, phases=None):
    """
    solves the disk points for one Lighting, then replaces those above the solidus by melt; returns a DiskSolution
    exit_response: response.calculate_exit_response(observer.make_exit_nodes()), needed under a stellar disk and for phases
    theta_star: angular radius of the star [rad]; map_points: applies a function to several mu0, e.g. the map of a thread pool
    seen_at_eclipse: False leaves out what only the eclipse spectrum needs, the intensities at zero phase and the contributions
    phases: the phase angles of a phase curve that looks at these points (phase_curve.prepare_phases)
    """

    disk_sources = stellar_disk.make_disk_sources(theta_star, params["ld_u"]) if lighting.soft_shadows else None
    facet_grid = facets.FacetGrid(params["rms"], params["n_theta"], params["n_phi"], lit_sky_fractions=lighting.lit_sky_fractions,
                                  disk_sources=disk_sources)

    def solve_regolith(mu0):
        """ solves a disk point of regolith with stellar zenith cosine mu0 """
        return disk_point.solve_disk_point(response, facet_grid, mu0, system["S"], system["F_int"], params["rerad"],
                                           backscatter, params["return_albedos"], backscatter_zero_phase,
                                           params["return_contributions"] and seen_at_eclipse, exit_response, seen_at_eclipse,
                                           phases)

    mu, mu_weight = grids.make_gauss_nodes(params["n_mu"])
    points = list(map_points(solve_regolith, mu))
    melt = None
    if params["melt_T"] is not None:
        mu, mu_weight, points, melt = melting.apply_melt(params, response, mu, mu_weight, points, solve_regolith,
                                                         system["S"], system["F_int"], map_points)
    solution = DiskSolution(lighting, facet_grid, solve_regolith, mu, mu_weight, points, melt)

    # the twilight under a stellar disk: rings past the terminator where part of the disk is up
    if disk_sources is not None:
        node, node_weight = grids.make_gauss_nodes(N_TWILIGHT_RINGS)
        night_edge = np.sin(theta_star)
        solution.twilight_mu, solution.twilight_weight = -night_edge * node, night_edge * node_weight
        solution.twilight_points = list(map_points(solve_regolith, solution.twilight_mu))

    return solution
