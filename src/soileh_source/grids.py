""" wavelength grid and quadrature nodes """

from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss

SMALLEST_PANEL = 1e-7           # first panel next to an endpoint, as a fraction of the interval


def make_wavelength_grid(params):
    """ returns the centers, widths and edges [um] of the log-spaced wavelength bins """

    lam_edges = np.geomspace(params["lam_min"], params["lam_max"], params["n_lam"] + 1)

    return np.sqrt(lam_edges[:-1] * lam_edges[1:]), np.diff(lam_edges), lam_edges


@lru_cache(maxsize=None)
def make_gauss_nodes(n_nodes):
    """ returns Gauss-Legendre nodes and weights on [0, 1]; they are kept for the next call, so read-only """

    x, weight = leggauss(n_nodes)
    node, weight = 0.5 * (x + 1), 0.5 * weight
    node.setflags(write=False)
    weight.setflags(write=False)

    return node, weight


def make_panel_edges(lower, upper, n_end):
    """ returns breakpoints on [lower, upper] that cluster geometrically toward both ends """

    steps = np.geomspace(SMALLEST_PANEL, 0.5, n_end)

    return lower + (upper - lower) * np.unique(np.r_[0.0, steps, 1.0 - steps, 1.0])


def make_panel_nodes(panel_edges, n_nodes):
    """ returns Gauss-Legendre nodes and weights for the integral over all panels, n_nodes in each """

    x, weight = make_gauss_nodes(n_nodes)
    lower, upper = panel_edges[:-1, None], panel_edges[1:, None]

    return ((upper - lower) * x + lower).ravel(), ((upper - lower) * weight).ravel()
