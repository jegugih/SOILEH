"""
replaces the disk points where the regolith exceeds the solidus by melt or glass (README.md, "Melt")
the melt is a flat, opaque, isothermal dielectric with refractive index n; mu0: cosine of the stellar zenith angle
"""

import warnings

import numpy as np

from soileh_source import grids
from soileh_source import phys_const as pc
from soileh_source import planck

N_HEMISPHERE = 400              # Gauss nodes of the hemispherical reflectance

# Newton iteration for the melt temperature
N_MELT_T_MAX = 50
MELT_T_TOLERANCE = 1e-10        # relative

# search for the edge of the melt cap
N_EDGE_MAX = 8                  # extra regolith solves
EDGE_T_TOLERANCE = 0.05         # in K
MU0_TERMINATOR = 1e-3           # mu0 that stands for the terminator
N_LIQUID_BISECTIONS = 60


# ---------------------------------------------------------------- melt surface
def calculate_fresnel_reflectance(mu, n):
    """ returns the unpolarized Fresnel reflectance of a smooth dielectric at incidence cosine mu """

    mu = np.clip(np.asarray(mu, dtype=float), 0.0, 1.0)
    mu_inside = np.sqrt(1.0 - (1.0 - mu**2) / n**2)

    R_perpendicular = ((mu - n * mu_inside) / (mu + n * mu_inside))**2
    R_parallel = ((n * mu - mu_inside) / (n * mu + mu_inside))**2

    return 0.5 * (R_perpendicular + R_parallel)


def calculate_hemispherical_reflectance(n):
    """ returns R_h = 2 int_0^1 R(mu) mu dmu, the reflectance for diffuse light; the hemispherical emissivity is 1 - R_h """

    mu, mu_weight = grids.make_gauss_nodes(N_HEMISPHERE)

    return float(2 * np.sum(mu_weight * calculate_fresnel_reflectance(mu, n) * mu))


def calculate_melt_temperature(lam, dlam, mu0, S, F_int, n):
    """
    returns the temperature [K] at which the melt emits what it absorbs, (1 - R(mu0)) mu0 int S dlam + F_int
    lam, dlam [um]; S: starlight at the planet [W m^-2 um^-1]; F_int: internal heat flux [W m^-2]
    """

    emissivity = 1.0 - calculate_hemispherical_reflectance(n)
    power_in = (1.0 - float(calculate_fresnel_reflectance(mu0, n))) * mu0 * np.sum(S * dlam) + F_int
    if power_in <= 0:
        return 0.0

    # Newton iteration with the emission summed over the wavelength grid
    T = (power_in / (emissivity * pc.SIGMA_SB))**0.25
    for _ in range(N_MELT_T_MAX):
        B, dB_dT = planck.calculate_planck_and_derivative(lam, np.array(T))
        step = (emissivity * np.pi * np.sum(B * dlam) - power_in) / (emissivity * np.pi * np.sum(dB_dT * dlam))
        T -= step
        if abs(step) < MELT_T_TOLERANCE * T:
            break

    return T


def solve_melt_point(response, mu0, S, F_int, n, *, return_albedos=False):
    """
    solves one disk point covered by melt, and returns the same dict as disk_point.solve_disk_point
    the specular reflection adds nothing to its diffuse intensity; observables.calculate_planet_flux adds the glint
    """

    lam, dlam = response.lam, response.dlam
    reflectance = float(calculate_fresnel_reflectance(mu0, n))
    emissivity = 1.0 - calculate_hemispherical_reflectance(n)
    T = calculate_melt_temperature(lam, dlam, mu0, S, F_int, n)
    B = planck.calculate_planck(lam, np.array(T))

    # energy budget
    starlight = mu0 * np.sum(S * dlam)
    energy_out = emissivity * np.pi * np.sum(B * dlam) + reflectance * starlight

    # a single horizontal, isothermal column that sees only the sky
    point = dict(cos_incidence=np.array([mu0]), area=np.ones(1), tilt_bin=np.zeros(1, dtype=int), visible_weight=np.ones(1),
                 smith_G=1.0, exchange_fraction=np.zeros(1), sky_fraction=np.ones(1), cos_theta=np.ones(1),
                 I_thermal=(1.0 - reflectance) * B, I_reflected=np.zeros(lam.size), T=np.full((response.n_layers, 1), T),
                 energy_ratio=energy_out / (starlight + F_int), bottom_leak=0.0, U_pool=np.zeros(lam.size),
                 n_pool_iterations=0, pool_change=0.0, newton_residual=0.0, absorbed_starlight=(1.0 - reflectance) * starlight)
    if return_albedos:
        point["F_reflected_to_sky"] = reflectance * mu0 * S
        point["I_reflected_zero_phase"] = np.zeros(lam.size)

    return point


# ---------------------------------------------------------------- extent of the melt
def calculate_mean_profile(point):
    """ returns T(z) [K] of a disk point, averaged over the visible area of its facets """

    return point["T"] @ point["visible_weight"]


def find_crossing(mu0, T, T_threshold):
    """ finds the mu0 above which T > T_threshold, with T^4 linear between the nodes; 1 if nowhere, 0 if everywhere """

    hot = T > T_threshold
    if not hot.any():
        return 1.0
    if hot.all():
        return 0.0

    # everything above the last cold node is hot
    i = np.flatnonzero(~hot).max()
    if i == mu0.size - 1:
        return 1.0

    return float(mu0[i] + (mu0[i + 1] - mu0[i]) * (T_threshold**4 - T[i]**4) / (T[i + 1]**4 - T[i]**4))


def find_melt_edge(mu0, T_tested, T_solidus, solve_tested_temperature):
    """
    finds the edge of the cap around the substellar point where the tested temperature exceeds the solidus, by regula
    falsi on extra regolith solves; solve_tested_temperature(mu0) [K]
    """

    mu_edge = find_crossing(mu0, T_tested, T_solidus)

    # hot at some nodes: refine the edge between the two nodes around it
    if 0.0 < mu_edge < 1.0:
        i = np.flatnonzero(T_tested <= T_solidus).max()
        lower, upper, T_lower, T_upper = mu0[i], mu0[i + 1], T_tested[i], T_tested[i + 1]
        for _ in range(N_EDGE_MAX):
            T_edge = solve_tested_temperature(mu_edge)
            if abs(T_edge - T_solidus) < EDGE_T_TOLERANCE:
                break
            if T_edge < T_solidus:
                lower, T_lower = mu_edge, T_edge
            else:
                upper, T_upper = mu_edge, T_edge
            mu_edge = lower + (upper - lower) * (T_solidus**4 - T_lower**4) / (T_upper**4 - T_lower**4)

    # hot at every node: check whether the terminator is cold
    elif mu_edge == 0.0:
        T_terminator = solve_tested_temperature(MU0_TERMINATOR)
        if T_terminator <= T_solidus:
            mu_edge = find_crossing(np.r_[MU0_TERMINATOR, mu0], np.r_[T_terminator, T_tested], T_solidus)

    return mu_edge


def find_liquid_edge(mu_edge, T_solidus, calculate_temperature):
    """ finds the mu0 above which the melt itself stays above the solidus, by bisection; calculate_temperature(mu0) [K] """

    if calculate_temperature(1.0) < T_solidus:
        return 1.0
    if calculate_temperature(mu_edge) >= T_solidus:
        return mu_edge

    lower, upper = mu_edge, 1.0
    for _ in range(N_LIQUID_BISECTIONS):
        middle = 0.5 * (lower + upper)
        if calculate_temperature(middle) < T_solidus:
            lower = middle
        else:
            upper = middle

    return upper


def make_split_nodes(mu_edge, n_mu):
    """ returns disk nodes and weights with n_mu Gauss nodes on each side of mu_edge, and which of them are melt """

    node, weight = grids.make_gauss_nodes(n_mu)
    mu_melt, weight_melt = mu_edge + (1.0 - mu_edge) * node, (1.0 - mu_edge) * weight
    if mu_edge == 0:
        return mu_melt, weight_melt, np.ones(n_mu, dtype=bool)

    return (np.r_[mu_edge * node, mu_melt], np.r_[mu_edge * weight, weight_melt],
            np.r_[np.zeros(n_mu, dtype=bool), np.ones(n_mu, dtype=bool)])


def apply_melt(params, response, mu, mu_weight, disk_points, solve_regolith, *, S, F_int, map_points=map):
    """
    replaces the cap around the substellar point where the regolith exceeds melt_T by melt
    solve_regolith(mu0): solves a disk point of regolith; returns the new nodes, weights and disk points, and the diagnostics
    map_points: applies solve_regolith to several mu0 in order, e.g. the map of a thread pool
    """

    T_solidus, n, test = params["melt_T"], params["melt_n"], params["melt_test"]
    if test not in ("column", "surface"):
        raise ValueError(f"melt_test must be 'column' or 'surface', not {test!r}")

    # temperatures of the regolith at the nodes and at the substellar point, which bounds the cap
    mu_tested = np.r_[mu, 1.0]
    profiles = [calculate_mean_profile(point) for point in disk_points + [solve_regolith(1.0)]]
    T_surface = np.array([profile[0] for profile in profiles])
    T_hottest = np.array([profile.max() for profile in profiles])
    T_tested = T_hottest if test == "column" else T_surface

    hot = T_tested > T_solidus
    if hot.any() and not hot[np.flatnonzero(hot).min():].all():
        warnings.warn(f"melt: the regolith exceeds melt_T = {T_solidus:g} K in more than one band of mu0; "
                      "only the cap around the substellar point melts")

    def solve_tested_temperature(mu0):
        """ returns the temperature that the melt test looks at, for a fresh regolith solve at mu0 """
        profile = calculate_mean_profile(solve_regolith(mu0))
        return profile.max() if test == "column" else profile[0]

    def calculate_temperature(mu0):
        """ returns the temperature of melt at mu0 """
        return calculate_melt_temperature(response.lam, response.dlam, mu0, S, F_int, n)

    mu_edge = find_melt_edge(mu_tested, T_tested, T_solidus, solve_tested_temperature)

    # put the regolith and the melt on their own nodes
    is_replaced = bool(params["melt_replace"]) and mu_edge < 1.0
    replaced = np.zeros(mu.size, dtype=bool)
    mu_liquid = 1.0
    if is_replaced:
        mu, mu_weight, replaced = make_split_nodes(mu_edge, mu.size)
        regolith_points = map_points(solve_regolith, mu[~replaced])
        disk_points = [solve_melt_point(response, mu0, S, F_int, n, return_albedos=params["return_albedos"]) if melted
                       else next(regolith_points)
                       for mu0, melted in zip(mu, replaced)]
        mu_liquid = find_liquid_edge(mu_edge, T_solidus, calculate_temperature)

    # shares of the dayside, per horizontal area
    melt = dict(T_solidus=T_solidus, n=n, test=test, mu=mu_tested, T_regolith_surface=T_surface, T_regolith_max=T_hottest,
                f_surface=1.0 - find_crossing(mu_tested, T_surface, T_solidus),
                f_column=1.0 - find_crossing(mu_tested, T_hottest, T_solidus),
                mu_edge=mu_edge, replaced=replaced, liquid=replaced & (mu >= mu_liquid),
                T_melt=np.array([point["T"][0, 0] if melted else np.nan for point, melted in zip(disk_points, replaced)]),
                f_replaced=1.0 - mu_edge if is_replaced else 0.0, f_liquid=1.0 - mu_liquid if is_replaced else 0.0)

    return mu, mu_weight, disk_points, melt
