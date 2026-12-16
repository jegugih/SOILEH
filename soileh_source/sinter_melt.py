"""
replaces the disk points where the regolith is too hot to stay as it is: above sinter_T its grains weld into rock, and
above the solidus melt_T it becomes melt or glass; each covers a cap around the substellar point
the rock is a regolith of its own optics, conductivity and roughness; the melt is a flat, opaque, isothermal dielectric
with refractive index n; mu0: cosine of the stellar zenith angle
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

# search for the edge of a cap
N_EDGE_MAX = 8                  # extra regolith solves
EDGE_T_TOLERANCE = 0.05         # in K
MU0_TERMINATOR = 1e-3           # mu0 that stands for the terminator
N_LIQUID_BISECTIONS = 60


# ---------------------------------------------------------------- melt surface
def calculate_fresnel_reflectance(mu, n):
    """ returns the unpolarized Fresnel reflectance of a smooth dielectric at incidence cosine mu """

    mu = np.clip(np.asarray(mu, dtype=float), 0.0, 1.0)

    # n = 1 is no interface, and the formulas below give 0 / 0 at grazing incidence
    if n == 1:
        return np.zeros(mu.shape)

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


# ---------------------------------------------------------------- extent of a cap
def calculate_mean_profile(point):
    """ returns T(z) [K] of a disk point, averaged over the visible area of its facets """

    return point["T"] @ point["visible_weight"]


def pick_tested_temperature(profile, test):
    """ returns the temperature of a profile that a test looks at: the hottest layer ("column") or the top one ("surface") """

    return profile.max() if test == "column" else profile[0]


def find_crossing(mu0, T, T_threshold, mu_start=0.0):
    """
    finds the mu0 above which T > T_threshold, with T^4 linear between the nodes; 1 if nowhere, mu_start, where the
    nodes begin, if everywhere
    """

    hot = T > T_threshold
    if not hot.any():
        return 1.0
    if hot.all():
        return mu_start

    # everything above the last cold node is hot
    i = np.flatnonzero(~hot).max()
    if i == mu0.size - 1:
        return 1.0

    return float(mu0[i] + (mu0[i + 1] - mu0[i]) * (T_threshold**4 - T[i]**4) / (T[i + 1]**4 - T[i]**4))


def find_hot_edge(mu0, T_tested, T_threshold, solve_tested_temperature, mu_start=0.0):
    """
    finds the edge of the cap around the substellar point where the tested temperature exceeds a threshold, by regula
    falsi on extra solves of the surface; solve_tested_temperature(mu0) [K]; mu_start: where the surface begins
    """

    mu_edge = find_crossing(mu0, T_tested, T_threshold, mu_start)

    # hot at some nodes: refine the edge between the two nodes around it
    if mu_start < mu_edge < 1.0:
        i = np.flatnonzero(T_tested <= T_threshold).max()
        lower, upper, T_lower, T_upper = mu0[i], mu0[i + 1], T_tested[i], T_tested[i + 1]
        for _ in range(N_EDGE_MAX):
            T_edge = solve_tested_temperature(mu_edge)
            if abs(T_edge - T_threshold) < EDGE_T_TOLERANCE:
                break
            if T_edge < T_threshold:
                lower, T_lower = mu_edge, T_edge
            else:
                upper, T_upper = mu_edge, T_edge
            mu_edge = lower + (upper - lower) * (T_threshold**4 - T_lower**4) / (T_upper**4 - T_lower**4)

    # hot at every node: check whether the cold end of the surface is, too
    elif mu_edge == mu_start:
        mu_cold = max(mu_start, MU0_TERMINATOR)
        T_cold = solve_tested_temperature(mu_cold)
        if T_cold <= T_threshold:
            mu_edge = find_crossing(np.r_[mu_cold, mu0], np.r_[T_cold, T_tested], T_threshold, mu_start)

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


def make_zone_nodes(edges, n_mu):
    """
    returns disk nodes and weights with n_mu Gauss nodes in each zone between edges, the mu0 that bound the zones, and the
    zone of each node; a zone without width has no nodes
    """

    node, weight = grids.make_gauss_nodes(n_mu)
    zones = [zone for zone in range(len(edges) - 1) if edges[zone + 1] > edges[zone]]

    return (np.concatenate([edges[zone] + (edges[zone + 1] - edges[zone]) * node for zone in zones]),
            np.concatenate([(edges[zone + 1] - edges[zone]) * weight for zone in zones]), np.repeat(zones, n_mu))


def examine_surface(mu, points, solve_surface, T_threshold, test, name):
    """
    looks for the cap where a surface exceeds a threshold, and returns what the diagnostics keep of it, as a dict: the
    mu0 tested, the nodes and the substellar point, the top and the hottest temperature of the facet-mean profile at
    each, and solve_tested_temperature(mu0) for more
    solve_surface(mu0, observed=False): solves a disk point of the surface for its temperatures alone
    test: "column" or "surface"; name: of the threshold, to warn
    """

    mu_tested = np.r_[mu, 1.0]
    profiles = [calculate_mean_profile(point) for point in list(points) + [solve_surface(1.0, observed=False)]]
    T_surface = np.array([profile[0] for profile in profiles])
    T_hottest = np.array([profile.max() for profile in profiles])
    T_tested = T_hottest if test == "column" else T_surface

    hot = T_tested > T_threshold
    if hot.any() and not hot[np.flatnonzero(hot).min():].all():
        warnings.warn(f"{name}: the regolith exceeds {name}_T = {T_threshold:g} K in more than one band of mu0; "
                      f"only the cap around the substellar point {'melts' if name == 'melt' else 'sinters'}")

    def solve_tested_temperature(mu0):
        """ returns the temperature that the test looks at, for a fresh solve of the surface at mu0 """
        return pick_tested_temperature(calculate_mean_profile(solve_surface(mu0, observed=False)), test)

    return dict(mu=mu_tested, T_surface=T_surface, T_hottest=T_hottest, T_tested=T_tested,
                solve_tested_temperature=solve_tested_temperature)


# ---------------------------------------------------------------- the disk with its caps
def replace_hot_surface(params, response, mu, mu_weight, disk_points, solve_regolith, solve_sintered=None, *, S, F_int,
                        map_points=map):
    """
    replaces the caps around the substellar point where the regolith is too hot: sintered rock where the loose regolith
    exceeds sinter_T, and melt where the surface there, rock or regolith, exceeds melt_T
    solve_regolith(mu0, observed=True), solve_sintered(mu0, observed=True): solve a disk point of the loose regolith and of
    the rock; observed=False leaves out what the observers need, for the points that only their temperatures are wanted of
    returns the new nodes, weights and disk points, and the diagnostics of the sintering and of the melt (None if off)
    map_points: applies a function to several mu0 in order, e.g. the map of a thread pool
    """

    n_mu = mu.size
    gauss_node, _ = grids.make_gauss_nodes(n_mu)
    sinter, melt, mu_sinter, mu_melt = None, None, 1.0, 1.0

    # sintering: tested on the loose regolith, which once welded stays so
    if params["sinter_T"] is not None:
        tested = examine_surface(mu, disk_points, solve_regolith, params["sinter_T"], params["sinter_test"], "sinter")
        mu_sinter = find_hot_edge(tested["mu"], tested["T_tested"], params["sinter_T"], tested["solve_tested_temperature"])
        sinter = dict(T_sinter=params["sinter_T"], test=params["sinter_test"], mu=tested["mu"], mu_edge=mu_sinter,
                      T_regolith_surface=tested["T_surface"], T_regolith_max=tested["T_hottest"])
    has_rock = mu_sinter < 1.0

    # melt: tested on the surface as it is under the star, rock if any of it sintered
    rock_points = None
    if params["melt_T"] is not None:
        T_solidus, n, test = params["melt_T"], params["melt_n"], params["melt_test"]

        # the loose regolith melts before it sinters if a deeper layer is past the solidus where its top is about to weld;
        # the other pairs of tests can't do that, since sinter_T < melt_T
        melts_loose = False
        if has_rock and mu_sinter > 0.0 and params["sinter_test"] == "surface" and test == "column":
            profile = calculate_mean_profile(solve_regolith(mu_sinter, observed=False))
            melts_loose = bool(pick_tested_temperature(profile, test) > T_solidus)

        # the rock on its own nodes, or the loose regolith on the nodes of the disk
        tested_rock = has_rock and not melts_loose
        if tested_rock:
            rock_mu = mu_sinter + (1.0 - mu_sinter) * gauss_node
            rock_points = list(map_points(solve_sintered, rock_mu))
            tested = examine_surface(rock_mu, rock_points, solve_sintered, T_solidus, test, "melt")
        else:
            tested = examine_surface(mu, disk_points, solve_regolith, T_solidus, test, "melt")
        mu_start = mu_sinter if tested_rock else 0.0
        mu_edge = find_hot_edge(tested["mu"], tested["T_tested"], T_solidus, tested["solve_tested_temperature"], mu_start)
        if bool(params["melt_replace"]) and mu_edge < 1.0:
            mu_melt = mu_edge

    # put the regolith, the rock and the melt on their own nodes
    REGOLITH, ROCK, MELT = 0, 1, 2
    is_replaced = mu_melt < 1.0
    zone = np.full(n_mu, REGOLITH)
    if has_rock or is_replaced:
        mu, mu_weight, zone = make_zone_nodes([0.0, min(mu_sinter, mu_melt), mu_melt, 1.0], n_mu)
        regolith_points = map_points(solve_regolith, mu[zone == REGOLITH])

        # the rock tested for melt is on the nodes of its zone already, unless melt has taken part of it
        if rock_points is None or is_replaced:
            rock_points = list(map_points(solve_sintered, mu[zone == ROCK]))
        rock_points = iter(rock_points)
        disk_points = [solve_melt_point(response, mu0, S, F_int, params["melt_n"], return_albedos=params["return_albedos"])
                       if kind == MELT else next(rock_points) if kind == ROCK else next(regolith_points)
                       for mu0, kind in zip(mu, zone)]

    # shares of the dayside, per horizontal area
    if sinter is not None:
        sinter.update(sintered=zone == ROCK, f_above=1.0 - mu_sinter, f_sintered=max(mu_melt - mu_sinter, 0.0))
    if params["melt_T"] is not None:

        def calculate_temperature(mu0):
            """ returns the temperature of melt at mu0 """
            return calculate_melt_temperature(response.lam, response.dlam, mu0, S, F_int, n)

        # the share above the solidus by each test: from the edge found for the test in use, and for the other from the
        # temperatures at the nodes, an estimate
        f_above = dict(surface=1.0 - find_crossing(tested["mu"], tested["T_surface"], T_solidus, mu_start),
                       column=1.0 - find_crossing(tested["mu"], tested["T_hottest"], T_solidus, mu_start))
        f_above[test] = 1.0 - mu_edge

        replaced = zone == MELT
        mu_liquid = find_liquid_edge(mu_edge, T_solidus, calculate_temperature) if is_replaced else 1.0
        melt = dict(T_solidus=T_solidus, n=n, test=test, tested_rock=tested_rock, mu=tested["mu"],
                    T_regolith_surface=tested["T_surface"], T_regolith_max=tested["T_hottest"],
                    f_surface=f_above["surface"], f_column=f_above["column"],
                    mu_edge=mu_edge, replaced=replaced, liquid=replaced & (mu >= mu_liquid),
                    T_melt=np.array([point["T"][0, 0] if melted else np.nan for point, melted in zip(disk_points, replaced)]),
                    f_replaced=1.0 - mu_edge if is_replaced else 0.0, f_liquid=1.0 - mu_liquid if is_replaced else 0.0)

    return mu, mu_weight, disk_points, sinter, melt
