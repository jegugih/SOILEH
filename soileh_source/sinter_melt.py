"""
replaces the disk points where the regolith is too hot to stay as it is: above sinter_T its grains weld into rock, and
above the solidus melt_T it becomes melt or glass; each covers a cap around the substellar point
the rock is a regolith of its own optics, conductivity and roughness; the melt is a flat, opaque, isothermal dielectric
with refractive index n; mu0: cosine of the stellar zenith angle
"""

import warnings

import numpy as np

from soileh_source import column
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

REGOLITH, ROCK, MELT = 0, 1, 2  # the zones of the disk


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
        if not np.isfinite(T) or abs(step) < MELT_T_TOLERANCE * T:
            break
    if not (np.isfinite(T) and abs(step) <= MELT_T_TOLERANCE * T):
        warnings.warn(f"melt temperature not converged at mu0 = {mu0:.4f}: T = {T:.6g} K after a last step of {step:.1e} K",
                      column.ConvergenceWarning)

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
                 n_pool_iterations=0, pool_change=0.0, newton_residual=0.0, absorbed_starlight=(1.0 - reflectance) * starlight,
                 area_ratio=1.0)
    if return_albedos:
        point["F_reflected_to_sky"] = reflectance * mu0 * S
        point["I_reflected_zero_phase"] = np.zeros(lam.size)

    return point


# ---------------------------------------------------------------- extent of a cap
def calculate_mean_profile(point, facet_mean="area"):
    """
    returns T(z) [K] of a disk point, averaged over its facets: "area", by their true area, with the shade that nothing
    heats, which has no columns, at 0 K; or "visible", by what the observer in line with the star sees of each, so that
    the facets that face the star count most
    """

    if facet_mean == "visible":
        return point["T"] @ point["visible_weight"]

    return point["T"] @ point["area"] / point["area_ratio"]


def calculate_hot_share(point, T_threshold, test):
    """ returns the share of a disk point's facet area whose own column exceeds a threshold, by the test """

    T_columns = point["T"].max(axis=0) if test == "column" else point["T"][0]

    return float(point["area"] @ (T_columns > T_threshold) / point["area_ratio"])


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


def refine_edge(lower, upper, T_lower, T_upper, T_threshold, solve_tested_temperature):
    """
    finds the mu0 at which the tested temperature is T_threshold, between a mu0 where it is colder (lower, T_lower) and one
    where it is hotter (upper, T_upper), by regula falsi in T^4 on extra solves of the surface; warns if it isn't found
    within EDGE_T_TOLERANCE after N_EDGE_MAX solves
    """

    mu_edge = lower + (upper - lower) * (T_threshold**4 - T_lower**4) / (T_upper**4 - T_lower**4)
    for _ in range(N_EDGE_MAX):
        T_edge = solve_tested_temperature(mu_edge)
        if abs(T_edge - T_threshold) < EDGE_T_TOLERANCE:
            break
        if T_edge < T_threshold:
            lower, T_lower = mu_edge, T_edge
        else:
            upper, T_upper = mu_edge, T_edge
        mu_edge = lower + (upper - lower) * (T_threshold**4 - T_lower**4) / (T_upper**4 - T_lower**4)
    else:
        warnings.warn(f"the edge of the cap above {T_threshold:g} K is not found to {EDGE_T_TOLERANCE} K after {N_EDGE_MAX} "
                      f"solves: mu0 = {mu_edge:.5f} lies between {lower:.5f} ({T_lower:.2f} K) and {upper:.5f} ({T_upper:.2f} K)",
                      column.ConvergenceWarning)

    return float(mu_edge)


def find_hot_edge(mu0, T_tested, T_threshold, solve_tested_temperature, mu_start=0.0):
    """
    finds the edge of the cap around the substellar point where the tested temperature exceeds a threshold, by extra
    solves of the surface (refine_edge); solve_tested_temperature(mu0) [K]; mu_start: where the surface begins
    """

    mu_edge = find_crossing(mu0, T_tested, T_threshold, mu_start)

    # hot at some nodes: the edge lies between the two nodes around it
    if mu_start < mu_edge < 1.0:
        i = np.flatnonzero(T_tested <= T_threshold).max()
        mu_edge = refine_edge(mu0[i], mu0[i + 1], T_tested[i], T_tested[i + 1], T_threshold, solve_tested_temperature)

    # hot at every node: if the cold end of the surface is not, the edge lies between that end and the first node
    elif mu_edge == mu_start:
        mu_cold = max(mu_start, MU0_TERMINATOR)
        T_cold = solve_tested_temperature(mu_cold)
        if T_cold <= T_threshold:
            mu_edge = refine_edge(mu_cold, mu0[0], T_cold, T_tested[0], T_threshold, solve_tested_temperature)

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


def examine_surface(mu, points, solve_surface, T_threshold, test, name, facet_mean="area"):
    """
    looks for the cap where a surface exceeds a threshold, and returns what the diagnostics keep of it, as a dict: the
    mu0 tested, the nodes and the substellar point, the top and the hottest temperature of the facet-mean profile at
    each, the share of the facet area there whose own column exceeds the threshold, and solve_tested_temperature(mu0)
    solve_surface(mu0, observed=False): solves a disk point of the surface for its temperatures alone
    test: "column" or "surface"; name: of the threshold, to warn; facet_mean: as calculate_mean_profile
    """

    mu_tested = np.r_[mu, 1.0]
    points = list(points) + [solve_surface(1.0, observed=False)]
    profiles = [calculate_mean_profile(point, facet_mean) for point in points]
    T_surface = np.array([profile[0] for profile in profiles])
    T_hottest = np.array([profile.max() for profile in profiles])
    T_tested = T_hottest if test == "column" else T_surface

    hot = T_tested > T_threshold
    if hot.any() and not hot[np.flatnonzero(hot).min():].all():
        warnings.warn(f"{name}: the regolith exceeds {name}_T = {T_threshold:g} K in more than one band of mu0; "
                      f"only the cap around the substellar point {'melts' if name == 'melt' else 'sinters'}")

    def solve_tested_temperature(mu0):
        """ returns the temperature that the test looks at, for a fresh solve of the surface at mu0 """
        return pick_tested_temperature(calculate_mean_profile(solve_surface(mu0, observed=False), facet_mean), test)

    return dict(mu=mu_tested, T_surface=T_surface, T_hottest=T_hottest, T_tested=T_tested,
                area_above=np.array([calculate_hot_share(point, T_threshold, test) for point in points]),
                solve_tested_temperature=solve_tested_temperature)


# ---------------------------------------------------------------- the disk with its caps
def find_sinter_edge(params, mu, disk_points, solve_regolith):
    """
    finds the mu0 above which the loose regolith exceeds sinter_T, and returns it with the diagnostics of the sintering
    the regolith is the one tested everywhere: once welded, it stays so
    """

    T_sinter, test = params["sinter_T"], params["sinter_test"]
    tested = examine_surface(mu, disk_points, solve_regolith, T_sinter, test, "sinter", params["facet_mean"])
    mu_sinter = find_hot_edge(tested["mu"], tested["T_tested"], T_sinter, tested["solve_tested_temperature"])

    return mu_sinter, dict(T_sinter=T_sinter, test=test, facet_mean=params["facet_mean"], mu=tested["mu"], mu_edge=mu_sinter,
                           T_regolith_surface=tested["T_surface"], T_regolith_max=tested["T_hottest"],
                           area_above=tested["area_above"])


def find_melt_edge(params, mu, disk_points, solve_regolith, solve_sintered, mu_sinter, map_points):
    """
    finds the mu0 above which the surface under the star exceeds melt_T: the rock where the regolith has sintered
    (mu0 > mu_sinter), or the loose regolith
    returns what examine_surface kept of the surface tested, with tested_rock, mu_start, where that surface begins, and
    mu_edge; and the points of rock solved for the test, on the nodes of [mu_sinter, 1] (None if the regolith was tested)
    """

    T_solidus, test, facet_mean = params["melt_T"], params["melt_test"], params["facet_mean"]
    has_rock = mu_sinter < 1.0

    # the loose regolith melts before it sinters if a deeper layer is past the solidus where its top is about to weld;
    # the other pairs of tests can't do that, since sinter_T < melt_T
    melts_loose = False
    if has_rock and mu_sinter > 0.0 and params["sinter_test"] == "surface" and test == "column":
        profile = calculate_mean_profile(solve_regolith(mu_sinter, observed=False), facet_mean)
        melts_loose = bool(pick_tested_temperature(profile, test) > T_solidus)

    # the rock on its own nodes, or the loose regolith on the nodes of the disk
    tested_rock, rock_points = has_rock and not melts_loose, None
    if tested_rock:
        rock_mu = mu_sinter + (1.0 - mu_sinter) * grids.make_gauss_nodes(mu.size)[0]
        rock_points = list(map_points(solve_sintered, rock_mu))
        tested = examine_surface(rock_mu, rock_points, solve_sintered, T_solidus, test, "melt", facet_mean)
    else:
        tested = examine_surface(mu, disk_points, solve_regolith, T_solidus, test, "melt", facet_mean)
    mu_start = mu_sinter if tested_rock else 0.0
    mu_edge = find_hot_edge(tested["mu"], tested["T_tested"], T_solidus, tested["solve_tested_temperature"], mu_start)

    return dict(tested, tested_rock=tested_rock, mu_start=mu_start, mu_edge=mu_edge), rock_points


def solve_zones(params, response, n_mu, mu_sinter, mu_melt, solve_regolith, solve_sintered, rock_points, *, S, F_int, map_points):
    """
    puts the regolith (mu0 < mu_sinter), the rock and the melt (mu0 > mu_melt) on n_mu nodes each and solves their
    points; returns the nodes, their weights, the mu0 that bound the zones that have nodes, the zone of each node and the points
    rock_points: the rock on the nodes of [mu_sinter, 1] if the test for melt solved it, else None
    """

    edges = [0.0, min(mu_sinter, mu_melt), mu_melt, 1.0]
    mu, mu_weight, zone = make_zone_nodes(edges, n_mu)
    regolith_points = map_points(solve_regolith, mu[zone == REGOLITH])

    # the rock tested for melt is on the nodes of its zone already, unless melt has taken part of it
    if rock_points is None or mu_melt < 1.0:
        rock_points = list(map_points(solve_sintered, mu[zone == ROCK]))
    rock_points = iter(rock_points)
    points = [solve_melt_point(response, mu0, S, F_int, params["melt_n"], return_albedos=params["return_albedos"])
              if kind == MELT else next(rock_points) if kind == ROCK else next(regolith_points)
              for mu0, kind in zip(mu, zone)]

    return mu, mu_weight, np.unique(edges), zone, points


def summarize_melt(params, response, tested, mu, zone, disk_points, *, S, F_int):
    """
    returns the diagnostics of the melt: the solidus and the test, the temperatures of the surface tested (find_melt_edge)
    at its nodes, the edge of the cap, the dayside shares above the solidus, replaced and still liquid, and the melt's
    temperature at the nodes of the disk
    """

    T_solidus, n, test = params["melt_T"], params["melt_n"], params["melt_test"]
    mu_edge, mu_start = tested["mu_edge"], tested["mu_start"]
    replaced = zone == MELT
    is_replaced = bool(replaced.any())

    def calculate_temperature(mu0):
        """ returns the temperature of melt at mu0 """
        return calculate_melt_temperature(response.lam, response.dlam, mu0, S, F_int, n)

    # the share above the solidus by each test: from the edge found for the test in use, and for the other from the
    # temperatures at the nodes, an estimate; the top layer is never hotter than the hottest, so its share is no larger
    f_above = dict(surface=1.0 - find_crossing(tested["mu"], tested["T_surface"], T_solidus, mu_start),
                   column=1.0 - find_crossing(tested["mu"], tested["T_hottest"], T_solidus, mu_start))
    f_above[test] = 1.0 - mu_edge
    f_above["surface" if test == "column" else "column"] = (min if test == "column" else max)(f_above["surface"], f_above["column"])
    mu_liquid = find_liquid_edge(mu_edge, T_solidus, calculate_temperature) if is_replaced else 1.0

    return dict(T_solidus=T_solidus, n=n, test=test, facet_mean=params["facet_mean"], tested_rock=tested["tested_rock"],
                mu=tested["mu"], T_tested_surface=tested["T_surface"], T_tested_max=tested["T_hottest"],
                area_above=tested["area_above"], f_surface=f_above["surface"], f_column=f_above["column"], mu_edge=mu_edge,
                replaced=replaced, liquid=replaced & (mu >= mu_liquid),
                T_melt=np.array([point["T"][0, 0] if melted else np.nan for point, melted in zip(disk_points, replaced)]),
                f_replaced=1.0 - mu_edge if is_replaced else 0.0, f_liquid=1.0 - mu_liquid if is_replaced else 0.0)


def replace_hot_surface(params, response, mu, mu_weight, disk_points, solve_regolith, solve_sintered=None, *, S, F_int,
                        map_points=map):
    """
    replaces the caps around the substellar point where the regolith is too hot: sintered rock where the loose regolith
    exceeds sinter_T, and melt where the surface there, rock or regolith, exceeds melt_T
    solve_regolith(mu0, observed=True), solve_sintered(mu0, observed=True): solve a disk point of the loose regolith and of
    the rock; observed=False leaves out what the observers need, for the points that only their temperatures are wanted of
    returns the new nodes, their weights, the mu0 that bound the zones, the disk points, and the diagnostics of the
    sintering and of the melt (None if off)
    map_points: applies a function to several mu0 in order, e.g. the map of a thread pool
    """

    n_mu = mu.size
    sinter, melt, tested, rock_points, mu_sinter, mu_melt = None, None, None, None, 1.0, 1.0

    # where the regolith sinters, and where the surface under the star then melts
    if params["sinter_T"] is not None:
        mu_sinter, sinter = find_sinter_edge(params, mu, disk_points, solve_regolith)
    if params["melt_T"] is not None:
        tested, rock_points = find_melt_edge(params, mu, disk_points, solve_regolith, solve_sintered, mu_sinter, map_points)
        if bool(params["melt_replace"]) and tested["mu_edge"] < 1.0:
            mu_melt = tested["mu_edge"]

    # the regolith, the rock and the melt on their own nodes
    zone, mu_edges = np.full(n_mu, REGOLITH), np.array([0.0, 1.0])
    if mu_sinter < 1.0 or mu_melt < 1.0:
        mu, mu_weight, mu_edges, zone, disk_points = solve_zones(params, response, n_mu, mu_sinter, mu_melt, solve_regolith, solve_sintered,
                                                       rock_points, S=S, F_int=F_int, map_points=map_points)

    # shares of the dayside, per horizontal area
    if sinter is not None:
        sinter.update(sintered=zone == ROCK, f_above=1.0 - mu_sinter, f_sintered=max(mu_melt - mu_sinter, 0.0))
    if tested is not None:
        melt = summarize_melt(params, response, tested, mu, zone, disk_points, S=S, F_int=F_int)

    return mu, mu_weight, mu_edges, disk_points, sinter, melt
