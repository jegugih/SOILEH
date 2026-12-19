"""
replaces the disk points where the regolith is too hot to stay as it is: above sinter_T its grains weld into rock, and
above the solidus melt_T it becomes melt or glass; each covers a cap around the substellar point, and past the terminator
too if it reaches it
the tests look at the layers that the starlight heats (find_tested_layers): deeper, the column warms only by the
internal heat that it carries, by as much as its depth, a choice of the grid, lets it
the rock is a regolith of its own optics, conductivity and roughness; the melt is a flat, opaque, isothermal dielectric
with refractive index n; mu0: cosine of the stellar zenith angle
"""

import warnings
from dataclasses import dataclass

import numpy as np

from soileh_source import column
from soileh_source import grids
from soileh_source import phys_const as pc
from soileh_source import planck
from soileh_source import stellar_disk

N_HEMISPHERE = 400              # Gauss nodes of the hemispherical reflectance

# Newton iteration for the melt temperature
N_MELT_T_MAX = 50
MELT_T_TOLERANCE = 1e-10        # relative

# search for the edge of a cap
N_EDGE_MAX = 8                  # extra regolith solves
EDGE_T_TOLERANCE = 0.05         # in K
MU0_TERMINATOR = 1e-3           # mu0 that stands for the terminator
N_LIQUID_BISECTIONS = 60

# the layers that the tests look at: those above the depth where a vertical beam has given up this share of its heat
TESTED_STARLIGHT = 0.99

REGOLITH, ROCK, MELT = 0, 1, 2  # the zones of the disk
MELT_NODE_FACTOR = 4            # the melt's zone has this many times n_mu nodes: its points cost nearly nothing, and its
                                # crescents are steep, since the Fresnel reflectance takes most of the grazing starlight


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


def calculate_melt_starlight(mu0, n, disk_sources=None):
    """
    returns what a flat melt at mu0 receives, absorbs and reflects of the starlight, each in units of S: a point star's
    mu0, (1 - R(mu0)) mu0 and R(mu0) mu0, or the same summed over the sources of a stellar disk (stellar_disk), each with
    its own Fresnel reflectance, as the regolith is lit with soft_shadows; the part of the disk above the horizon still
    lights a melt past the terminator
    """

    if disk_sources is None:
        cosine, weight = np.array([max(float(mu0), 0.0)]), np.ones(1)
    else:
        cosine, weight = np.maximum(stellar_disk.locate_sources(disk_sources, mu0)[0], 0.0), disk_sources["weight"]
    reflectance = calculate_fresnel_reflectance(cosine, n)

    return float(weight @ cosine), float(weight @ ((1.0 - reflectance) * cosine)), float(weight @ (reflectance * cosine))


def calculate_melt_temperature(lam, dlam, mu0, S, F_int, n, disk_sources=None):
    """
    returns the temperature [K] at which the melt emits what it absorbs, (1 - R(mu0)) mu0 int S dlam + F_int
    lam, dlam [um]; S: starlight at the planet [W m^-2 um^-1]; F_int: internal heat flux [W m^-2]
    disk_sources: the sources of a stellar disk, with soft_shadows (calculate_melt_starlight)
    """

    emissivity = 1.0 - calculate_hemispherical_reflectance(n)
    power_in = calculate_melt_starlight(mu0, n, disk_sources)[1] * np.sum(S * dlam) + F_int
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


def solve_melt_point(response, mu0, S, F_int, n, disk_sources=None):
    """
    solves one disk point covered by melt, and returns the same dict as disk_point.solve_disk_point, with horizontal_flux,
    the starlight that it catches over S: from a point star, or with disk_sources from the stellar disk, as the regolith
    is lit with soft_shadows, which also lights a melt past the terminator
    the specular reflection adds nothing to its diffuse intensity; phase_curve.calculate_phase_curve adds the glint,
    which mirrors a point star
    """

    lam, dlam = response.lam, response.dlam
    emissivity = 1.0 - calculate_hemispherical_reflectance(n)
    T = calculate_melt_temperature(lam, dlam, mu0, S, F_int, n, disk_sources)
    B = planck.calculate_planck(lam, np.array(T))

    # energy budget
    caught, absorbed, reflected = calculate_melt_starlight(mu0, n, disk_sources)
    starlight = caught * np.sum(S * dlam)
    energy_out = emissivity * np.pi * np.sum(B * dlam) + reflected * np.sum(S * dlam)
    power_in = starlight + F_int

    # a single horizontal, isothermal column that sees only the sky
    point = dict(cos_incidence=np.array([mu0]), area=np.ones(1), tilt_bin=np.zeros(1, dtype=int), visible_weight=np.ones(1),
                 smith_G=1.0, exchange_fraction=np.zeros(1), sky_fraction=np.ones(1), cos_theta=np.ones(1),
                 I_thermal=(1.0 - float(calculate_fresnel_reflectance(max(mu0, 0.0), n))) * B, I_reflected=np.zeros(lam.size),
                 T=np.full((response.n_layers, 1), T), energy_ratio=energy_out / power_in if power_in > 0 else np.nan,
                 bottom_leak=0.0, U_pool=np.zeros(lam.size), n_pool_iterations=0, pool_change=0.0, newton_residual=0.0,
                 absorbed_starlight=absorbed * np.sum(S * dlam), area_ratio=1.0)
    point["F_reflected_to_sky"], point["horizontal_flux"] = reflected * S, caught

    return point


# ---------------------------------------------------------------- extent of a cap
def calculate_mean_profile(point, facet_mean="area"):
    """
    returns T(z) [K] of a disk point, averaged over its facets: "area", by their true area, with the shade that nothing
    heats, which has no columns, at 0 K; or "visible", by what the observer in line with the star sees of each, so that
    the facets that face the star count most; a point that the star doesn't see, past the terminator, by area
    """

    if facet_mean == "visible":
        if np.sum(point["visible_weight"]) > 0:
            return point["T"] @ point["visible_weight"]
        warnings.warn("facet_mean = 'visible': past the terminator the star sees no facet, so a cap that reaches it is "
                      "tested there by the mean by area, which is colder next to the terminator than the visible mean")

    return point["T"] @ point["area"] / point["area_ratio"]


@dataclass
class TestedLayers:
    """
    the part of a surface's columns that the tests of sinter_T and melt_T look at (find_tested_layers)
        z_tested    depth [m] above which a vertical beam of starlight gives up TESTED_STARLIGHT of its heat, with internal
                    heat; below, the column warms by the heat that it carries up from the interior, by as much as the
                    column's depth, a choice of the grid, lets it; without internal heat, the whole column
        z_lay       depths of the surface's layers [m]
    """

    z_tested: float
    z_lay: np.ndarray

    def find_hottest(self, T):
        """ returns the hottest temperature above z_tested of profiles T (j, ...), the one at z_tested interpolated in depth """

        n_above = int(np.searchsorted(self.z_lay, self.z_tested, side="right"))
        if n_above == 0:
            return T[0]
        if n_above == self.z_lay.size:
            return T.max(axis=0)
        share = (self.z_tested - self.z_lay[n_above - 1]) / (self.z_lay[n_above] - self.z_lay[n_above - 1])

        return np.maximum(T[:n_above].max(axis=0), (1 - share) * T[n_above - 1] + share * T[n_above])


def find_tested_layers(response, S, F_int, warn=True):
    """
    returns the TestedLayers of the surface of a column response, under starlight S and with internal heat flux F_int
    [W m^-2]: without internal heat the whole column, whose deep layers hold only what the starlight puts there, and
    with it the layers above the depth that holds TESTED_STARLIGHT of a vertical beam's heat (no starlight: the top
    layer alone); warns, if warn (a "column" test looks at them), when that depth reaches the bottom layer, whose
    temperature then counts again
    """

    if not F_int > 0:
        return TestedLayers(z_tested=float(response.z_int[-1]), z_lay=response.z_lay)
    _, heating, _, _ = response.calculate_beam_response(np.ones(1), S)
    absorbed = np.r_[0.0, np.cumsum(heating[:, 0])]
    if not absorbed[-1] > 0:
        return TestedLayers(z_tested=0.0, z_lay=response.z_lay)

    z_tested = float(np.interp(TESTED_STARLIGHT, absorbed / absorbed[-1], response.z_int))
    if warn and response.n_layers > 1 and z_tested > response.z_lay[-2]:
        warnings.warn(f"the column, {response.z_int[-1]:.3g} m deep, holds {TESTED_STARLIGHT:.0%} of the starlight only in its "
                      "bottom layer, which the internal heat warms by as much as the column's depth lets it: what sinters "
                      "or melts depends on that depth; raise z_max_mult")

    return TestedLayers(z_tested=z_tested, z_lay=response.z_lay)


def calculate_hot_share(point, T_threshold, test, layers):
    """ returns the share of a disk point's facet area whose own column exceeds a threshold, by the test (pick_tested_temperature) """

    T_columns = layers.find_hottest(point["T"]) if test == "column" else point["T"][0]

    return float(point["area"] @ (T_columns > T_threshold) / point["area_ratio"])


def pick_tested_temperature(profile, test, layers):
    """
    returns the temperature of a profile that a test looks at: the hottest above the depth of its surface's TestedLayers
    ("column") or the top layer's ("surface")
    """

    return float(layers.find_hottest(profile)) if test == "column" else profile[0]


def find_hot_depth(profile, z_lay, T_threshold):
    """ returns the depth [m] of the shallowest layer of a profile above a threshold; nan if none is """

    hot = np.flatnonzero(profile > T_threshold)

    return float(z_lay[hot[0]]) if hot.size else np.nan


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


def make_zone_nodes(edges, n_mu, n_per_zone=None):
    """
    returns disk nodes and weights with n_mu Gauss nodes in each zone between edges (or n_per_zone[zone]), the mu0 that
    bound the zones, and the zone of each node; a zone without width has no nodes
    """

    counts = [n_mu] * (len(edges) - 1) if n_per_zone is None else list(n_per_zone)
    zones = [zone for zone in range(len(edges) - 1) if edges[zone + 1] > edges[zone]]
    nodes = {zone: grids.make_gauss_nodes(counts[zone]) for zone in zones}

    return (np.concatenate([edges[zone] + (edges[zone + 1] - edges[zone]) * nodes[zone][0] for zone in zones]),
            np.concatenate([(edges[zone + 1] - edges[zone]) * nodes[zone][1] for zone in zones]),
            np.concatenate([np.full(counts[zone], zone) for zone in zones]))


def examine_surface(mu, points, solve_surface, T_threshold, test, name, facet_mean="area", *, layers):
    """
    looks for the cap where a surface exceeds a threshold, and returns what the diagnostics keep of it, as a dict: the
    mu0 tested, the nodes and the substellar point, the top and the hottest tested temperature of the facet-mean profile
    at each (pick_tested_temperature), the hottest of the whole column, the share of the facet area there whose own
    column exceeds the threshold, the depth [m] of the layers tested and of the shallowest layer above the threshold
    under the star (nan if none), and solve_tested_temperature(mu0)
    solve_surface(mu0, observed=False): solves a disk point of the surface for its temperatures alone
    test: "column" or "surface"; name: of the threshold, to warn; facet_mean: as calculate_mean_profile
    layers: the TestedLayers of the surface
    warns where only layers below those tested exceed the threshold, under the star
    """

    mu_tested = np.r_[mu, 1.0]
    points = list(points) + [solve_surface(1.0, observed=False)]
    profiles = [calculate_mean_profile(point, facet_mean) for point in points]
    T_surface = np.array([profile[0] for profile in profiles])
    T_hottest = np.array([layers.find_hottest(profile) for profile in profiles])
    T_column = np.array([profile.max() for profile in profiles])
    T_tested = T_hottest if test == "column" else T_surface

    hot = T_tested > T_threshold
    if hot.any() and not hot[np.flatnonzero(hot).min():].all():
        warnings.warn(f"{name}: the regolith exceeds {name}_T = {T_threshold:g} K in more than one band of mu0; "
                      f"only the cap around the substellar point {'melts' if name == 'melt' else 'sinters'}")

    # under the star, a column that exceeds the threshold only below the layers that the starlight heats
    z_hot = find_hot_depth(profiles[-1], layers.z_lay, T_threshold)
    if test == "column" and T_column[-1] > T_threshold >= T_hottest[-1]:
        warnings.warn(f"{name}: under the star the column exceeds {name}_T = {T_threshold:g} K only below the "
                      f"{layers.z_tested:.3g} m that absorb {TESTED_STARLIGHT:.0%} of the starlight, from {z_hot:.3g} m down, "
                      "where the internal heat warms it by as much as the column's depth lets it; it is not counted")

    def solve_tested_temperature(mu0):
        """ returns the temperature that the test looks at, for a fresh solve of the surface at mu0 """
        return pick_tested_temperature(calculate_mean_profile(solve_surface(mu0, observed=False), facet_mean), test,
                                       layers)

    return dict(mu=mu_tested, T_surface=T_surface, T_hottest=T_hottest, T_column=T_column, T_tested=T_tested,
                area_above=np.array([calculate_hot_share(point, T_threshold, test, layers) for point in points]),
                z_tested=layers.z_tested, z_hot=z_hot, solve_tested_temperature=solve_tested_temperature)


# ---------------------------------------------------------------- past the terminator
def reaches_terminator(diagnostics):
    """ returns whether a cap, by its diagnostics (sinter or melt, None if off), covers the day side down to the terminator """

    if diagnostics is None or diagnostics["mu_edge"] > 0.0:
        return False

    return "replaced" not in diagnostics or bool(diagnostics["replaced"].any())


def solve_past_terminator(params, mu0, sinter, melt, solve_regolith, solve_sintered, solve_melt, *, layers, rock_layers):
    """
    solves a point past the terminator, mu0 <= 0, of the surface there, and returns it as solve_regolith does: the loose
    regolith, or what a cap that reaches the terminator turns it into where it exceeds that cap's threshold too, by the
    test of the day side; sintering tests the loose regolith, melt the rock where that has sintered, else the regolith
    solve_regolith, solve_sintered (mu0, observed=True), solve_melt(mu0): solve a point of each surface
    layers, rock_layers: the TestedLayers of the regolith and of the rock
    """

    facet_mean = params["facet_mean"]

    def exceeds(solve_surface, surface_layers, T_threshold, test):
        """ returns whether the surface at mu0 exceeds a threshold by a test """
        profile = calculate_mean_profile(solve_surface(mu0, observed=False), facet_mean)
        return bool(pick_tested_temperature(profile, test, surface_layers) > T_threshold)

    sintered = reaches_terminator(sinter) and exceeds(solve_regolith, layers, params["sinter_T"], params["sinter_test"])
    if reaches_terminator(melt):
        rock_tested = sintered and melt["tested_rock"]
        surface, surface_layers = (solve_sintered, rock_layers) if rock_tested else (solve_regolith, layers)
        if exceeds(surface, surface_layers, params["melt_T"], params["melt_test"]):
            return solve_melt(mu0)

    return solve_sintered(mu0) if sintered else solve_regolith(mu0)


# ---------------------------------------------------------------- the disk with its caps
def find_sinter_edge(params, mu, disk_points, solve_regolith, layers):
    """
    finds the mu0 above which the loose regolith exceeds sinter_T, and returns it with the diagnostics of the sintering
    the regolith is the one tested everywhere: once welded, it stays so; layers: the regolith's TestedLayers
    """

    T_sinter, test = params["sinter_T"], params["sinter_test"]
    tested = examine_surface(mu, disk_points, solve_regolith, T_sinter, test, "sinter", params["facet_mean"], layers=layers)
    mu_sinter = find_hot_edge(tested["mu"], tested["T_tested"], T_sinter, tested["solve_tested_temperature"])

    return mu_sinter, dict(T_sinter=T_sinter, test=test, facet_mean=params["facet_mean"], mu=tested["mu"], mu_edge=mu_sinter,
                           T_regolith_surface=tested["T_surface"], T_regolith_max=tested["T_hottest"],
                           T_regolith_column_max=tested["T_column"], z_tested=tested["z_tested"], z_hot=tested["z_hot"],
                           area_above=tested["area_above"])


def find_melt_edge(params, mu, disk_points, solve_regolith, solve_sintered, mu_sinter, map_points, *, layers, rock_layers):
    """
    finds the mu0 above which the surface under the star exceeds melt_T: the rock where the regolith has sintered
    (mu0 > mu_sinter), or the loose regolith
    returns what examine_surface kept of the surface tested, with tested_rock, mu_start, where that surface begins, and
    mu_edge; and the points of rock solved for the test, on the nodes of [mu_sinter, 1] (None if the regolith was tested)
    layers, rock_layers: the TestedLayers of the regolith and of the rock (None without one)
    """

    T_solidus, test, facet_mean = params["melt_T"], params["melt_test"], params["facet_mean"]
    has_rock = mu_sinter < 1.0

    # the loose regolith melts before it sinters if a deeper layer is past the solidus where its top is about to weld;
    # the other pairs of tests can't do that, since sinter_T < melt_T
    melts_loose = False
    if has_rock and mu_sinter > 0.0 and params["sinter_test"] == "surface" and test == "column":
        profile = calculate_mean_profile(solve_regolith(mu_sinter, observed=False), facet_mean)
        melts_loose = bool(pick_tested_temperature(profile, test, layers) > T_solidus)

    # the rock on its own nodes, or the loose regolith on the nodes of the disk
    tested_rock, rock_points = has_rock and not melts_loose, None
    if tested_rock:
        rock_mu = mu_sinter + (1.0 - mu_sinter) * grids.make_gauss_nodes(mu.size)[0]
        rock_points = list(map_points(solve_sintered, rock_mu))
        tested = examine_surface(rock_mu, rock_points, solve_sintered, T_solidus, test, "melt", facet_mean, layers=rock_layers)
    else:
        tested = examine_surface(mu, disk_points, solve_regolith, T_solidus, test, "melt", facet_mean, layers=layers)
    mu_start = mu_sinter if tested_rock else 0.0
    mu_edge = find_hot_edge(tested["mu"], tested["T_tested"], T_solidus, tested["solve_tested_temperature"], mu_start)

    return dict(tested, tested_rock=tested_rock, mu_start=mu_start, mu_edge=mu_edge), rock_points


def solve_zones(params, response, n_mu, mu_sinter, mu_melt, solve_regolith, solve_sintered, rock_points, *, S, F_int, map_points,
                disk_sources=None):
    """
    puts the regolith (mu0 < mu_sinter), the rock and the melt (mu0 > mu_melt) on n_mu nodes each and solves their
    points; returns the nodes, their weights, the mu0 that bound the zones that have nodes, the zone of each node and the points
    rock_points: the rock on the nodes of [mu_sinter, 1] if the test for melt solved it, else None
    """

    edges = [0.0, min(mu_sinter, mu_melt), mu_melt, 1.0]
    mu, mu_weight, zone = make_zone_nodes(edges, n_mu, n_per_zone=(n_mu, n_mu, MELT_NODE_FACTOR * n_mu))
    regolith_points = map_points(solve_regolith, mu[zone == REGOLITH])

    # the rock tested for melt is on the nodes of its zone already, unless melt has taken part of it
    if rock_points is None or mu_melt < 1.0:
        rock_points = list(map_points(solve_sintered, mu[zone == ROCK]))
    rock_points = iter(rock_points)
    points = [solve_melt_point(response, mu0, S, F_int, params["melt_n"], disk_sources)
              if kind == MELT else next(rock_points) if kind == ROCK else next(regolith_points)
              for mu0, kind in zip(mu, zone)]

    return mu, mu_weight, np.unique(edges), zone, points


def summarize_melt(params, response, tested, mu, zone, disk_points, *, S, F_int, disk_sources=None):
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
        return calculate_melt_temperature(response.lam, response.dlam, mu0, S, F_int, n, disk_sources)

    # the share above the solidus by each test: from the edge found for the test in use, and for the other from the
    # temperatures at the nodes, an estimate; the top layer is never hotter than the hottest, so its share is no larger
    f_above = dict(surface=1.0 - find_crossing(tested["mu"], tested["T_surface"], T_solidus, mu_start),
                   column=1.0 - find_crossing(tested["mu"], tested["T_hottest"], T_solidus, mu_start))
    f_above[test] = 1.0 - mu_edge
    f_above["surface" if test == "column" else "column"] = (min if test == "column" else max)(f_above["surface"], f_above["column"])
    mu_liquid = find_liquid_edge(mu_edge, T_solidus, calculate_temperature) if is_replaced else 1.0

    return dict(T_solidus=T_solidus, n=n, test=test, facet_mean=params["facet_mean"], tested_rock=tested["tested_rock"],
                mu=tested["mu"], T_tested_surface=tested["T_surface"], T_tested_max=tested["T_hottest"],
                T_tested_column_max=tested["T_column"], z_tested=tested["z_tested"], z_hot=tested["z_hot"],
                area_above=tested["area_above"], f_surface=f_above["surface"], f_column=f_above["column"], mu_edge=mu_edge,
                replaced=replaced, liquid=replaced & (mu >= mu_liquid),
                T_melt=np.array([point["T"][0, 0] if melted else np.nan for point, melted in zip(disk_points, replaced)]),
                f_replaced=1.0 - mu_edge if is_replaced else 0.0, f_liquid=1.0 - mu_liquid if is_replaced else 0.0)


def replace_hot_surface(params, response, mu, mu_weight, disk_points, solve_regolith, solve_sintered=None, *, S, F_int,
                        sintered_response=None, map_points=map, disk_sources=None):
    """
    replaces the caps around the substellar point where the regolith is too hot: sintered rock where the loose regolith
    exceeds sinter_T, and melt where the surface there, rock or regolith, exceeds melt_T
    solve_regolith(mu0, observed=True), solve_sintered(mu0, observed=True): solve a disk point of the loose regolith and of
    the rock; observed=False leaves out what the observers need, for the points that only their temperatures are wanted of
    returns the new nodes, their weights, the mu0 that bound the zones, the disk points, and the diagnostics of the
    sintering and of the melt (None if off)
    sintered_response: the column response of the rock, with solve_sintered; disk_sources: those of a stellar disk, which
    light the melt as they light the regolith (None: a point star)
    map_points: applies a function to several mu0 in order, e.g. the map of a thread pool
    """

    n_mu = mu.size
    sinter, melt, tested, rock_points, mu_sinter, mu_melt = None, None, None, None, 1.0, 1.0
    # the layers that the tests look at; the warning of a shallow column only where a "column" test looks at them
    regolith_column = ((params["sinter_T"] is not None and params["sinter_test"] == "column")
                       or (params["melt_T"] is not None and params["melt_test"] == "column"))
    layers = find_tested_layers(response, S, F_int, warn=regolith_column)
    rock_layers = None
    if sintered_response is not None and params["melt_T"] is not None:
        rock_layers = find_tested_layers(sintered_response, S, F_int, warn=params["melt_test"] == "column")

    # where the regolith sinters, and where the surface under the star then melts
    if params["sinter_T"] is not None:
        mu_sinter, sinter = find_sinter_edge(params, mu, disk_points, solve_regolith, layers)
    if params["melt_T"] is not None:
        tested, rock_points = find_melt_edge(params, mu, disk_points, solve_regolith, solve_sintered, mu_sinter, map_points,
                                             layers=layers, rock_layers=rock_layers)
        if bool(params["melt_replace"]) and tested["mu_edge"] < 1.0:
            mu_melt = tested["mu_edge"]

    # the regolith, the rock and the melt on their own nodes
    zone, mu_edges = np.full(n_mu, REGOLITH), np.array([0.0, 1.0])
    if mu_sinter < 1.0 or mu_melt < 1.0:
        mu, mu_weight, mu_edges, zone, disk_points = solve_zones(params, response, n_mu, mu_sinter, mu_melt, solve_regolith, solve_sintered,
                                                       rock_points, S=S, F_int=F_int, map_points=map_points, disk_sources=disk_sources)

    # shares of the dayside, per horizontal area
    if sinter is not None:
        sinter.update(sintered=zone == ROCK, f_above=1.0 - mu_sinter, f_sintered=max(mu_melt - mu_sinter, 0.0))
    if tested is not None:
        melt = summarize_melt(params, response, tested, mu, zone, disk_points, S=S, F_int=F_int, disk_sources=disk_sources)

    return mu, mu_weight, mu_edges, disk_points, sinter, melt
