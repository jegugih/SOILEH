""" default parameters of a soileh run, the check of their names and values, and the choice of lighting """

from typing import NamedTuple

import numpy as np

BLACKBODY_DEPTH = 40.0        # optical depth of the one layer that stands for a blackbody

PARAMS = dict(                # units and meaning beside each
    stellar_file=None,        # col 1 wavelength [um], col 2 F_lambda at the stellar surface
    stellar_flux_scale=1e-6,  # col 2 -> W m^-2 um^-1
    optics_file=None,         # col 1 wavelength [um], col 2 omega*, col 3 delta* [um]
    blackbody=False,          # True: a smooth blackbody in place of the regolith: zero albedo, no temperature gradient with
                              # depth, no beaming; the optics, the column and the surface settings are ignored

    Rstar=0.439,              # [R_sun]
    Rp=1.24,                  # [R_earth]
    a=0.02933,                # [AU]
    k_cond=1e-3,              # [W m^-1 K^-1]
    T_int=0.0,                # [K]

    roughness_rms=30.0,       # one-directional RMS slope [deg]; 0 = smooth sphere
    roughness_length=None,    # [m] distance between the crests of the roughness, over which facets conduct heat to each other;
                              # None = off: facets too large for that
    rerad=True,               # radiative exchange between facets
    lit_sky_fractions=True,   # True: the lit and the shaded parts of a facet see their own shares of the sky; False: by tilt only
    soft_shadows=True,        # True: light and shadows of the stellar disk (limb darkening ld_u); False: of a point at its center

    weathering_fraction=0.0,  # space weathering: volume of a dark agent, e.g. nanophase iron or graphite, per volume of grains
    weathering_file=None,     # optical constants of the agent: col 1 wavelength [um], col 2 n, col 3 k
    weathering_site="inside", # where the agent sits: "inside" the grains (omega* falls), or "between" them as fines
                              # (absorption is added to the medium, so delta* falls too)
    grain_size=None,          # [um] mean path of light through a grain, about its diameter; for weathering inside the grains;
                              # "file": as a comment line of the optics table says, "# grain_size = ..."
    grain_n=1.6,              # refractive index of the grains, for weathering inside them

    lam_min=0.2, lam_max=200.0, n_lam=1600,          # [um], log-spaced
    n_layers=80, dz_top_frac=0.05, z_max_mult=10.0,  # depth grid; z_max_mult = None: deep enough for diffuse light at every wavelength;
                                                     # n_layers = None: fine enough for that depth and the brightest omega*, 80 to 320
    exact_angles=False,       # column radiation exact in angle (isotropic scattering) instead of two-stream; ~2 s more per response
    n_mu=7, n_theta=8, n_phi=8,                      # disk nodes, facet tilt and azimuth bins; n_mu = 14 for phase curves
    n_threads=None,           # disk points solved at once, in threads; None = n_mu, up to the number of cores

    phase_b=0.0,              # Hapke double Henyey-Greenstein b; 0 = isotropic
    phase_c=None,             # c in [-1, 1], c > 0 backscattering; None = hockey stick c(b)
    shoe_B0=None,             # shadow-hiding amplitude; None = from shoe_S0; 0 = off
    shoe_S0=0.053,            # S(0) of Hapke 1986 Eq. 53 (Fresnel, n = 1.6): B_S0 = min(1, S0 / (omega p(0)))
    porosity=0.7,             # porosity at the surface; sets h_S, and how much of the regolith weathering fines fill;
                              # "file": as a comment line of the optics table says, "# porosity = ..."
    shoe_Y=1.0,               # size-distribution factor, h_S = -(3/8) Y ln(porosity)
    shoe_h=None,              # [rad]; None = from porosity and shoe_Y
    shoe_conserve=True,       # surge redistributes single scattering (energy conserved); False = additive
    cboe_B0=0.0,              # coherent-backscatter amplitude
    cboe_h=None,              # [rad]; None = lambda omega* / (4 pi delta*)
    eclipse_phase_angle=None, # [deg] phase angle at which the eclipse spectrum sees the planet; None = first contact
    phase_curve_angles=None,  # [deg] phase curve: the planet's flux at each of these phase angles, observer geometry in full; None = off
    orbital_phases=None,      # phase curve at these orbital phases of a circular orbit instead: 0 at transit, 0.5 at mid-eclipse; None = off
    inclination=90.0,         # [deg] of the orbit, for orbital_phases: 90 = edge-on, 0 = face-on
    finite_star=True,         # average the surge over the stellar disk
    ld_u=0.0,                 # linear limb darkening in that average

    sinter_T=None,            # [K] disk points whose regolith exceeds it weld into rock, which is solved in their place; None = off
    sinter_test="column",     # what must exceed sinter_T: as melt_test
    sinter_optics_file=None,  # optics table of the rock, as optics_file
    sinter_k_cond=2.0,        # [W m^-1 K^-1] conductivity of the rock
    sinter_roughness_rms=None,     # [deg] roughness of the rock; None = roughness_rms
    sinter_roughness_length=None,  # [m] distance between the crests of that roughness; None = roughness_length

    facet_mean="area",        # how the facets of a disk point are averaged into the profile that sinter_T and melt_T test:
                              # "area": by their true area; "visible": by what the star sees of each, so that star-facing
                              # facets count most

    melt_T=None,              # [K] solidus; disk points whose regolith exceeds it become melt or glass; None = off
    melt_test="column",       # what must exceed melt_T: "column" (hottest layer; with T_int > 0 down to where the starlight
                              # is absorbed, sinter_melt.TESTED_STARLIGHT) or "surface" (top layer), facet-mean profile
    melt_replace=True,        # False = report the melt fractions only
    melt_n=1.6,               # refractive index of the melt or glass (Fresnel reflection and emissivity)

    strict=False,             # True: a solve that doesn't converge or leaves the tabulated temperatures, or a flux of the planet
                              # that is negative or not finite, is an error, not a warning

    return_eclipse=True,      # False: the phase curve only, without the eclipse spectrum and its solve of the disk
    return_contributions=False,  # also return where starlight is absorbed and thermal light is emitted, by layer; writes {prefix}_contributions.npz
    out_prefix=None,          # path prefix for the output files; None = no files
)

# what each number must satisfy, as (lowest, lowest allowed itself, highest, highest allowed itself); None: no bound
BOUNDS = dict(Rstar=(0, False, None, False), Rp=(0, False, None, False), a=(0, False, None, False),
              k_cond=(0, True, None, False), T_int=(0, True, None, False), roughness_rms=(0, True, 90, False),
              stellar_flux_scale=(0, False, None, False), lam_min=(0, False, None, False), lam_max=(0, False, None, False),
              n_lam=(1, True, None, False), dz_top_frac=(0, False, None, False), n_mu=(1, True, None, False),
              n_theta=(1, True, None, False), n_phi=(1, True, None, False), porosity=(0, True, 1, True),
              melt_n=(1, True, None, False), ld_u=(0, True, 1, True), weathering_fraction=(0, True, 1, False),
              inclination=(0, True, 90, True), grain_n=(1, False, None, False), sinter_k_cond=(0, True, None, False))
OPTIONAL_BOUNDS = dict(eclipse_phase_angle=(0, True, 180, True),
                       z_max_mult=(0, False, None, False), n_layers=(1, True, None, False), n_threads=(1, True, None, False),
                       melt_T=(0, False, None, False), grain_size=(0, False, None, False), sinter_T=(0, False, None, False),
                       sinter_roughness_rms=(0, True, 90, False), roughness_length=(0, False, None, False),
                       sinter_roughness_length=(0, False, None, False))


RENAMED = dict(rms="roughness_rms", sinter_rms="sinter_roughness_rms")     # old names of parameters, for the error message

TABLE_PROPERTIES = ("porosity", "grain_size")     # parameters that "file" takes from the optics table


class Lighting(NamedTuple):
    """ how light reaches and leaves the facets in one solution of the disk """

    lit_sky_fractions: bool
    soft_shadows: bool


def pick_light_options(params):
    """ returns the Lighting of a run, which the eclipse spectrum and the phase curve share """

    for name in ("lit_sky_fractions", "soft_shadows"):
        if not any(params[name] is choice for choice in (True, False)):
            raise ValueError(f"{name} must be True or False, not {params[name]!r}")

    # a smooth surface has no facets to tell apart; the sintered rock may be rough where the regolith is not
    rough = params["roughness_rms"] > 0 or (params["sinter_T"] is not None
                                             and list_sintered_parameters(params)["roughness_rms"] > 0)

    return Lighting(params["lit_sky_fractions"] and rough, params["soft_shadows"])


def list_phase_curve_angles(params):
    """
    returns the phase angles [deg] of the phase curve (a): phase_curve_angles, or those of orbital_phases; None without either
    on a circular orbit of inclination i, at orbital phase phi from transit, cos(alpha) = -sin(i) cos(2 pi phi)
    """

    if params["orbital_phases"] is None:
        return None if params["phase_curve_angles"] is None else np.atleast_1d(np.asarray(params["phase_curve_angles"], dtype=float))

    phases = np.atleast_1d(np.asarray(params["orbital_phases"], dtype=float))
    cos_alpha = -np.sin(np.radians(params["inclination"])) * np.cos(2 * np.pi * phases)

    return np.degrees(np.arccos(np.clip(cos_alpha, -1.0, 1.0)))


def list_sintered_parameters(params):
    """
    returns the parameters of the sintered rock as a regolith of its own: its optics, conductivity and roughness, no
    shadow-hiding surge, which needs a loose powder, and no weathering beyond what its optics table holds
    """

    roughness = {name: params[name] if params["sinter_" + name] is None else params["sinter_" + name]
                 for name in ("roughness_rms", "roughness_length")}

    return dict(params, optics_file=params["sinter_optics_file"], k_cond=params["sinter_k_cond"], **roughness,
                shoe_B0=0.0, weathering_fraction=0.0, sinter_T=None)


def list_blackbody_parameters(params):
    """
    returns the parameters of a blackbody planet, for blackbody = True: a smooth surface without scattering corrections,
    weathering, sintering or melt, on a column of one opaque layer, which has one temperature as with infinite
    conductivity; the star, the planet, T_int, the grids of wavelength and disk and the lighting stay as they are
    """

    return dict(params, optics_file=None, roughness_rms=0.0, phase_b=0.0, shoe_B0=0.0, cboe_B0=0.0, weathering_fraction=0.0, sinter_T=None,
                melt_T=None, exact_angles=False, n_layers=1, dz_top_frac=BLACKBODY_DEPTH, z_max_mult=BLACKBODY_DEPTH,
                porosity=PARAMS["porosity"], grain_size=None)


def check_parameter_names(params):
    """ raises an error if params has a name that PARAMS doesn't, e.g. a typo or an old name """

    unknown = sorted(set(params) - set(PARAMS))
    if unknown:
        names = [f"{name} (now {RENAMED[name]})" if name in RENAMED else name for name in unknown]
        raise ValueError(f"unknown parameter(s): {', '.join(names)}; see soileh.PARAMS for the valid names")


def check_bounds(params, name):
    """ raises an error if the number params[name] lies outside its bounds; None passes where it is allowed, and "file" where it is """

    value = params[name]
    if (value is None and name in OPTIONAL_BOUNDS) or (name in TABLE_PROPERTIES and isinstance(value, str) and value == "file"):
        return
    lowest, lowest_allowed, highest, highest_allowed = BOUNDS[name] if name in BOUNDS else OPTIONAL_BOUNDS[name]
    inside = not isinstance(value, str) and value == value and abs(value) != float("inf")
    if inside and lowest is not None:
        inside = value >= lowest if lowest_allowed else value > lowest
    if inside and highest is not None:
        inside = value <= highest if highest_allowed else value < highest
    if not inside:
        raise ValueError(f"{name} = {value!r} is outside its range")


def fill_table_properties(params, properties, path):
    """
    returns params with each of porosity and grain_size that is "file" replaced by what the optics table at path says of it
    properties: from read.read_table_properties(path); an error if the table doesn't give one that is asked for
    """

    asked = [name for name in TABLE_PROPERTIES if isinstance(params[name], str) and params[name] == "file"]
    missing = [name for name in asked if properties[name] is None]
    if missing:
        raise ValueError(f"{' and '.join(missing)} = 'file', but {path} has no comment line that gives "
                         f"{' and '.join(f'{name} = a number' for name in missing)}")
    params = dict(params, **{name: properties[name] for name in asked})
    for name in asked:
        check_bounds(params, name)

    return params


def check_parameters(params):
    """ raises an error if params has an unknown name or a value that no run can use """

    check_parameter_names(params)
    for name in list(BOUNDS) + list(OPTIONAL_BOUNDS):
        check_bounds(params, name)

    if not params["lam_min"] < params["lam_max"]:
        raise ValueError(f"lam_min = {params['lam_min']} must be below lam_max = {params['lam_max']}")
    if params["melt_test"] not in ("column", "surface"):
        raise ValueError(f"melt_test must be 'column' or 'surface', not {params['melt_test']!r}")
    if params["phase_curve_angles"] is not None and params["orbital_phases"] is not None:
        raise ValueError("set phase_curve_angles or orbital_phases, not both")
    if not params["return_eclipse"] and params["phase_curve_angles"] is None and params["orbital_phases"] is None:
        raise ValueError("return_eclipse = False leaves nothing to calculate without phase_curve_angles or orbital_phases")
    for name in ("phase_curve_angles", "orbital_phases"):
        if params[name] is not None and np.size(params[name]) == 0:
            raise ValueError(f"{name} is empty; None turns it off")
    if params["orbital_phases"] is not None and not np.all(np.isfinite(np.asarray(params["orbital_phases"], dtype=float))):
        raise ValueError("orbital_phases must be finite")

    # sintering needs the optics of the rock, and happens below the solidus
    if params["sinter_test"] not in ("column", "surface"):
        raise ValueError(f"sinter_test must be 'column' or 'surface', not {params['sinter_test']!r}")
    if params["facet_mean"] not in ("visible", "area"):
        raise ValueError(f"facet_mean must be 'visible' or 'area', not {params['facet_mean']!r}")
    if params["sinter_T"] is not None and params["sinter_optics_file"] is None:
        raise ValueError("sinter_T needs sinter_optics_file, the optics table of the sintered rock")
    if params["sinter_T"] is not None and params["melt_T"] is not None and not params["sinter_T"] < params["melt_T"]:
        raise ValueError(f"sinter_T = {params['sinter_T']} K must be below melt_T = {params['melt_T']} K")

    # weathering needs the optical constants of its agent and, inside the grains, their size
    if params["weathering_site"] not in ("inside", "between"):
        raise ValueError(f"weathering_site must be 'inside' or 'between', not {params['weathering_site']!r}")
    if params["weathering_fraction"] > 0 and params["weathering_file"] is None:
        raise ValueError("weathering_fraction > 0 needs weathering_file, the optical constants n and k of the agent")
    if params["weathering_fraction"] > 0 and params["weathering_site"] == "inside" and params["grain_size"] is None:
        raise ValueError("weathering inside the grains needs grain_size [um], the mean path of light through a grain")
