""" default parameters of a soileh run, and the check of their names """

PARAMS = dict(                # units and meaning: README.md
    stellar_file=None,        # col 1 wavelength [um], col 2 F_lambda at the stellar surface
    stellar_flux_scale=1e-6,  # col 2 -> W m^-2 um^-1
    optics_file=None,         # col 1 wavelength [um], col 2 omega*, col 3 delta* [um]

    Rstar=0.439,              # [R_sun]
    Rp=1.24,                  # [R_earth]
    a=0.02933,                # [AU]
    k_cond=1e-3,              # [W m^-1 K^-1]
    T_int=0.0,                # [K]

    rms=30.0,                 # one-directional RMS slope [deg]; 0 = smooth sphere
    rerad=True,               # radiative exchange between facets
    lit_sky_fractions="auto", # True: the lit and the shaded parts of a facet see their own shares of the sky; False: by tilt only;
                              # "auto": True for the phase curve, False for the eclipse spectrum
    soft_shadows="auto",      # True: light and shadows of the stellar disk (limb darkening ld_u); False: of a point at its center;
                              # "auto": True for the phase curve, False for the eclipse spectrum

    lam_min=0.2, lam_max=200.0, n_lam=1600,          # [um], log-spaced
    n_layers=80, dz_top_frac=0.05, z_max_mult=10.0,  # depth grid; z_max_mult = None: deep enough for diffuse light at every wavelength;
                                                     # n_layers = None: fine enough for that depth and the brightest omega*, 80 to 320
    exact_angles=False,       # column radiation exact in angle (isotropic scattering) instead of two-stream; ~2 s more per response
    n_mu=7, n_theta=8, n_phi=8,                      # disk nodes, facet tilt and azimuth bins
    n_threads=None,           # disk points solved at once, in threads; None = n_mu, up to the number of cores

    phase_b=0.0,              # Hapke double Henyey-Greenstein b; 0 = isotropic
    phase_c=None,             # c in [-1, 1], c > 0 backscattering; None = hockey stick c(b)
    shoe_B0=None,             # shadow-hiding amplitude; None = from shoe_S0; 0 = off
    shoe_S0=0.053,            # S(0) of Hapke 1986 Eq. 53 (Fresnel, n = 1.6): B_S0 = min(1, S0 / (omega p(0)))
    porosity=0.7,             # porosity at the surface; sets h_S
    shoe_Y=1.0,               # size-distribution factor, h_S = -(3/8) Y ln(porosity)
    shoe_h=None,              # [rad]; None = from porosity and shoe_Y
    shoe_conserve=True,       # surge redistributes single scattering (energy conserved); False = additive
    cboe_B0=0.0,              # coherent-backscatter amplitude
    cboe_h=None,              # [rad]; None = lambda omega* / (4 pi delta*)
    eclipse_phase_angle=None, # [deg] phase angle of the eclipse spectrum's reflected light; None = first contact
    phase_curve_angles=None,  # [deg] phase curve: the planet's flux at each of these phase angles, observer geometry in full; None = off
    finite_star=True,         # average the surge over the stellar disk
    ld_u=0.0,                 # linear limb darkening in that average

    melt_T=None,              # [K] solidus; disk points whose regolith exceeds it become melt or glass (README.md, "Melt"); None = off
    melt_test="column",       # what must exceed melt_T: "column" (hottest layer) or "surface" (top layer), facet-mean profile
    melt_replace=True,        # False = report the melt fractions only
    melt_n=1.6,               # refractive index of the melt or glass (Fresnel reflection and emissivity)

    strict=False,             # True: a solve that doesn't converge, or leaves the tabulated temperatures, is an error, not a warning

    return_albedos=True,      # also return A_g (zero phase), A_s(lambda), A_B and A_obs; writes {prefix}_albedo.txt
    return_contributions=False,  # also return where starlight is absorbed and thermal light is emitted, by layer; writes {prefix}_contributions.npz
    out_prefix=None,          # path prefix for the output files; None = no files
)


def pick_light_options(params):
    """
    returns (lit_sky_fractions, soft_shadows) as booleans for the eclipse spectrum and for the phase curve: "auto" turns
    each on for the phase curve only, where it brings the curve closer to ray-traced terrain and adds the twilight zone,
    and leaves the eclipse spectrum, seen at zero phase, with the choices that match ray tracing best there
    """

    for name in ("lit_sky_fractions", "soft_shadows"):
        if not any(params[name] is choice for choice in (True, False)) and params[name] != "auto":
            raise ValueError(f"{name} must be True, False or 'auto', not {params[name]!r}")

    # a smooth surface has no facets to tell apart
    rough = params["rms"] > 0
    eclipse = tuple(params[name] is True for name in ("lit_sky_fractions", "soft_shadows"))
    phase = tuple(params[name] is not False for name in ("lit_sky_fractions", "soft_shadows"))

    return (eclipse[0] and rough, eclipse[1]), (phase[0] and rough, phase[1])


def check_parameter_names(params):
    """ raises an error if params has a name that PARAMS doesn't, e.g. a typo or an old name """

    unknown = sorted(set(params) - set(PARAMS))
    if unknown:
        raise ValueError(f"unknown parameter(s): {', '.join(unknown)}; see PARAMS in README.md for the valid names")
