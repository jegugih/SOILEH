"""
what the observer sees of the reflected light: phase function, opposition surge and coherent backscatter
symbols: g phase angle [rad], alpha observer phase angle [rad], theta_star angular radius of the star from the planet [rad]
"""

import warnings

import numpy as np

from soileh_source import grids
from soileh_source import phys_const as pc

MAX_OMEGA = 1 - 1e-6            # largest single-scattering albedo, short of conservative scattering

SMALL_X = 1e-8                  # below this, (1 - exp(-x)) / x comes from its series
MIN_DENOMINATOR = 1e-300        # floor that avoids dividing by zero for black grains

# incidence cosines at which the surge gain is tabulated
SURGE_GAIN_COSINES = np.unique(np.r_[np.geomspace(1e-4, 0.05, 30), np.linspace(0.05, 1.0, 96)])

# quadrature of the surge gain: panels per half interval, nodes per panel in g, nodes in azimuth
N_GAIN_PANELS, N_GAIN_G, N_GAIN_AZIMUTH = 10, 8, 32

# quadrature of the stellar disk, in the same order
N_DISK_PANELS, N_DISK_G, N_DISK_AZIMUTH = 12, 8, 16


# ---------------------------------------------------------------- angular functions
def hapke_phase_function(g, b, c):
    """
    returns Hapke's double Henyey-Greenstein phase function, with mean 1 over the sphere
    b: lobe width, 0 <= b < 1; c: backward fraction, -1 <= c <= 1, c > 0 backscattering; asymmetry parameter -b c
    """

    cos_g = np.cos(g)

    return (0.5 * (1 + c) * (1 - b**2) / (1 - 2 * b * cos_g + b**2)**1.5
            + 0.5 * (1 - c) * (1 - b**2) / (1 + 2 * b * cos_g + b**2)**1.5)


def shadow_hiding_function(g, h_S):
    """ returns B_S(g) = 1 / (1 + tan(g/2) / h_S) (Hapke 1986), h_S: angular width [rad] """

    return 1.0 / (1.0 + np.tan(0.5 * np.asarray(g, dtype=float)) / h_S)


def coherent_backscatter_function(g, h_C):
    """
    returns B_C(g) = [1 + (1 - exp(-x)) / x] / [2 (1 + x)^2], x = tan(g/2) / h_C (Hapke 2002, Eq. 33)
    h_C: angular width [rad], broadcast with g; h_C = 0 is a peak of zero width
    """

    g, h_C = np.broadcast_arrays(np.asarray(g, dtype=float), np.asarray(h_C, dtype=float))
    tan_half_g = np.tan(0.5 * g)

    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.where(tan_half_g == 0, 0.0, tan_half_g / h_C)
        ratio = np.where(x < SMALL_X, 1.0 - 0.5 * x, -np.expm1(-x) / x)
        B_C = (1.0 + ratio) / (2.0 * (1.0 + x)**2)

    return np.where(np.isfinite(x), B_C, 0.0)


# ---------------------------------------------------------------- parameters of those functions
def calculate_backward_fraction(b):
    """ returns c = 3.29 exp(-17.4 b^2) - 0.908, the hockey stick of Hapke (2012), clipped to [-1, 1] """

    return np.clip(3.29 * np.exp(-17.4 * np.asarray(b, dtype=float)**2) - 0.908, -1.0, 1.0)


def calculate_surge_width(porosity, Y=1.0):
    """ returns h_S = -(3/8) Y ln(porosity) [rad] (Hapke 1986, Table I), Y: size-distribution factor """

    porosity, Y = float(porosity), float(Y)
    if not (0.0 < porosity < 1.0 and Y > 0.0):
        raise ValueError(f"shadow-hiding width needs 0 < porosity < 1 and shoe_Y > 0, not porosity = {porosity}, shoe_Y = {Y}")

    return -0.375 * Y * np.log(porosity)


def pick_phase_parameters(params):
    """ picks b and c of the phase function, with c from the hockey stick if it isn't set """

    b = float(params["phase_b"])
    c = float(calculate_backward_fraction(b)) if params["phase_c"] is None else float(params["phase_c"])
    if not (0.0 <= b < 1.0 and -1.0 <= c <= 1.0):
        raise ValueError(f"phase function needs 0 <= b < 1 and -1 <= c <= 1, not b = {b}, c = {c}")

    return b, c


def calculate_surge_amplitude(params, omega, p_zero):
    """
    returns the shadow-hiding amplitude B_S0 per wavelength: shoe_B0 or, if that is None, min(1, S(0) / (omega p(0)))
    omega: true single-scattering albedo; p_zero: phase function at g = 0; S(0): shoe_S0 (Hapke 1986, Eq. 53)
    """

    if params["shoe_B0"] is not None:
        return np.full(omega.size, float(params["shoe_B0"]))

    S_zero = float(params["shoe_S0"])
    if S_zero <= 0:
        return np.zeros(omega.size)

    return np.minimum(1.0, S_zero / np.maximum(omega * p_zero, MIN_DENOMINATOR))


# ---------------------------------------------------------------- integrals over angle
def calculate_surge_gain(cos_incidence, b, c, B_S0, h_S):
    """
    returns N_S = int p (1 + B_S0 B_S) K dOmega / int p K dOmega over the upward hemisphere, for each incidence cosine:
    the factor by which an additive surge would raise the single scattering
    p, B_S: phase and shadow-hiding functions; K = mu / (cos_incidence + mu), mu: cosine of the exit angle
    """

    azimuth_node, azimuth_weight = grids.make_gauss_nodes(N_GAIN_AZIMUTH)
    gain = np.empty(np.size(cos_incidence))

    for i, cos_inc in enumerate(np.ravel(cos_incidence)):

        # polar coordinates about the star: g is the radius, split where the horizon starts and stops cutting the rings
        incidence, sin_inc = np.arccos(cos_inc), np.sqrt(max(1.0 - cos_inc**2, 0.0))
        cuts = np.unique(np.clip([0.0, 0.5 * np.pi - incidence, 0.5 * np.pi + incidence], 0.0, np.pi))
        panel_edges = np.unique(np.concatenate([grids.make_panel_edges(lower, upper, N_GAIN_PANELS)
                                                for lower, upper in zip(cuts[:-1], cuts[1:]) if upper > lower]))
        g, g_weight = grids.make_panel_nodes(panel_edges, N_GAIN_G)
        sin_g, cos_g = np.sin(g), np.cos(g)

        # azimuth at which each ring meets the horizon
        with np.errstate(divide="ignore", invalid="ignore"):
            cos_azimuth_max = np.where(sin_inc * sin_g > 0, -cos_inc * cos_g / (sin_inc * sin_g),
                                       np.where(cos_inc * cos_g >= 0, -1.0, 1.0))
        azimuth_max = np.arccos(np.clip(cos_azimuth_max, -1.0, 1.0))

        # integrate K over the part of each ring above the horizon
        azimuth = azimuth_max[:, None] * azimuth_node
        mu = np.maximum(cos_inc * cos_g[:, None] + sin_inc * sin_g[:, None] * np.cos(azimuth), 0.0)
        ring = 2 * azimuth_max * ((mu / (cos_inc + mu)) @ azimuth_weight)

        # then over the rings, with and without the surge
        without_surge = g_weight * sin_g * hapke_phase_function(g, b, c) * ring
        gain[i] = (without_surge @ (1.0 + B_S0 * shadow_hiding_function(g, h_S))) / without_surge.sum()

    return gain


def make_stellar_disk_nodes(alpha, theta_star, ld_u=0.0):
    """
    returns phase angles g and weights (sum 1) that average a function of g over the stellar disk seen from the planet,
    and the limb-darkened solid angle of the disk [sr]; ld_u: linear limb darkening
    """

    # rings of constant g about the observer's direction, split where they start leaving the disk
    lower, upper = max(alpha - theta_star, 0.0), alpha + theta_star
    panel_edges = grids.make_panel_edges(lower, upper, N_DISK_PANELS)
    if alpha < theta_star:
        panel_edges = np.unique(np.r_[grids.make_panel_edges(lower, theta_star - alpha, N_DISK_PANELS),
                                      grids.make_panel_edges(theta_star - alpha, upper, N_DISK_PANELS)])
    g, g_weight = grids.make_panel_nodes(panel_edges, N_DISK_G)
    sin_g, cos_g = np.sin(g), np.cos(g)

    # azimuth at which each ring leaves the disk
    if np.sin(alpha) > 0:
        cos_azimuth_max = (np.cos(theta_star) - cos_g * np.cos(alpha)) / (sin_g * np.sin(alpha))
        azimuth_max = np.arccos(np.clip(cos_azimuth_max, -1.0, 1.0))
    else:
        azimuth_max = np.where(g < theta_star, np.pi, 0.0)

    # limb-darkened brightness along each ring, from the squared distance to the disk's center in units of its radius
    azimuth_node, azimuth_weight = grids.make_gauss_nodes(N_DISK_AZIMUTH)
    azimuth = azimuth_max[:, None] * azimuth_node
    cos_from_center = cos_g[:, None] * np.cos(alpha) + sin_g[:, None] * np.sin(alpha) * np.cos(azimuth)
    radius_squared = (1.0 - np.clip(cos_from_center, -1.0, 1.0)**2) / np.sin(theta_star)**2
    brightness = 1.0 - ld_u * (1.0 - np.sqrt(np.clip(1.0 - radius_squared, 0.0, 1.0)))

    solid_angle = 2 * g_weight * sin_g * (azimuth_max * (brightness @ azimuth_weight))

    return g, solid_angle / solid_angle.sum(), solid_angle.sum()


# ---------------------------------------------------------------- single scattering of the beam
def pick_single_scattering(omega, tau_bottom, backscatter, cos_incidence):
    """
    returns what the exact single scattering out of the beam takes: the albedo (l) and the optical depth of the column
    (l) behind the scaled ones, and N_S (l, n), by which a surge that conserves energy divides it (1.0 if there is none)
    omega, tau_bottom: of the column (l); backscatter: from build_backscatter, None is isotropic scattering
    """

    if backscatter is None:
        return omega, tau_bottom, 1.0

    normalization = 1.0
    if backscatter["surge_gain_table"] is not None:
        M = np.interp(cos_incidence, *backscatter["surge_gain_table"])
        normalization = 1.0 + np.reshape(backscatter["B_S0"], (-1, 1)) * M[None, :]

    return backscatter["omega"], tau_bottom * backscatter["tau_scale"], normalization


# ---------------------------------------------------------------- setup for a run
def is_backscatter_on(params):
    """ tells whether any correction to the isotropic reflected light is on """

    surge = params["shoe_S0"] if params["shoe_B0"] is None else params["shoe_B0"]

    return bool(params["phase_b"] or params["cboe_B0"] or surge)


def calculate_contact_angle(params):
    """ returns the phase angle [rad] at first contact of the eclipse, sin(alpha) = (R_star + R_planet) / a; the orbit's alone """

    R_star, R_planet, a = params["Rstar"] * pc.R_SUN, params["Rp"] * pc.R_EARTH, params["a"] * pc.AU

    return np.arcsin(min((R_star + R_planet) / a, 1.0))


def check_eclipse(params):
    """
    warns if an eclipse spectrum is asked for, but at this inclination the star never covers the planet, or only part of
    it: depth is the flux of the whole planet, which the observed eclipse then doesn't show
    """

    if not params["return_eclipse"]:
        return

    R_star, R_planet, a = params["Rstar"] * pc.R_SUN, params["Rp"] * pc.R_EARTH, params["a"] * pc.AU
    closest_separation = a * np.cos(np.radians(params["inclination"]))
    if closest_separation >= R_star + R_planet:
        warnings.warn(f"the planet is never eclipsed at inclination = {params['inclination']:g} deg; the eclipse spectrum is still the flux "
                      "of the whole planet over the star's")
    elif closest_separation > R_star - R_planet:
        warnings.warn(f"the eclipse is grazing at inclination = {params['inclination']:g} deg: the star covers only part of the planet, and "
                      "the eclipse spectrum is the flux of the whole planet over the star's")


def calculate_eclipse_geometry(params):
    """
    returns alpha, the phase angle [rad] at which the eclipse spectrum sees the planet, by default that of first contact
    (calculate_contact_angle), else eclipse_phase_angle; and theta_star, the angular radius of the star [rad]
    """

    if params["eclipse_phase_angle"] is None:
        alpha = calculate_contact_angle(params)
    else:
        alpha = np.radians(float(params["eclipse_phase_angle"]))

    return alpha, np.arcsin(params["Rstar"] * pc.R_SUN / (params["a"] * pc.AU))


def build_backscatter(params, lam, omega_star, delta_star, alpha, theta_star):
    """
    builds the corrections to the reflected light on the wavelength grid, as a dict:
        omega, tau_scale                true single-scattering albedo, and true over scaled optical depth, tau / tau*
        single_scattering               <p (1 + B_S0 B_S)> over the stellar disk (_zero_phase: point star at g = 0)
        multiple_scattering             <1 + B_C0 B_C> over the stellar disk
        surge_gain_table                incidence cosines and M, with N_S = 1 + B_S0 M; None if the surge is additive
        b, c, B_S0, h_S, B_C0, h_C      parameters in use
    lam, delta_star [um]
    """

    # phase function, and the true albedo behind omega* for its asymmetry parameter
    b, c = pick_phase_parameters(params)
    asymmetry = -b * c
    omega_star = np.clip(omega_star, 0.0, MAX_OMEGA)
    omega = omega_star / (1.0 - asymmetry * (1.0 - omega_star))
    p_zero = float(hapke_phase_function(0.0, b, c))

    # amplitude and width of the shadow-hiding surge
    B_S0 = calculate_surge_amplitude(params, omega, p_zero)
    has_surge = bool(np.any(B_S0 > 0))
    h_S = params["shoe_h"]
    if has_surge and h_S is None:
        h_S = float(calculate_surge_width(params["porosity"], params["shoe_Y"]))
    if has_surge and not (h_S and h_S > 0):
        raise ValueError("the shadow-hiding surge needs a width shoe_h > 0 [rad], or shoe_h = None with a porosity")

    # what the surge must be divided by to conserve energy; N_S is linear in B_S0, so one table serves every wavelength
    surge_gain_table = None
    if has_surge and params["shoe_conserve"]:
        surge_gain_table = (SURGE_GAIN_COSINES, calculate_surge_gain(SURGE_GAIN_COSINES, b, c, 1.0, h_S) - 1.0)

    # amplitude and width of the coherent backscatter
    B_C0 = float(params["cboe_B0"])
    if params["cboe_h"] is None:
        h_C = lam * omega_star / (4 * np.pi * delta_star)
    else:
        h_C = np.full(lam.size, float(params["cboe_h"]))

    # then the averages at the observer's phase angle
    backscatter = dict(omega=omega, tau_scale=1.0 / (1.0 - omega * asymmetry), single_scattering_zero_phase=p_zero * (1.0 + B_S0),
                       surge_gain_table=surge_gain_table, b=b, c=c, B_S0=B_S0, h_S=h_S, B_C0=B_C0, h_C=h_C)
    backscatter["single_scattering"], backscatter["multiple_scattering"] = calculate_phase_averages(
        backscatter, alpha, theta_star, params["finite_star"], params["ld_u"])

    return backscatter


def calculate_phase_averages(backscatter, alpha, theta_star, finite_star=True, ld_u=0.0):
    """
    returns the single scattering <p (1 + B_S0 B_S)> and the multiple scattering <1 + B_C0 B_C> at phase angle alpha [rad],
    averaged over the stellar disk if finite_star; backscatter: from build_backscatter, for b, c and the surge parameters
    """

    b, c, B_S0, h_S, B_C0, h_C = (backscatter[key] for key in ("b", "c", "B_S0", "h_S", "B_C0", "h_C"))
    has_surge = bool(np.any(B_S0 > 0))

    # phase angles of the light: the stellar disk, or a point star
    if finite_star and theta_star > 0:
        g, g_weight, _ = make_stellar_disk_nodes(alpha, theta_star, ld_u)
    else:
        g, g_weight = np.array([alpha]), np.ones(1)

    # single scattering, averaged over those angles
    p = hapke_phase_function(g, b, c)
    mean_surge = float(g_weight @ (p * shadow_hiding_function(g, h_S))) if has_surge else 0.0
    single_scattering = float(g_weight @ p) + B_S0 * mean_surge

    # coherent backscatter, on the multiple scattering
    multiple_scattering = np.ones(h_C.size)
    if B_C0:
        multiple_scattering = 1.0 + B_C0 * (coherent_backscatter_function(g[None, :], h_C[:, None]) @ g_weight)

    return single_scattering, multiple_scattering


def build_backscatter_for_run(params, lam, omega_star, delta_star, alpha, theta_star):
    """ builds the corrections for the observer and, for the geometric albedo, for zero phase and a point star; None if all are off """

    if not is_backscatter_on(params):
        return None, None

    backscatter = build_backscatter(params, lam, omega_star, delta_star, alpha, theta_star)
    params_zero_phase = dict(params, eclipse_phase_angle=0.0, finite_star=False)
    backscatter_zero_phase = build_backscatter(params_zero_phase, lam, omega_star, delta_star, 0.0, theta_star)

    return backscatter, backscatter_zero_phase
