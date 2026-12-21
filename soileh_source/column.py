"""
radiative-conductive solver of one regolith column: two-stream equations with isotropic scattering, hemispheric mean 1/2,
or with exact_angles the exact angular solution for isotropic scattering
a fork of the RegolithColumn example of regolith_rt

symbols: U, D upward and downward diffuse flux [W m^-2 um^-1]; E = D at the top; B Planck function [W m^-2 sr^-1 um^-1]
         S starlight at the planet [W m^-2 um^-1]; tau optical depth; T temperature [K]
         mu_inc cosine of the beam's incidence angle on a column, which the code spells cos_incidence
array axes: l wavelength; i, j layers, counted from the top; n columns
suffixes: _lay at layer centers, _int at layer interfaces
"""

import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np

from soileh_source import phys_const as pc
from soileh_source import planck
from soileh_source.scattering import MAX_OMEGA, pick_single_scattering

# heating table
T_TABLE_MIN, T_TABLE_MAX = 15.0, 4000.0         # temperatures covered, in K

# Planck function tabulated in temperature, for the light that the facets exchange (RegolithResponse.sum_thermal_flux)
N_PLANCK_T = 1000                               # temperatures in it, over the range of the heating table

# depth grid
N_BISECTIONS = 200                              # steps of the bisection for the growth factor of the layers
LOG_GROWTH_MIN, LOG_GROWTH_MAX = -30.0, np.log(2.0)    # its bracket, in log(growth - 1)
DEPTH_TOLERANCE = 1e-6                          # largest relative difference between the depth built and the depth asked for

BLACKBODY_DELTA_STAR = 1.0                      # [um] extinction length of the medium that stands for a blackbody

# depth of the column
DEPTH_MARGIN = 5.0                              # depth in diffusion lengths delta* / (2 sqrt(1 - omega*)) that diffuse light needs
AUTO_Z_MAX_MULT_MIN = 20.0                      # least depth, in the largest delta*, that z_max_mult = None picks
MIN_ONE_MINUS_OMEGA = 1e-6
MAX_BEAM_LEAK = 1e-3                            # largest share of a vertical beam through the bottom that passes without a warning

# memory of each array (l, interface, interface) that holds one block of wavelengths while the response is built
BLOCK_BYTES = 2.0e8

# number of layers that n_layers = None picks: the layers may thicken by at most this times sqrt(1 - omega*) per layer, which
# keeps the absorptivity of a deep column with exact angles within about 1%
MAX_GROWTH_PER_ROOT = 0.55
N_LAYERS_MIN, N_LAYERS_MAX = 80, 320

# Newton iteration for the temperatures
NEWTON_TOLERANCE = 1e-7                         # largest residual, relative to the column's total heating
N_NEWTON_MAX = 200
MAX_NEWTON_STEP = 0.2                           # largest change per step, relative to T


class ConvergenceWarning(UserWarning):
    """ warns of a solution that didn't converge or left the tabulated range; an error with the parameter strict """


class DepthWarning(UserWarning):
    """ warns of a depth grid that is too shallow or too coarse for the optics """


def calculate_diffuse_depth(omega_star, delta_star):
    """
    returns the column depth, in units of the largest delta*, that diffuse light needs at the wavelength where it reaches
    deepest: DEPTH_MARGIN diffusion lengths delta* / (2 sqrt(1 - omega*))
    """

    diffusion_length = delta_star / (2 * np.sqrt(np.clip(1 - omega_star, MIN_ONE_MINUS_OMEGA, None)))

    return float(DEPTH_MARGIN * diffusion_length.max() / delta_star.max())


def calculate_z_max_mult(omega_star, delta_star):
    """
    returns the column depth, in units of the largest delta*, that z_max_mult = None picks: thick to diffuse light at
    every wavelength (calculate_diffuse_depth), and at least AUTO_Z_MAX_MULT_MIN
    """

    return float(max(AUTO_Z_MAX_MULT_MIN, calculate_diffuse_depth(omega_star, delta_star)))


def calculate_n_layers_needed(omega_star, delta_star, dz_top_frac, z_max_mult):
    """
    returns the number of layers that keeps each at most 1 + MAX_GROWTH_PER_ROOT sqrt(1 - max omega*) times as thick as
    the one above it: bright optics need finer layers at depth
    """

    max_growth = MAX_GROWTH_PER_ROOT * np.sqrt(max(1 - np.max(omega_star), MIN_ONE_MINUS_OMEGA))
    depth_over_top = z_max_mult * np.max(delta_star) / (dz_top_frac * np.min(delta_star))

    return int(np.ceil(np.log1p(depth_over_top * max_growth) / np.log1p(max_growth)))


def calculate_n_layers(omega_star, delta_star, dz_top_frac, z_max_mult):
    """
    returns the number of layers that n_layers = None picks: the number needed, within N_LAYERS_MIN to N_LAYERS_MAX and
    no more than layers of the top one's thickness would take
    """

    n_layers = np.clip(calculate_n_layers_needed(omega_star, delta_star, dz_top_frac, z_max_mult), N_LAYERS_MIN, N_LAYERS_MAX)
    depth_over_top = z_max_mult * np.max(delta_star) / (dz_top_frac * np.min(delta_star))

    return int(max(min(n_layers, np.floor(depth_over_top)), 1))


def check_depth_grid(dz_top, z_max, n_layers):
    """ raises an error if n_layers layers that thicken downward by a factor of 1 to 3 can't add up to z_max, both in m """

    max_growth = 1.0 + np.exp(LOG_GROWTH_MAX)
    shallowest = n_layers * dz_top
    deepest = dz_top * np.expm1(n_layers * np.log(max_growth)) / (max_growth - 1)
    if z_max < shallowest * (1 - DEPTH_TOLERANCE):
        raise ValueError(f"{n_layers} layers no thinner than the top one reach {shallowest / z_max:.3g} times the depth asked "
                         "for; lower n_layers or dz_top_frac, or raise z_max_mult (n_layers = None picks a number that fits)")
    if z_max > deepest * (1 + DEPTH_TOLERANCE):
        raise ValueError(f"{n_layers} layers that thicken by at most a factor of {max_growth:g} reach {deepest / z_max:.3g} "
                         "of the depth asked for; raise n_layers or dz_top_frac, or lower z_max_mult")


def calculate_layer_growth(dz_top, z_max, n_layers):
    """ returns r such that n_layers layers of thickness dz_top r^i add up to z_max, dz_top and z_max in m """

    check_depth_grid(dz_top, z_max, n_layers)

    lower, upper = LOG_GROWTH_MIN, LOG_GROWTH_MAX
    for _ in range(N_BISECTIONS):
        growth = 1.0 + np.exp(0.5 * (lower + upper))
        if dz_top * np.expm1(n_layers * np.log(growth)) / (growth - 1) > z_max:
            upper = np.log(growth - 1)
        else:
            lower = np.log(growth - 1)

    return growth


@dataclass
class ExitResponse:
    """
    the intensity leaving the top of a column along each exit cosine e, per unit source (RegolithResponse.calculate_exit_response)
        emitted_per_B       per unit B_j of emission in layer j, with what the layers scatter of it, (l, e, j)
        scattered_per_B     per unit B_j of light scattered out of the beam in layer j, (l, e, j)
        scattered_per_E     per unit diffuse flux E from above, (l, e)
    """

    emitted_per_B: np.ndarray
    scattered_per_B: np.ndarray
    scattered_per_E: np.ndarray


@dataclass
class UniformBeam:
    """
    what starlight S does in a column whose optical depths are the same at every wavelength, where the beam's flux at
    the interfaces is S (l) times one profile in depth, and its source B_eq (l, j, n) is spectrum (l) times a profile
    (j, n) (RegolithResponse.build_uniform_beam)
        spectrum    omega S / [4 pi (1 - omega)], (l)
        heating     flux that layer i absorbs per unit profile in layer j [W m^-2], (i, j)
        power       S summed over wavelength [W m^-2]
    """

    spectrum: np.ndarray
    heating: np.ndarray
    power: float


@dataclass
class BeamSource:
    """
    the equivalent source B_eq (l, j, n) of the direct beam in lit columns: the array itself (full), or where the optical
    depths are the same at every wavelength its two factors, spectrum (l) and profile (j, n), without the array
    """

    full: Optional[np.ndarray] = None
    spectrum: Optional[np.ndarray] = None
    profile: Optional[np.ndarray] = None

    def expand(self):
        """ returns B_eq as one array (l, j, n) """

        if self.full is not None:
            return self.full

        return self.spectrum[:, None, None] * self.profile


class RegolithResponse:
    """
    stores the linear radiative response of a column: the fluxes and the heating per unit source, and the heating
    tabulated in temperature; it depends on the optics, the grids, k_cond and the treatment of angles only, so all facets share it
    lam, dlam [um]; omega_star, delta_star [um]: single-scattering albedo and extinction length (l); k_cond [W m^-1 K^-1]
    n_layers layers thicken downward, from dz_top_frac times the smallest delta* to a depth of z_max_mult times the largest
    n_T: temperatures in the heating table; exact_angles: the radiation exact in angle instead of two-stream
    """

    def __init__(self, lam, dlam, omega_star, delta_star, k_cond, n_layers=80, dz_top_frac=0.05, z_max_mult=10.0, n_T=200,
                 exact_angles=False):

        check_optics(lam, omega_star, delta_star)
        self.lam, self.dlam, self.n_layers = lam, dlam, int(n_layers)    # [um], [um]
        self.exact_angles = bool(exact_angles)

        # what the response is built from, for check_response and for a run that takes its optics from the response
        self.omega_star, self.delta_star = np.array(omega_star, dtype=float), np.array(delta_star, dtype=float)
        self.k_cond = float(k_cond)
        self.dz_top_frac, self.z_max_mult = float(dz_top_frac), float(z_max_mult)

        self.build_depth_grid(delta_star, dz_top_frac, z_max_mult)
        self.calculate_optical_depths(omega_star, delta_star)
        self.check_depth()
        if self.exact_angles:
            absorption_per_B = self.calculate_exact_responses()
        else:
            absorption_per_B = self.calculate_source_responses()
        self.tabulate_heating(absorption_per_B, n_T)
        self.tabulate_planck()
        self.build_conduction_matrix(k_cond)

    # ------------------------------------------------------------ setup
    def build_depth_grid(self, delta_star, dz_top_frac, z_max_mult):
        """ builds layers that thicken downward, from a fraction of the smallest delta* [um] to a multiple of the largest """

        delta_star_m = delta_star * pc.MICRON
        dz_top, z_max = dz_top_frac * delta_star_m.min(), z_max_mult * delta_star_m.max()
        growth = calculate_layer_growth(dz_top, z_max, self.n_layers)

        self.dz = dz_top * growth ** np.arange(self.n_layers)            # [m]
        self.z_int = np.concatenate([[0.0], np.cumsum(self.dz)])         # [m]
        self.z_lay = 0.5 * (self.z_int[1:] + self.z_int[:-1])            # [m]
        if abs(self.z_int[-1] - z_max) > DEPTH_TOLERANCE * z_max:
            raise ValueError(f"the depth grid reaches {self.z_int[-1] / z_max:.6g} times the depth asked for")

    def calculate_optical_depths(self, omega_star, delta_star):
        """ calculates the optical depths (l, i) and the albedo omega of the isotropic scatterers """

        self.omega = np.clip(omega_star, 0.0, MAX_OMEGA)
        self.one_minus_omega = 1.0 - self.omega

        self.delta_tau = self.dz[None, :] / (delta_star * pc.MICRON)[:, None]
        self.tau_int = np.concatenate([np.zeros((self.lam.size, 1)), np.cumsum(self.delta_tau, 1)], 1)

        # one extinction length at every wavelength: the direct beam and the E3 integrals are then worked out once
        self.uniform_depths = bool(np.all(self.tau_int == self.tau_int[0]))

    def check_depth(self):
        """
        warns if the column is too shallow for diffuse light, which the closed bottom then reflects back, or for the
        direct beam, or if its layers are too coarse; keeps the number of layers needed and the beam's leak
        """

        needed = calculate_diffuse_depth(self.omega, self.delta_star)
        if self.z_max_mult < needed:
            diffusion_length = self.delta_star / (2 * np.sqrt(np.clip(self.one_minus_omega, MIN_ONE_MINUS_OMEGA, None)))
            warnings.warn(f"column depth z_max_mult = {self.z_max_mult:g} is shallow for these optics: diffuse light needs "
                          f"{needed:.3g} (set by {self.lam[np.argmax(diffusion_length)]:.3g} um); z_max_mult = None picks "
                          "a depth that is enough", DepthWarning)

        # share of a vertical beam that leaves through the bottom, where the column is thinnest
        thinnest = np.argmin(self.tau_int[:, -1])
        self.beam_leak = float(np.exp(-self.tau_int[thinnest, -1]))
        if self.beam_leak > MAX_BEAM_LEAK:
            warnings.warn(f"column depth z_max_mult = {self.z_max_mult:g} lets {self.beam_leak:.1e} of a vertical beam through "
                          f"the bottom at {self.lam[thinnest]:.3g} um", DepthWarning)

        # with exact angles, layers that thicken too fast at depth misjudge the absorption of bright optics
        self.n_layers_needed = calculate_n_layers_needed(self.omega, self.delta_star, self.dz_top_frac, self.z_max_mult)
        if self.exact_angles and self.n_layers < self.n_layers_needed:
            advice = ("n_layers = None picks that" if self.n_layers_needed <= N_LAYERS_MAX
                      else f"more than the {N_LAYERS_MAX} that n_layers = None goes up to, so check the convergence with n_layers")
            warnings.warn(f"n_layers = {self.n_layers} is coarse for optics this bright at this depth: {self.n_layers_needed} "
                          f"keep the absorptivity within about 1%; {advice}", DepthWarning)

    def calculate_layer_coefficients(self):
        """ returns the exact two-stream reflection, transmission and emission of each layer (l, i) """

        eigenvalue = 2.0 * np.sqrt(self.one_minus_omega)[:, None]
        R_infinity = (self.omega / (2.0 - self.omega + eigenvalue[:, 0]))[:, None]      # of an infinitely deep layer
        attenuation = np.exp(-eigenvalue * self.delta_tau)
        denominator = 1.0 - R_infinity**2 * attenuation**2

        reflection = R_infinity * (1 - attenuation**2) / denominator
        transmission = (1 - R_infinity**2) * attenuation / denominator
        emission = (1 - R_infinity) * (-np.expm1(-eigenvalue * self.delta_tau)) / (1 + R_infinity * attenuation)

        return reflection, transmission, emission

    def solve_two_stream(self, block=slice(None)):
        """
        solves the two-stream equations for a unit source in each layer (B_j = 1) and for a unit flux from above (E = 1)
        returns the fluxes [U_0 .. U_N, D_0 .. D_N] at the N + 1 interfaces as (l, interface, source), with E last
        block: the wavelengths to solve, all by default
        """

        reflection, transmission, emission = [coefficient[block] for coefficient in self.calculate_layer_coefficients()]
        n_lam, N = reflection.shape[0], self.n_layers
        n_fluxes = 2 * N + 2

        # columns of U and D in the matrix, and the two rows of each layer
        layer = np.arange(N)
        U, D = np.arange(N + 1), N + 1 + np.arange(N + 1)
        row_up, row_down = 1 + 2 * layer, 2 + 2 * layer

        # each layer reflects, transmits and emits; E enters at the top, and the net flux at the bottom is zero
        matrix = np.zeros((n_lam, n_fluxes, n_fluxes))
        matrix[:, 0, D[0]] = 1.0
        matrix[:, row_up, U[layer]] = 1.0
        matrix[:, row_up, D[layer]] = -reflection
        matrix[:, row_up, U[layer + 1]] = -transmission
        matrix[:, row_down, D[layer + 1]] = 1.0
        matrix[:, row_down, D[layer]] = -transmission
        matrix[:, row_down, U[layer + 1]] = -reflection
        matrix[:, n_fluxes - 1, U[N]] = 1.0
        matrix[:, n_fluxes - 1, D[N]] = -1.0

        # right-hand sides: one per layer source, and one for E
        sources = np.zeros((n_lam, n_fluxes, N + 1))
        sources[:, row_up, layer] = np.pi * emission
        sources[:, row_down, layer] = np.pi * emission
        sources[:, 0, N] = 1.0

        return np.linalg.solve(matrix, sources)

    def calculate_absorption(self, fluxes):
        """ returns the flux absorbed in each layer, the convergence of the net downward flux """

        N = self.n_layers
        net_down = fluxes[:, N + 1:] - fluxes[:, :N + 1]

        return net_down[:, :-1] - net_down[:, 1:]

    def calculate_scattering_source(self, fluxes, block=slice(None)):
        """
        returns the scattered source omega J of each layer, J: mean intensity, averaged over the layer's interfaces
        block: the wavelengths that fluxes are of, all by default
        """

        N = self.n_layers
        sum_of_streams = fluxes[:, :N + 1] + fluxes[:, N + 1:]
        omega_over_4pi = (self.omega[block] / (4 * np.pi)).reshape((-1,) + (1,) * (fluxes.ndim - 1))

        return omega_over_4pi * (sum_of_streams[:, :-1] + sum_of_streams[:, 1:])

    def calculate_source_responses(self):
        """
        calculates what a unit B_j and a unit E do to the column from the two-stream fluxes; returns the absorption per
        B_j, (l, i, j)
        """

        n_lam, N = self.lam.size, self.n_layers

        # what the wavelengths fill, a block of them at a time so that the matrices of the solve stay small
        absorption_per_B, self.scattering_per_B = np.empty((n_lam, N, N)), np.empty((n_lam, N, N))
        self.heating_per_E, self.scattering_per_E = np.empty((n_lam, N)), np.empty((n_lam, N))
        self.U_top_per_B, self.U_bottom_per_B = np.empty((n_lam, N)), np.empty((n_lam, N))
        self.R_diffuse, self.U_bottom_per_E = np.empty(n_lam), np.empty(n_lam)
        n_block = max(1, int(BLOCK_BYTES / (8 * (2 * N + 2)**2)))

        for first in range(0, n_lam, n_block):
            block = slice(first, first + n_block)
            flux_per_source = self.solve_two_stream(block)
            flux_per_B, flux_per_E = flux_per_source[:, :, :N], flux_per_source[:, :, N]

            # absorption, integrated over each wavelength bin
            absorption_per_B[block] = self.calculate_absorption(flux_per_B) * self.dlam[block, None, None]
            self.heating_per_E[block] = self.calculate_absorption(flux_per_E) * self.dlam[block, None]

            # upward flux at the top and at the bottom; R_diffuse is the reflectance for diffuse light
            self.U_top_per_B[block], self.U_bottom_per_B[block] = flux_per_B[:, 0, :], flux_per_B[:, N, :]
            self.R_diffuse[block], self.U_bottom_per_E[block] = flux_per_E[:, 0], flux_per_E[:, N]

            # scattered source in each layer
            self.scattering_per_B[block] = self.calculate_scattering_source(flux_per_B, block)
            self.scattering_per_E[block] = self.calculate_scattering_source(flux_per_E, block)
            del flux_per_source, flux_per_B, flux_per_E

        # the heating also as one matrix (i, l j), for the sum over l and j
        self.heating_matrix = absorption_per_B.transpose(1, 0, 2).reshape(N, n_lam * N).copy()

        return absorption_per_B

    def calculate_exact_responses(self):
        """
        calculates what a unit B_j and a unit E do to the column, as calculate_source_responses, with the radiation field
        exact in angle; returns the absorption per B_j, (l, i, j)
        the mean intensity in layer i from a unit source in layer j (Lambda) comes from E3 of the distances between the layers'
        interfaces, and the zero net flux at the bottom is a mirror; the source S = (1 - omega) B + omega J then solves
        (1 - omega Lambda) S = (1 - omega) B
        """

        from scipy.special import expn                                   # only here, so that soileh needs scipy only for this

        n_lam, N = self.lam.size, self.n_layers
        identity = np.eye(N)

        def combine(E3):
            """ returns E3(i+1, j) - E3(i+1, j+1) - E3(i, j) + E3(i, j+1), (l, i, j) """
            return E3[:, 1:, :-1] - E3[:, 1:, 1:] - E3[:, :-1, :-1] + E3[:, :-1, 1:]

        # what the wavelengths fill, a block of them at a time so that the arrays in between stay small
        absorption_per_B, self.scattering_per_B = np.empty((n_lam, N, N)), np.empty((n_lam, N, N))
        self.heating_per_E, self.scattering_per_E = np.empty((n_lam, N)), np.empty((n_lam, N))
        self.U_top_per_B, self.U_bottom_per_B = np.empty((n_lam, N)), np.empty((n_lam, N))
        self.R_diffuse, self.U_bottom_per_E = np.empty(n_lam), np.empty(n_lam)
        n_block = max(1, int(BLOCK_BYTES / (8 * (N + 1)**2)))

        for first in range(0, n_lam, n_block):
            block = slice(first, first + n_block)
            tau, dtau, omega = self.tau_int[block], self.delta_tau[block], self.omega[block, None]

            # E3 of the optical distance between interfaces a and b, straight and by way of the mirror at the bottom, (l, a, b);
            # where the optical depths are the same at every wavelength, those of one stand for all
            distance = tau[:1] if self.uniform_depths else tau
            shape = (tau.shape[0], N + 1, N + 1)
            straight = np.broadcast_to(expn(3, np.abs(distance[:, :, None] - distance[:, None, :])), shape)
            mirrored = np.broadcast_to(expn(3, 2 * distance[:, -1:, None] - distance[:, :, None] - distance[:, None, :]), shape)

            # mean intensity in each layer per unit source in each layer, and per unit diffuse flux E from above
            Lambda = (combine(straight) - combine(mirrored)) / (2 * dtau[:, :, None]) + identity
            top_weight = straight[:, 0, :-1] - straight[:, 0, 1:] + mirrored[:, 0, 1:] - mirrored[:, 0, :-1]      # (l, i)
            bottom_weight = straight[:, N, 1:] - straight[:, N, :-1]
            J_incident = top_weight / (2 * np.pi * dtau)
            del straight, mirrored                                       # large; frees memory for the solve

            # sources S = (1 - omega) B + omega J, for a unit B_j and for a unit E
            matrix = identity - omega[:, :, None] * Lambda
            S_per_B = np.linalg.solve(matrix, (1 - omega)[:, :, None] * identity)                       # (l, i, j)
            S_per_E = np.linalg.solve(matrix, (omega * J_incident)[:, :, None])[:, :, 0]                # (l, i)
            del matrix
            J_per_B = Lambda @ S_per_B
            J_per_E = J_incident + (Lambda @ S_per_E[:, :, None])[:, :, 0]
            del Lambda

            # heating 4 pi (1 - omega) dtau (J - B), integrated over each wavelength bin
            absorption = 4 * np.pi * (1 - omega) * dtau
            absorption_per_B[block] = absorption[:, :, None] * (J_per_B - identity) * self.dlam[block, None, None]
            self.heating_per_E[block] = absorption * J_per_E * self.dlam[block, None]
            del J_per_B

            # fluxes up out of the top and down onto the bottom: 2 pi sum of S times the E3 weights, and E's own share
            self.U_top_per_B[block] = 2 * np.pi * np.einsum("li,lij->lj", top_weight, S_per_B)
            self.U_bottom_per_B[block] = 2 * np.pi * np.einsum("li,lij->lj", bottom_weight, S_per_B)
            self.R_diffuse[block] = 2 * np.pi * np.sum(top_weight * S_per_E, axis=1) + 2 * expn(3, 2 * tau[:, -1])
            self.U_bottom_per_E[block] = 2 * np.pi * np.sum(bottom_weight * S_per_E, axis=1) + 2 * expn(3, tau[:, -1])

            # scattered source in each layer
            self.scattering_per_B[block] = S_per_B - (1 - omega)[:, :, None] * identity
            self.scattering_per_E[block] = S_per_E
            del S_per_B

        # the heating also as one matrix (i, l j), for the sum over l and j
        self.heating_matrix = absorption_per_B.transpose(1, 0, 2).reshape(N, n_lam * N).copy()

        return absorption_per_B

    def tabulate_heating(self, absorption_per_B, n_T):
        """ tabulates sum_l absorption_per_B B_l(T), the heating of layer i by layer j, and its slope in T as (j, T, i) """

        N = self.n_layers
        self.T_table = np.geomspace(T_TABLE_MIN, T_TABLE_MAX, n_T)
        B, dB_dT = planck.calculate_planck_and_derivative(self.lam, self.T_table)

        absorption_by_source = absorption_per_B.transpose(2, 1, 0).copy()                                # (j, i, l)
        self.heating_table, self.heating_slope_table = np.empty((N, n_T, N)), np.empty((N, n_T, N))
        for j in range(N):
            self.heating_table[j] = (absorption_by_source[j] @ B).T
            self.heating_slope_table[j] = (absorption_by_source[j] @ dB_dT).T

    def tabulate_planck(self):
        """ tabulates the Planck function and its slope in temperature, (T, l) each, for sum_thermal_flux """

        self.planck_T = np.geomspace(T_TABLE_MIN, T_TABLE_MAX, N_PLANCK_T)
        B, dB_dT = planck.calculate_planck_and_derivative(self.lam, self.planck_T)
        self.planck_table, self.planck_slope_table = np.ascontiguousarray(B.T), np.ascontiguousarray(dB_dT.T)

    def build_conduction_matrix(self, k_cond):
        """ builds K_cond [W m^-2 K^-1], so that K_cond T is the conductive heating of the layers; k_cond [W m^-1 K^-1] """

        N = self.n_layers
        conductance = k_cond / np.diff(self.z_lay)
        upper, lower = np.arange(N - 1), np.arange(1, N)

        self.K_cond = np.zeros((N, N))
        self.K_cond[upper, upper] -= conductance
        self.K_cond[upper, lower] += conductance
        self.K_cond[lower, lower] -= conductance
        self.K_cond[lower, upper] += conductance

    # ------------------------------------------------------------ response to starlight and temperature
    def calculate_beam_response(self, cos_incidence, S, beam_weights=None):
        """
        returns what the direct beam S does in lit columns: the equivalent source B_eq (l, j, n), the absorbed flux per
        layer (i, n), the flux scattered out of the top (l, n) and the flux lost through the bottom (n)
        B_eq: the Planck function whose emission would equal the light that each layer scatters out of the beam
        beam_weights: for several beams per column, e.g. from a stellar disk, with cos_incidence then (n, beams) too
        """

        # direct flux at the interfaces, and what each layer removes from it
        F_beam = self.calculate_beam_flux(cos_incidence, S, beam_weights)
        removed = F_beam[:, :-1] - F_beam[:, 1:]

        B_eq = self.calculate_beam_source(cos_incidence, S, beam_weights, removed)
        heating = (self.heating_matrix @ B_eq.reshape(self.lam.size * self.n_layers, cos_incidence.shape[0])
                   + np.sum(removed * self.dlam[:, None, None], 0))
        U_top = self.calculate_thermal_flux(B_eq)
        bottom_leak = np.sum(F_beam[:, -1, :] * self.dlam[:, None], 0)

        return B_eq, heating, U_top, bottom_leak

    def build_uniform_beam(self, S):
        """
        returns the UniformBeam of starlight S, for a column whose optical depths are the same at every wavelength
        (uniform_depths); it depends on S and the response alone, so the disk points of a run share it
        """

        N = self.n_layers
        spectrum = self.omega / (4 * np.pi * self.one_minus_omega) * S
        heating = np.einsum("ilj,l->ij", self.heating_matrix.reshape(N, self.lam.size, N), spectrum)

        return UniformBeam(spectrum=spectrum, heating=heating, power=float(S @ self.dlam))

    def calculate_beam_attenuation(self, cos_incidence, beam_weights=None):
        """
        returns the direct flux at the interfaces of lit columns per unit starlight, (i + 1, n), the same at every
        wavelength: sum over a column's beams of weight mu_inc exp(-tau / mu_inc); needs uniform_depths
        arguments as calculate_beam_response
        """

        tau = self.tau_int[0]
        if beam_weights is None:
            return cos_incidence * np.exp(-tau[:, None] / cos_incidence)

        # a beam without weight is left out, whatever its cosine
        used = beam_weights != 0
        cosine = np.where(used, cos_incidence, 1.0)

        return np.einsum("nb,nbi->in", np.where(used, beam_weights * cosine, 0.0), np.exp(-tau / cosine[:, :, None]))

    def calculate_uniform_beam_response(self, cos_incidence, uniform_beam, beam_weights=None):
        """
        returns what the direct beam does in lit columns whose optical depths are the same at every wavelength, as
        calculate_beam_response does without building anything by wavelength, layer and column: the profile (j, n) of
        the BeamSource whose spectrum is uniform_beam's, the absorbed flux per layer (i, n), the flux scattered out of
        the top (l, n) and the flux lost through the bottom (n)
        uniform_beam: build_uniform_beam of the starlight; other arguments as calculate_beam_response
        """

        # direct flux at the interfaces over S, and what each layer removes from it
        attenuation = self.calculate_beam_attenuation(cos_incidence, beam_weights)
        removed = attenuation[:-1] - attenuation[1:]

        profile = removed / self.delta_tau[0][:, None]
        heating = uniform_beam.heating @ profile + uniform_beam.power * removed
        U_top = uniform_beam.spectrum[:, None] * (self.U_top_per_B @ profile)
        bottom_leak = uniform_beam.power * attenuation[-1]

        return profile, heating, U_top, bottom_leak

    def calculate_beam_flux(self, cos_incidence, S, beam_weights=None):
        """ returns the direct flux of the beam S at the interfaces of lit columns (l, i + 1, n); arguments as calculate_beam_response """

        if beam_weights is None:
            return cos_incidence * S[:, None, None] * np.exp(-self.tau_int[:, :, None] / cos_incidence)

        # several beams per column: add them one at a time, in one buffer (n, l, i + 1), whose columns come first so that
        # the columns a beam meets at the same cosine, e.g. the levels of one bin under a stellar disk, share its
        # attenuation at the cost of a copy
        F_beam = np.zeros((cos_incidence.shape[0], self.lam.size, self.n_layers + 1))
        minus_tau = -self.tau_int[None, :, :]
        for cosine, weight in zip(cos_incidence.T, beam_weights.T):
            lit = np.flatnonzero(weight)
            if lit.size:
                distinct, cosine_index = np.unique(cosine[lit], return_inverse=True)
                attenuated = np.exp(minus_tau / distinct[:, None, None])[cosine_index]
                attenuated *= (weight * cosine)[lit][:, None, None] * S[None, :, None]
                F_beam[lit] += attenuated

        return np.ascontiguousarray(F_beam.transpose(1, 2, 0))

    def calculate_beam_source(self, cos_incidence, S, beam_weights=None, removed=None):
        """
        returns the equivalent source B_eq (l, j, n) of the direct beam in lit columns, as calculate_beam_response
        removed: what each layer removes from the beam (l, j, n), if at hand
        """

        if removed is None:
            F_beam = self.calculate_beam_flux(cos_incidence, S, beam_weights)
            removed = F_beam[:, :-1] - F_beam[:, 1:]

        return (self.omega / (4 * np.pi * self.one_minus_omega))[:, None, None] * removed / self.delta_tau[:, :, None]

    def calculate_thermal_flux(self, B):
        """ returns the upward flux at the top (l, n) of columns with sources B (l, j, n) """

        return (self.U_top_per_B[:, None, :] @ B)[:, 0, :]

    def sum_thermal_flux(self, T_lay, weight):
        """
        returns the thermal flux out of the tops of columns at temperatures T_lay (j, n), summed over the columns with
        weight (n): calculate_thermal_flux(B(T_lay)) @ weight, (l), with the Planck function interpolated in temperature
        from its table by cubic Hermite polynomials, as interpolate_heating does for the heating, so that nothing is
        built by wavelength, layer and column; temperatures beyond the table take its ends, and a sum that the
        interpolation leaves below zero, far out in the Wien tail, is zero
        """

        # position t in [0, 1] between the two nearest temperatures of the table
        table_T = self.planck_T
        T = np.clip(T_lay, table_T[0], table_T[-1])
        k = np.clip((np.log(T / table_T[0]) / np.log(table_T[1] / table_T[0])).astype(int), 0, table_T.size - 2)
        dT = table_T[k + 1] - table_T[k]
        t = (T - table_T[k]) / dT

        # the four Hermite polynomials of every column, weighted and added up by layer and table temperature, (j, T),
        # over the table temperatures that the columns reach
        first, n_used = k.min(), k.max() - k.min() + 2
        index = (np.arange(self.n_layers)[:, None] * n_used + (k - first)).ravel()

        def add_up(offset, polynomial):
            """ returns the weighted sum over columns of a polynomial (j, n) at the table temperature k + offset, (j, T) """
            return np.bincount(index + offset, weights=(weight * polynomial).ravel(),
                               minlength=self.n_layers * n_used).reshape(self.n_layers, n_used)

        of_values = add_up(0, (1 + 2 * t) * (1 - t)**2) + add_up(1, t**2 * (3 - 2 * t))
        of_slopes = add_up(0, t * (1 - t)**2 * dT) + add_up(1, t**2 * (t - 1) * dT)
        used = slice(first, first + n_used)
        B_sum = of_values @ self.planck_table[used] + of_slopes @ self.planck_slope_table[used]          # (j, l)

        return np.maximum(np.einsum("lj,jl->l", self.U_top_per_B, B_sum), 0.0)

    def interpolate_heating(self, T_lay):
        """
        interpolates the radiative heating of each layer (i, n) at temperatures T_lay (j, n) from the table, with cubic
        Hermite polynomials, and returns it with its derivative with respect to T_j, (j, n, i)
        """

        # position t in [0, 1] between the two nearest temperatures of the table
        T_table = self.T_table
        k = (np.log(T_lay / T_table[0]) / np.log(T_table[1] / T_table[0])).astype(int)
        k = np.clip(k, 0, T_table.size - 2)
        dT = (T_table[k + 1] - T_table[k])[:, :, None]
        t = (T_lay - T_table[k])[:, :, None] / dT

        # values and slopes of the table there, (j, n, i): copies, which the sums below reuse instead of making new arrays
        j = np.arange(self.n_layers)[:, None]
        value_0, value_1 = self.heating_table[j, k], self.heating_table[j, k + 1]
        slope_0, slope_1 = self.heating_slope_table[j, k], self.heating_slope_table[j, k + 1]

        # what the derivative takes of the values, before they are reused
        derivative = value_0 - value_1

        # heating: the four terms of the Hermite polynomial, added up in the first
        heating = value_0
        heating *= (1 + 2 * t) * (1 - t)**2
        heating += t * (1 - t)**2 * dT * slope_0
        value_1 *= t**2 * (3 - 2 * t)
        heating += value_1
        heating += t**2 * (t - 1) * dT * slope_1

        # its derivative: three terms, added up in the difference of the values
        derivative *= 6 * t * (t - 1) / dT
        slope_0 *= 3 * t**2 - 4 * t + 1
        derivative += slope_0
        slope_1 *= 3 * t**2 - 2 * t
        derivative += slope_1

        return heating.sum(axis=0).T, derivative

    def solve_temperature(self, heating, T_guess, *, lateral_conductance=None, mean_heating=None, return_residual=False):
        """
        solves radiative heating(T) + heating + K_cond T = 0 for every column at once with Newton's method
        heating: from the starlight, other facets and the interior [W m^-2], (i, n); T_guess [K], (i, n)
        lateral_conductance: of each layer to the mean column (lateral.py) [W m^-2 K^-1], (i): each layer also loses that
        times its T, and heating includes what the mean column sends back
        mean_heating: with it, what the columns are heated with from outside, on average [W m^-2]; what neighbors exchange
        can exceed that by orders of magnitude, so a residual is measured against it where a column's heating is larger
        return_residual: also returns the largest residual left in any column, relative to the column's heating
        """

        conduction = self.K_cond if lateral_conductance is None else self.K_cond - np.diag(lateral_conductance)
        T_lay, total_heating = T_guess.copy(), heating.sum(axis=0)
        n_broken, max_residual = np.count_nonzero(~np.isfinite(total_heating)), 0.0
        relative_residual = np.zeros(total_heating.size)                 # of each column, as it stood when the column was left

        # what a residual is measured against, in each column
        heating_scale = total_heating if mean_heating is None else np.minimum(total_heating, mean_heating)

        # an unheated column has no equilibrium above the table's floor, so it keeps its guess
        active = np.flatnonzero(total_heating > 0)

        for _ in range(N_NEWTON_MAX):

            # drop the columns that have converged
            radiative, derivative = self.interpolate_heating(T_lay[:, active])
            residual = radiative + heating[:, active] + conduction @ T_lay[:, active]
            largest = np.max(np.abs(residual), axis=0)
            broken = ~np.isfinite(largest)
            unconverged = ~(largest < NEWTON_TOLERANCE * heating_scale[active]) & ~broken
            n_broken += np.count_nonzero(broken)
            relative_residual[active] = np.where(broken, 0.0, largest / heating_scale[active])
            max_residual = float(relative_residual.max(initial=0.0))
            if not unconverged.any():
                break
            active, residual = active[unconverged], residual[:, unconverged]

            # take one limited step in the others
            jacobian = derivative[:, unconverged].transpose(1, 2, 0) + conduction              # (n, i, j)
            step = np.linalg.solve(jacobian, -residual.T[:, :, None])[:, :, 0].T
            max_step = MAX_NEWTON_STEP * T_lay[:, active]
            T_lay[:, active] += np.clip(step, -max_step, max_step)

        else:
            warnings.warn(f"Newton not converged in {active.size} column(s) (max|res|/F = "
                          f"{np.max(np.abs(residual) / heating_scale[active]):.2e})", ConvergenceWarning)

        # a residual that is not a number passes no test, so its columns are given up and reported
        if n_broken:
            warnings.warn(f"Newton left {n_broken} column(s) with a residual that is not finite", ConvergenceWarning)
            max_residual = np.inf

        if T_lay.size and (T_lay.min() < self.T_table[0] or T_lay.max() > self.T_table[-1]):
            warnings.warn(f"T = {T_lay.min():.1f}-{T_lay.max():.1f} K is outside the tabulated "
                          f"{self.T_table[0]:.0f}-{self.T_table[-1]:.0f} K", ConvergenceWarning)

        return (T_lay, max_residual) if return_residual else T_lay

    def calculate_mean_slope(self, T_lay, lateral_conductance, share):
        """
        returns how the mean over the columns of their solved temperatures follows the mean column, dT_i / dT_mean,j (i, j)
        T_lay: temperatures to take the derivative at (i, n); share: weight of each column in the mean (n)
        """

        conduction = self.K_cond - np.diag(lateral_conductance)
        slope = np.zeros((self.n_layers, self.n_layers))

        # one column at a time, so that only one matrix is held
        for column, weight in enumerate(share):
            derivative = self.interpolate_heating(T_lay[:, [column]])[1][:, 0].T
            slope -= weight * np.linalg.inv(derivative + conduction)

        return slope * lateral_conductance

    # ------------------------------------------------------------ what the observer sees
    def calculate_emergent_intensity(self, cos_incidence, S, B, B_eq, E_thermal, E_stellar, backscatter=None):
        """
        returns the intensity [W m^-2 sr^-1 um^-1] leaving lit columns back toward the star (exit cosine = cos_incidence),
        thermal and stellar photons separately, each (l, n)
        E_thermal, E_stellar: parts of E (l, n); backscatter: from scattering.build_backscatter, None is isotropic scattering
        """

        I_thermal, I_pool = self.calculate_emergent_thermal(cos_incidence, B, E_thermal, E_stellar)
        emergent_beam = self.calculate_emergent_beam(cos_incidence, B_eq, backscatter)

        return I_thermal, self.calculate_emergent_starlight(cos_incidence, S, emergent_beam, I_pool, backscatter)

    def calculate_exit_weights(self, cos_incidence):
        """
        returns the share of each layer's source (l, i, n), and of the light coming up through the bottom (l, n), that
        leaves lit columns along cos_incidence (n)
        """

        attenuation = np.exp(-self.tau_int[:, :, None] / cos_incidence)                                # (l, i + 1, n)
        layer_weight = attenuation[:, :-1] - attenuation[:, 1:]
        bottom_weight = attenuation[:, -1] / np.pi

        return layer_weight, bottom_weight

    def calculate_emergent_thermal(self, cos_incidence, B, E_thermal, E_stellar):
        """
        returns what lit columns send back toward the star apart from the beam's light, (l, n) each: the thermal intensity,
        emitted by the layers or scattered by them, and the intensity of the pool's starlight E_stellar, which has no surge
        """

        layer_weight, bottom_weight = self.calculate_exit_weights(cos_incidence)

        # thermal photons: emitted by the layers, or scattered by them
        scattered = self.scattering_per_B @ B + self.scattering_per_E[:, :, None] * E_thermal[:, None, :]
        U_bottom = (self.U_bottom_per_B[:, None, :] @ B)[:, 0, :] + self.U_bottom_per_E[:, None] * E_thermal
        I_thermal = np.sum((self.one_minus_omega[:, None, None] * B + scattered) * layer_weight, 1) + U_bottom * bottom_weight

        # stellar photons that come from the other facets
        I_pool = (np.sum(self.scattering_per_E[:, :, None] * E_stellar[:, None, :] * layer_weight, 1)
                  + self.U_bottom_per_E[:, None] * E_stellar * bottom_weight)

        return I_thermal, I_pool

    def calculate_emergent_beam(self, cos_incidence, B_eq, backscatter=None):
        """
        returns the beam's light that lit columns send back toward the star, whatever their temperatures, (l, n) each:
        the intensity of its multiple scattering, and the fraction 1 - exp(-2 tau / mu_inc) of its single scattering that
        a column of finite depth keeps; B_eq: the beam's equivalent source (l, j, n)
        """

        layer_weight, bottom_weight = self.calculate_exit_weights(cos_incidence)
        I_multiple = (np.sum((self.scattering_per_B @ B_eq) * layer_weight, 1)
                      + (self.U_bottom_per_B[:, None, :] @ B_eq)[:, 0, :] * bottom_weight)
        _, tau_true, _ = pick_single_scattering(self.omega, self.tau_int[:, -1], backscatter, cos_incidence)

        return I_multiple, -np.expm1(-2 * tau_true[:, None] / cos_incidence)

    def calculate_emergent_starlight(self, cos_incidence, S, emergent_beam, I_pool, backscatter=None):
        """
        returns the stellar intensity (l, n) leaving lit columns back toward the star: the beam's multiple scattering with
        the coherent backscatter, the pool's starlight, and the exact single scattering with the phase function and the
        surge, which N_S = 1 + B_S0 M keeps from adding energy
        emergent_beam: from calculate_emergent_beam; backscatter: its averages are those of the observer's phase angle
        """

        I_multiple, intercepted_fraction = emergent_beam
        omega_true, _, normalization = pick_single_scattering(self.omega, self.tau_int[:, -1], backscatter, cos_incidence)
        if backscatter is None:
            return I_multiple + I_pool + omega_true[:, None] * S[:, None] / (8 * np.pi) * intercepted_fraction

        boost = np.reshape(backscatter["single_scattering"], (-1, 1)) / normalization
        I_single = omega_true[:, None] * boost * S[:, None] / (8 * np.pi) * intercepted_fraction

        return I_multiple * backscatter["multiple_scattering"][:, None] + I_pool + I_single

    def calculate_exit_response(self, exit_cosines):
        """
        returns the ExitResponse: the intensity leaving the top along each exit cosine, per unit source, for an observer
        away from the star; it doesn't depend on the column, so one serves every column and disk point
        """

        # share of each layer's source, and of the light coming up through the bottom, that leaves along each exit cosine
        attenuation = np.exp(-self.tau_int[:, None, :] / exit_cosines[None, :, None])                     # (l, e, i + 1)
        layer_weight = attenuation[:, :, :-1] - attenuation[:, :, 1:]
        bottom_weight = attenuation[:, :, -1] / np.pi

        # what the layers scatter of a unit source in layer j and of a unit diffuse flux from above, then the emission itself
        scattered_per_B = layer_weight @ self.scattering_per_B + bottom_weight[:, :, None] * self.U_bottom_per_B[:, None, :]
        emitted_per_B = scattered_per_B + self.one_minus_omega[:, None, None] * layer_weight
        scattered_per_E = (np.sum(layer_weight * self.scattering_per_E[:, None, :], axis=2)
                           + bottom_weight * self.U_bottom_per_E[:, None])

        return ExitResponse(emitted_per_B=emitted_per_B, scattered_per_B=scattered_per_B, scattered_per_E=scattered_per_E)


def build_regolith_response(params, lam, dlam, omega_star, delta_star):
    """ builds the column response for a parameter set; lam, dlam, delta_star [um] """

    z_max_mult, n_layers = pick_depth_grid(params, omega_star, delta_star)

    return RegolithResponse(lam, dlam, omega_star, delta_star, params["k_cond"], n_layers=n_layers,
                            dz_top_frac=params["dz_top_frac"], z_max_mult=z_max_mult, exact_angles=params["exact_angles"])


def pick_depth_grid(params, omega_star, delta_star):
    """ returns z_max_mult and n_layers of a run, each from its rule where the parameter is None """

    omega = np.clip(omega_star, 0.0, MAX_OMEGA)
    z_max_mult = calculate_z_max_mult(omega, delta_star) if params["z_max_mult"] is None else params["z_max_mult"]
    n_layers = params["n_layers"]
    if n_layers is None:
        n_layers = calculate_n_layers(omega, delta_star, params["dz_top_frac"], z_max_mult)

    return z_max_mult, n_layers


def make_blackbody_optics(lam):
    """ returns omega* and delta* [um] of a medium that absorbs all light and scatters none, for a blackbody (l) """

    return np.zeros(lam.size), np.full(lam.size, BLACKBODY_DELTA_STAR)


def check_optics(lam, omega_star, delta_star):
    """ raises an error if the wavelengths [um] don't rise or the optics are not finite, with delta* [um] positive """

    if not (np.all(np.isfinite(lam)) and np.all(np.diff(lam) > 0) and lam[0] > 0):
        raise ValueError("the wavelengths must be positive and rising")
    if not (np.all(np.isfinite(omega_star)) and np.all(np.isfinite(delta_star)) and np.all(np.asarray(delta_star) > 0)):
        raise ValueError("omega* must be finite, and delta* finite and positive, at every wavelength")
    if np.any((np.asarray(omega_star) < 0) | (np.asarray(omega_star) > 1)):
        raise ValueError(f"omega* must lie within 0-1 at every wavelength, not {np.min(omega_star):g}-{np.max(omega_star):g}")


def check_response_grid(response, lam, dlam):
    """ raises an error if a prebuilt response is on other wavelengths than the run's, which no run supports """

    if not (np.array_equal(response.lam, lam) and np.array_equal(response.dlam, dlam)):
        raise ValueError("the response was built on another wavelength grid than these parameters give (lam_min, lam_max, n_lam), "
                         "which is not supported: rebuild it on this grid")


def check_response(response, params, lam, dlam, omega_star, delta_star):
    """ raises an error if a prebuilt response was built from other grids, optics or column parameters than this run's """

    omega = np.clip(omega_star, 0.0, MAX_OMEGA)
    z_max_mult, n_layers = pick_depth_grid(params, omega_star, delta_star)
    same_optics = np.array_equal(response.omega, omega) and np.array_equal(response.delta_star, delta_star)
    same = dict(wavelengths=np.array_equal(response.lam, lam) and np.array_equal(response.dlam, dlam),
                **{"optics_file or weathering": same_optics},
                k_cond=response.k_cond == params["k_cond"], n_layers=response.n_layers == n_layers,
                dz_top_frac=response.dz_top_frac == params["dz_top_frac"], z_max_mult=response.z_max_mult == z_max_mult,
                exact_angles=response.exact_angles == bool(params["exact_angles"]))
    different = [name for name, is_same in same.items() if not is_same]
    if different:
        raise ValueError(f"the response was built with a different {', '.join(different)} than these parameters; rebuild it, "
                         "or pass check_response=False if that is meant")
