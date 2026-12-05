""" statistics of the rough surface: facet slopes, shadowing, masking toward an observer, and the exchange of light between facets """

import numpy as np

from soileh_source import grids

MIN_SHADOWED_SHARE = 1e-12      # smallest shadowed share of a tilt bin's area that gets its own column
CORRELATION_SLOPE = 4.41        # lambda = 4.41 Delta / (4.41 Delta + 1), Delta in rad (van Ginneken et al. 1998)


def convert_rms_to_total(rms):
    """ converts a one-directional RMS slope [deg] to the total-slope RMS arctan sqrt<tan^2 theta> [deg] """

    return np.degrees(np.arctan(np.sqrt(2.0) * np.tan(np.radians(rms))))


def convert_rms_from_total(rms_total):
    """ converts a total-slope RMS [deg], as in labels made before 2026-11-22, to the one-directional RMS slope [deg] """

    return np.degrees(np.arctan(np.tan(np.radians(rms_total)) / np.sqrt(2.0)))


def calculate_mean_positive_projection(A, B):
    """ returns the azimuthal mean of max(A + B cos(phi), 0) for A, B >= 0 """

    A, B = np.broadcast_arrays(A, B)
    mean = np.array(A, dtype=float)

    # where B > A, part of the circle faces away
    partial = A < B
    A_partial, B_partial = A[partial], B[partial]
    mean[partial] = (A_partial * np.arccos(-A_partial / B_partial) + np.sqrt(B_partial**2 - A_partial**2)) / np.pi

    return mean


def calculate_correlation_factor(azimuth_difference):
    """ returns lambda = 4.41 Delta / (4.41 Delta + 1) (van Ginneken et al. 1998), 0 where shadow and mask coincide """

    return CORRELATION_SLOPE * azimuth_difference / (CORRELATION_SLOPE * azimuth_difference + 1.0)


def calculate_joint_visibility(G_star, G_view, azimuth_difference):
    """
    returns the share of a facet facing both star and observer that is lit and seen, from Smith's G = 1 / (1 + L) of each
    direction (Heitz 2014, Eq. 101): G2 = 1 / (1 + max(L_star, L_view) + lambda min(L_star, L_view)), = G at zero phase
    azimuth_difference: azimuth between star and observer [rad]
    """

    G_star, G_view = np.broadcast_arrays(np.asarray(G_star, dtype=float), np.asarray(G_view, dtype=float))
    seen_and_lit = (G_star > 0) & (G_view > 0)

    with np.errstate(divide="ignore", invalid="ignore"):
        L_star, L_view = 1.0 / G_star - 1.0, 1.0 / G_view - 1.0
        G2 = 1.0 / (1.0 + np.maximum(L_star, L_view)
                    + calculate_correlation_factor(azimuth_difference) * np.minimum(L_star, L_view))

    return np.where(seen_and_lit, G2, 0.0)


class FacetGrid:
    """
    stores Gaussian slopes with Smith shadowing on tilt and azimuth bins
    rms: one-directional RMS slope [deg]; tan(theta) is Rayleigh-distributed with scale tan(rms), theta: facet tilt
    """

    def __init__(self, rms, n_theta=8, n_phi=8, n_sky=400):

        self.rms = float(rms)

        # tilt theta [rad] and azimuth phi [rad] of the bins; theta_weight is each tilt bin's share of the horizontal area
        if self.rms == 0:
            self.theta, self.theta_weight, self.phi = np.zeros(1), np.ones(1), np.zeros(1)
        else:
            quantile, self.theta_weight = grids.make_gauss_nodes(n_theta)
            self.theta = np.arctan(np.tan(np.radians(self.rms)) * np.sqrt(-2.0 * np.log1p(-quantile)))
            self.phi = (np.arange(n_phi) + 0.5) * np.pi / n_phi
        self.cos_theta, self.sin_theta = np.cos(self.theta), np.sin(self.theta)

        # true area per unit horizontal area, per tilt bin and in total
        self.tilt_area = self.theta_weight / self.cos_theta
        self.area_ratio = self.tilt_area.sum()
        self.bin_area = np.outer(self.tilt_area, np.full(self.phi.size, 1.0 / self.phi.size))     # (n_theta, n_phi)

        self.calculate_sky_fractions(n_sky)

    def calculate_sky_fractions(self, n_sky):
        """
        calculates the share of each tilt bin's emission that reaches the sky, f = 2 int_0^1 G(mu) P(mu) dmu
        mu: cosine of the exit angle; P: azimuthal mean of the facet's projection toward mu
        G = mu / sum(area P): Smith's visible share of the front-facing facets
        """

        self.mu_sky, mu_weight = grids.make_gauss_nodes(n_sky)
        sin_sky = np.sqrt(1 - self.mu_sky**2)

        projection = calculate_mean_positive_projection(np.outer(self.mu_sky, self.cos_theta), np.outer(sin_sky, self.sin_theta))
        self.smith_G_sky = self.mu_sky / (projection @ self.tilt_area)
        self.sky_fraction = 2 * (mu_weight * self.smith_G_sky) @ projection

        # the rest goes to other facets
        self.exchange_fraction = np.clip(1.0 - self.sky_fraction, 0.0, 1.0)

    def build_columns(self, mu0, rerad=True):
        """
        builds the columns of one disk point with stellar zenith cosine mu0, as a dict of arrays over the columns:
        one lit column per star-facing bin and, with rerad, the shadowed area of each tilt bin (cos_incidence = 0,
        azimuth_bin = -1); mu0 <= 0 is the night side, all of it shadowed
        """

        # incidence cosine and true area of every bin
        sin_zenith = np.sqrt(1 - mu0**2)
        cos_incidence = (np.outer(self.cos_theta, np.full(self.phi.size, mu0))
                         + np.outer(self.sin_theta, sin_zenith * np.cos(self.phi)))
        bin_area = self.bin_area

        # Smith's lit share of the star-facing area, closed on this grid: sum(area cos_incidence) = mu0; none on the night side
        facing = (cos_incidence > 0) & (mu0 > 0)
        smith_G = mu0 / np.sum(bin_area[facing] * cos_incidence[facing]) if mu0 > 0 else 0.0

        # lit columns
        tilt_bin, azimuth_bin = np.nonzero(facing)
        columns = dict(cos_incidence=cos_incidence[facing], area=bin_area[facing] * smith_G, tilt_bin=tilt_bin,
                       azimuth_bin=azimuth_bin, visible_weight=bin_area[facing] * smith_G * cos_incidence[facing] / mu0,
                       smith_G=smith_G)

        # shadowed columns, which the observer doesn't see at zero phase
        if rerad:
            shadowed_area = self.tilt_area - (bin_area * facing).sum(axis=1) * smith_G
            shadowed = shadowed_area > MIN_SHADOWED_SHARE * self.tilt_area
            zeros = np.zeros(np.count_nonzero(shadowed))
            columns.update(cos_incidence=np.r_[columns["cos_incidence"], zeros],
                           area=np.r_[columns["area"], shadowed_area[shadowed]],
                           tilt_bin=np.r_[tilt_bin, np.nonzero(shadowed)[0]],
                           azimuth_bin=np.r_[azimuth_bin, np.full(zeros.size, -1)],
                           visible_weight=np.r_[columns["visible_weight"], zeros])

        # properties that depend on the tilt only
        tilt_bin = columns["tilt_bin"]
        columns["exchange_fraction"] = self.exchange_fraction[tilt_bin] if rerad else np.zeros(tilt_bin.size)
        columns["sky_fraction"] = self.sky_fraction[tilt_bin]
        columns["cos_theta"] = self.cos_theta[tilt_bin]

        return columns

    def calculate_exit_cosines(self, mu, azimuth):
        """
        returns the exit cosine toward an observer at zenith cosine mu and azimuth [rad] from the star's, for every half bin,
        mu.shape + (n_theta, n_phi, 2): a bin's halves at +phi and -phi share a column but, off the star's azimuth, not an exit
        """

        mu, azimuth = np.asarray(mu, dtype=float)[..., None, None, None], np.asarray(azimuth, dtype=float)[..., None, None, None]
        half_azimuth = np.stack([self.phi, -self.phi], axis=-1)                                     # (n_phi, 2)

        return (self.cos_theta[:, None, None] * mu
                + self.sin_theta[:, None, None] * (np.sqrt(1 - mu**2) * np.cos(half_azimuth - azimuth)))

    def calculate_masking(self, mu, exit_cosines):
        """ returns Smith's seen share G(mu) of the facets facing the observer, closed on this grid: sum(area G cos_exit) = mu """

        projected = np.sum(0.5 * self.bin_area[:, :, None] * np.maximum(exit_cosines, 0.0), axis=(-3, -2, -1))

        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where((mu > 0) & (projected > 0), mu / projected, 0.0)
