"""
statistics of the rough surface: facet slopes, shadowing, masking toward an observer, and the exchange of light between facets
symbols: mu0 cosine of the stellar zenith angle at a disk point; mu_inc cosine of the incidence angle on a facet, which
the code spells cos_incidence; theta, phi tilt and azimuth of a facet [rad]
"""

from dataclasses import dataclass, fields
from typing import Optional

import numpy as np

from soileh_source import grids
from soileh_source import stellar_disk

MIN_SHADOWED_SHARE = 1e-12      # smallest shadowed share of a tilt bin's area that gets its own column
N_LIGHT_SKY_MU, N_LIGHT_SKY_AZIMUTH = 16, 16     # Gauss nodes of the sky fractions by light: per panel in mu, and in azimuth
N_SHADOW_LEVELS = 3             # soft shadows: classes of lit area, by how much of the stellar disk lights them
CORRELATION_SLOPE = 4.41        # lambda = 4.41 Delta / (4.41 Delta + 1), Delta in rad (van Ginneken et al. 1998)
N_SLOPE_ANGLE_NODES = 48        # Gauss nodes of the mean square slope angle, on each of its two panels
STEEP_SLOPE = 8.0               # the panels meet at this many times the RMS slope: exp(-32) of the facets are steeper


def convert_rms_to_total(rms):
    """ converts a one-directional RMS slope [deg] to the total-slope RMS arctan sqrt<tan^2 theta> [deg] """

    return np.degrees(np.arctan(np.sqrt(2.0) * np.tan(np.radians(rms))))


def convert_rms_from_total(rms_total):
    """ converts a total-slope RMS arctan sqrt<tan^2 theta> [deg] to the one-directional RMS slope [deg] """

    return np.degrees(np.arctan(np.tan(np.radians(rms_total)) / np.sqrt(2.0)))


def convert_rms_to_angle(rms):
    """
    converts a one-directional RMS slope [deg] to the RMS of the slope angle sqrt<theta^2> [deg], weighted by horizontal
    area: the roughness of thermophysical models of asteroids (Rozitis & Green 2011, Eqs. 36-37)
    """

    rms = np.asarray(rms, dtype=float)
    if not np.all((rms >= 0) & (rms < 90)):
        raise ValueError(f"a one-directional RMS slope must lie within 0-90 deg, not {rms}")
    scale = np.where(rms > 0, np.tan(np.radians(rms)), 1.0)[..., None]

    # <theta^2> = int 2 theta P(tilt > theta) d theta, P = exp(-tan^2 theta / (2 tan^2 rms)): the bulk, then the steep facets
    node, weight = grids.make_gauss_nodes(N_SLOPE_ANGLE_NODES)
    split = np.arctan(STEEP_SLOPE * scale)
    mean_square = 0.0
    for start, width in ((0.0, split), (split, 0.5 * np.pi - split)):
        theta = start + width * node
        mean_square = mean_square + np.sum(2.0 * theta * np.exp(-0.5 * (np.tan(theta) / scale)**2) * width * weight, axis=-1)

    return np.degrees(np.sqrt(mean_square)) * (rms > 0)


def convert_rms_from_angle(rms_angle):
    """
    converts the RMS of the slope angle sqrt<theta^2> [deg] to the one-directional RMS slope [deg], by bisection; a
    smooth surface stays exactly 0, which is what the model takes for smooth
    """

    rms_angle = np.asarray(rms_angle, dtype=float)
    if not np.all((rms_angle >= 0) & (rms_angle < 90)):
        raise ValueError(f"an RMS slope angle must lie within 0-90 deg, not {rms_angle}")
    low, high = np.zeros_like(rms_angle), np.full_like(rms_angle, 90.0)
    for _ in range(60):
        middle = 0.5 * (low + high)
        below = convert_rms_to_angle(middle) < rms_angle
        low, high = np.where(below, middle, low), np.where(below, high, middle)

    return np.where(rms_angle > 0, 0.5 * (low + high), 0.0)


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


@dataclass
class FacetColumns:
    """
    the columns of one disk point, as arrays over the columns n: the lit columns first, one per star-facing bin (and per
    level under a stellar disk), then one for the shadowed area of each tilt bin
        cos_incidence       mu_inc of the beam on a lit column, under a stellar disk its irradiance over S; 0 in the shade
        area                true area per unit horizontal area
        tilt_bin, azimuth_bin, level    the bins of each column; azimuth_bin and level are -1 in the shade
        visible_weight      share of what the observer in line with the star sees of the point
        smith_G             Smith's lit share of the star-facing area, as that observer sees it
        level_edges         lit shares G that bound the levels of lit columns (k + 1)
        sky_fraction, exchange_fraction     shares of a column's emission that reach the sky and that other facets catch
        cos_theta           cosine of each column's tilt
    under a stellar disk also:
        horizontal_flux     irradiance of a horizontal surface over S
        beam_cosines, beam_weights      mu_inc and weight of each beam on each lit column, (n_lit, beams)
    """

    cos_incidence: np.ndarray
    area: np.ndarray
    tilt_bin: np.ndarray
    azimuth_bin: np.ndarray
    level: np.ndarray
    visible_weight: np.ndarray
    smith_G: float
    level_edges: np.ndarray
    sky_fraction: np.ndarray
    exchange_fraction: np.ndarray
    cos_theta: np.ndarray
    horizontal_flux: Optional[float] = None
    beam_cosines: Optional[np.ndarray] = None
    beam_weights: Optional[np.ndarray] = None

    @property
    def lit(self):
        """ which columns the star lights, (n) """
        return self.cos_incidence > 0

    @property
    def has_beams(self):
        """ whether the columns stand under a stellar disk, each lit one with several beams """
        return self.beam_cosines is not None

    def list_fields(self):
        """ returns the fields that are set, as a dict by name: what a disk point of run_soileh() shows of its columns """
        return {field.name: getattr(self, field.name) for field in fields(self) if getattr(self, field.name) is not None}


def pick_beams(columns):
    """
    returns mu_inc of the lit columns and the weights of their beams: (n_lit) and None for a point star,
    (n_lit, beams) each under a stellar disk
    """

    if columns.has_beams:
        return columns.beam_cosines, columns.beam_weights

    return columns.cos_incidence[columns.lit], None


class FacetGrid:
    """
    stores Gaussian slopes with Smith shadowing on n_theta tilt bins and n_phi azimuth bins
    rms: one-directional RMS slope [deg]; tan(theta) is Rayleigh-distributed with scale tan(rms), theta: facet tilt
    n_sky: Gauss nodes of the sky fractions; lit_sky_fractions: the lit and the shaded areas see their own shares of the sky
    disk_sources: the stellar disk for soft shadows (stellar_disk.make_disk_sources); None is a point star
    """

    def __init__(self, rms, n_theta=8, n_phi=8, *, n_sky=400, lit_sky_fractions=False, disk_sources=None):

        self.rms = float(rms)
        self.lit_sky_fractions = bool(lit_sky_fractions) and self.rms > 0
        self.disk_sources = disk_sources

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

    def build_columns(self, mu0, *, rerad=True, keep_shaded=None):
        """
        builds the FacetColumns of one disk point with stellar zenith cosine mu0: one lit column per star-facing bin, in
        one level from 0 to Smith's lit share G, and the shadowed area of each tilt bin; mu0 <= 0 is the night side, all shadowed
        rerad: the facets exchange light; keep_shaded: the shadowed area gets its columns, by default with rerad only,
        since without exchange nothing heats it but the interior
        """

        keep_shaded = rerad if keep_shaded is None else keep_shaded
        if self.disk_sources is not None:
            return self.build_soft_columns(mu0, rerad=rerad, keep_shaded=keep_shaded)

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
        arrays = dict(cos_incidence=cos_incidence[facing], area=bin_area[facing] * smith_G, tilt_bin=tilt_bin,
                      azimuth_bin=azimuth_bin, level=np.zeros(tilt_bin.size, dtype=int),
                      visible_weight=bin_area[facing] * smith_G * cos_incidence[facing] / mu0)

        # shadowed columns, which the observer doesn't see at zero phase
        if keep_shaded:
            shadowed_area = self.tilt_area - (bin_area * facing).sum(axis=1) * smith_G
            arrays = self.append_shaded_columns(arrays, shadowed_area, visible_shaded=np.zeros(self.theta.size))

        return self.finish_columns(arrays, mu0, rerad, smith_G=smith_G, level_edges=np.array([0.0, smith_G]), lit_levels=facing[None])

    def build_soft_columns(self, mu0, *, rerad=True, keep_shaded=True):
        """
        builds the FacetColumns of one disk point under the stellar disk, whose center stands at zenith cosine mu0 (down
        to -sin(theta_star), the twilight): as build_columns, but each source of the disk casts its own shadows
        Smith's lit share G rises with a source's elevation, and what a low source lights the higher ones light too: the
        lit area of a bin is split into N_SHADOW_LEVELS between values of G, each lit by the sources above it only; the
        lowest level sees the whole disk and the higher ones are penumbra
        each lit column has one beam per source and half bin, with S sum(beam_weights beam_cosines) = S cos_incidence
        the observer of the eclipse, in line with the disk's center, sees the levels below G there
        """

        # zenith cosine and lit share of every source, and its incidence cosine on every half bin
        sources = self.disk_sources
        source_mu, source_azimuth = stellar_disk.locate_sources(sources, mu0)
        cosines = self.calculate_exit_cosines(source_mu, source_azimuth)                           # (s, theta, phi, 2)
        source_G = self.calculate_masking(source_mu, cosines)
        flux = sources["weight"] * np.maximum(source_mu, 0.0)

        # levels: the sources in order of G, in groups; each level ends at its group's mean G
        groups = np.array_split(np.argsort(source_G, kind="stable"), N_SHADOW_LEVELS)
        group_G = np.array([flux[group] @ source_G[group] / flux[group].sum() if flux[group].sum() > 0 else 0.0
                            for group in groups])
        level_edges = np.r_[0.0, group_G]
        level_share = np.diff(level_edges)

        # weight of each source in each level: the sources of that group and of those above, with their light spread
        # over their group's lit area, which keeps the energy of each source
        source_weight = np.zeros((N_SHADOW_LEVELS, source_mu.size))
        for index, group in enumerate(groups):
            if group_G[index] > 0:
                source_weight[:index + 1, group] = sources["weight"][group] * source_G[group] / group_G[index]

        # irradiance of each level of each bin, over S: its two halves swap between the sources at +chi and -chi
        half_weight = 0.5 * (cosines > 0)
        irradiance = np.einsum("ks,suvh->kuv", source_weight, half_weight * cosines)

        # lit columns
        lit_levels = (irradiance > 0) & (level_share[:, None, None] > 0)
        level, tilt_bin, azimuth_bin = np.nonzero(lit_levels)
        area = self.bin_area[tilt_bin, azimuth_bin] * level_share[level]
        beam_cosines = np.where(cosines > 0, cosines, 1.0)[:, tilt_bin, azimuth_bin, :]            # (s, n, 2)
        beam_weights = source_weight[level][:, :, None] * half_weight[:, tilt_bin, azimuth_bin, :].transpose(1, 0, 2)

        # what the observer at the disk's center sees: the levels below Smith's G there, the rest of that share in the shade
        sin_zenith = np.sqrt(1 - mu0**2)
        center_cosine = np.maximum(np.outer(self.cos_theta, np.full(self.phi.size, mu0))
                                   + np.outer(self.sin_theta, sin_zenith * np.cos(self.phi)), 0.0)
        smith_G = mu0 / np.sum(self.bin_area * center_cosine) if mu0 > 0 else 0.0
        seen_area = self.bin_area * center_cosine / mu0 if mu0 > 0 else np.zeros(self.bin_area.shape)
        seen_share = np.clip(np.minimum(level_edges[1:], smith_G) - level_edges[:-1], 0.0, None)
        visible_weight = seen_area[tilt_bin, azimuth_bin] * seen_share[level]

        arrays = dict(cos_incidence=irradiance[lit_levels], area=area, tilt_bin=tilt_bin, azimuth_bin=azimuth_bin, level=level,
                      visible_weight=visible_weight)

        # shadowed columns, of which the observer sees what is left of Smith's share
        if keep_shaded:
            n_tilts = self.theta.size
            shadowed_area = self.tilt_area - np.bincount(tilt_bin, weights=area, minlength=n_tilts)
            seen_shadowed = smith_G * seen_area.sum(axis=1) - np.bincount(tilt_bin, weights=visible_weight, minlength=n_tilts)
            arrays = self.append_shaded_columns(arrays, shadowed_area, visible_shaded=np.maximum(seen_shadowed, 0.0))

        return self.finish_columns(arrays, mu0, rerad, smith_G=smith_G, level_edges=level_edges, lit_levels=lit_levels,
                                   horizontal_flux=flux.sum(),
                                   beam_cosines=beam_cosines.transpose(1, 0, 2).reshape(level.size, 2 * source_mu.size),
                                   beam_weights=beam_weights.reshape(level.size, 2 * source_mu.size))

    def append_shaded_columns(self, arrays, shadowed_area, visible_shaded):
        """
        returns the arrays of the lit columns followed by one column for the shadowed area of each tilt bin that has any
        shadowed_area: per tilt bin; visible_shaded: what the observer in line with the star sees of it, per tilt bin
        """

        shadowed = shadowed_area > MIN_SHADOWED_SHARE * self.tilt_area
        n_shaded = np.count_nonzero(shadowed)

        return dict(cos_incidence=np.r_[arrays["cos_incidence"], np.zeros(n_shaded)],
                    area=np.r_[arrays["area"], shadowed_area[shadowed]],
                    tilt_bin=np.r_[arrays["tilt_bin"], np.nonzero(shadowed)[0]],
                    azimuth_bin=np.r_[arrays["azimuth_bin"], np.full(n_shaded, -1)],
                    level=np.r_[arrays["level"], np.full(n_shaded, -1)],
                    visible_weight=np.r_[arrays["visible_weight"], visible_shaded[shadowed]])

    def finish_columns(self, arrays, mu0, rerad, *, smith_G, level_edges, lit_levels, **beams):
        """
        returns the FacetColumns of the arrays, with the share of each column's emission that reaches the sky and the share
        that other facets catch: by tilt only, or apart for the lit and the shaded areas
        lit_levels: the bins lit in each level (k, n_theta, n_phi); beams: the fields of a stellar disk
        """

        tilt_bin, azimuth_bin, level = arrays["tilt_bin"], arrays["azimuth_bin"], arrays["level"]
        sky_fraction = self.sky_fraction[tilt_bin]
        if self.lit_sky_fractions:
            lit_sky_fraction, shaded_sky_fraction = self.calculate_sky_fractions_by_light(mu0, level_edges, lit_levels)
            sky_fraction = np.where(level >= 0, lit_sky_fraction[level, tilt_bin, azimuth_bin], shaded_sky_fraction[tilt_bin])
        exchange_fraction = np.clip(1.0 - sky_fraction, 0.0, 1.0) if rerad else np.zeros(tilt_bin.size)

        return FacetColumns(**arrays, smith_G=smith_G, level_edges=level_edges, sky_fraction=sky_fraction,
                            exchange_fraction=exchange_fraction, cos_theta=self.cos_theta[tilt_bin], **beams)

    def calculate_sky_fractions_by_light(self, mu0, level_edges, lit_levels):
        """
        returns the sky fraction of the lit area of each level and bin (k, n_theta, n_phi) and of the shaded area of each
        tilt (n_theta): f = (1/pi) int (n.w)+ P(w) dOmega, P the chance that a point is seen from direction w: G2 / G
        if it is lit (lit points stand high and see more sky), what is left of Smith's G(w) if it is not; summed over
        all the area the fractions give 1, as those by tilt do
        level_edges: lit shares G that bound the levels (k + 1); lit_levels: the bins lit in each (k, n_theta, n_phi)
        """

        # directions of the sky: zenith cosines on a panel each side of the star's, where G2 has a kink, and azimuths from the star's
        node, node_weight = grids.make_gauss_nodes(N_LIGHT_SKY_MU)
        edges = np.array([0.0, mu0, 1.0]) if 0.0 < mu0 < 1.0 else np.array([0.0, 1.0])
        mu = np.concatenate([lower + (upper - lower) * node for lower, upper in zip(edges[:-1], edges[1:])])
        mu_weight = np.concatenate([(upper - lower) * node_weight for lower, upper in zip(edges[:-1], edges[1:])])
        azimuth_node, azimuth_weight = grids.make_gauss_nodes(N_LIGHT_SKY_AZIMUTH)
        mu, azimuth = mu[:, None], (np.pi * azimuth_node)[None, :]
        solid_angle = np.outer(mu_weight, 2 * np.pi * azimuth_weight)                 # both halves of the circle

        # projected area seen of each half bin from each direction: lit, and in the shade
        exit_cosine = self.calculate_exit_cosines(np.broadcast_to(mu, solid_angle.shape), np.broadcast_to(azimuth, solid_angle.shape))
        G_view = self.calculate_masking(np.broadcast_to(mu, solid_angle.shape), exit_cosine)
        G_both = np.array([calculate_joint_visibility(edge, G_view, np.broadcast_to(azimuth, solid_angle.shape))
                           for edge in level_edges])
        seen_area = 0.5 * self.bin_area[:, :, None] * np.maximum(exit_cosine, 0.0) * solid_angle[:, :, None, None, None]
        seen_lit = np.einsum("mauvh,kma->kuv", seen_area, np.diff(G_both, axis=0)) * lit_levels
        seen_shaded = np.einsum("mauvh,ma->uv", seen_area, G_view) - seen_lit.sum(axis=0)

        # per unit area of each, over the pi that an open facet would send
        lit_area = self.bin_area * np.diff(level_edges)[:, None, None] * lit_levels
        shaded_area = self.tilt_area - lit_area.sum(axis=(0, 2))
        with np.errstate(divide="ignore", invalid="ignore"):
            lit_sky_fraction = np.where(lit_area > 0, seen_lit / (np.pi * lit_area), 0.0)
            shaded_sky_fraction = np.where(shaded_area > MIN_SHADOWED_SHARE * self.tilt_area,
                                           seen_shaded.sum(axis=1) / (np.pi * shaded_area), 0.0)

        return np.clip(lit_sky_fraction, 0.0, 1.0), np.clip(shaded_sky_fraction, 0.0, 1.0)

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
