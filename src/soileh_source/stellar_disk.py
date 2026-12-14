"""
the star as a disk in the planet's sky: a few sources that stand for its light, for soft shadows
symbols: theta_star angular radius of the star from the planet [rad]; rho angle from the disk's center [rad];
chi position angle about the center [rad], 0 toward the zenith; mu0: zenith cosine of the disk's center at a point of the surface
"""

import numpy as np

from soileh_source import grids

N_DISK_RADII, N_DISK_ANGLES = 2, 3      # Gauss nodes of the sources: in rho, and in chi on half the disk


def make_disk_sources(theta_star, ld_u=0.0):
    """
    returns the sources of the stellar disk as a dict of arrays: rho, chi, and the weight of each in units of the flux S
    that a facet facing the disk's center receives, sum(weight cos(rho)) = 1; ld_u: linear limb darkening
    each source stands for two, at +chi and -chi; the weights sum to 1 / cos^2(theta_star / 2) with ld_u = 0: a planet
    close to its star catches more light than its cross section does from a point star
    """

    radius_node, radius_weight = grids.make_gauss_nodes(N_DISK_RADII)
    angle_node, angle_weight = grids.make_gauss_nodes(N_DISK_ANGLES)
    rho, chi = np.meshgrid(theta_star * radius_node, np.pi * angle_node, indexing="ij")

    # limb-darkened brightness times solid angle
    radius_squared = np.sin(rho)**2 / np.sin(theta_star)**2
    brightness = 1.0 - ld_u * (1.0 - np.sqrt(1.0 - radius_squared))
    weight = brightness * np.sin(rho) * np.outer(radius_weight, angle_weight)

    return dict(rho=rho.ravel(), chi=chi.ravel(), weight=(weight / np.sum(weight * np.cos(rho))).ravel(), theta_star=theta_star)


def locate_sources(disk_sources, mu0):
    """
    returns the zenith cosine of each source and its azimuth [rad] from the disk's center, at a point of the surface
    where the center stands at zenith cosine mu0; a source below the horizon has a negative cosine
    """

    rho, chi = disk_sources["rho"], disk_sources["chi"]
    sin_zenith = np.sqrt(1 - mu0**2)

    # the source's direction, with x toward the star's azimuth and z up
    x = sin_zenith * np.cos(rho) - mu0 * np.sin(rho) * np.cos(chi)
    y = np.sin(rho) * np.sin(chi)
    z = mu0 * np.cos(rho) + sin_zenith * np.sin(rho) * np.cos(chi)

    return z, np.arctan2(y, x)
