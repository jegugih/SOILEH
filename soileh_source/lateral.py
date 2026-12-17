"""
heat conducted sideways between the facets of a disk point, through the ground below them
each column exchanges heat with the mean column of its disk point, layer by layer; i layers, n columns

A pattern of temperature with wavenumber q along the surface decays with depth as exp(-q z) in a medium that conducts
equally in all directions, where k d2T/dz2 = k q^2 (T - T_mean). So each layer gives k q^2 dz (T - T_mean) to its
neighbors, and the medium below the column, a half-space, adds k q (T - T_mean) at its bottom. Together they conduct
k q (T - T_mean) out of the surface whatever the depth of the column.
"""

import numpy as np

PATTERN_FACTOR = 0.81           # q over 2 pi / roughness_length, from ray-traced Gaussian terrain of RMS slope 20-40 deg
SETTLED_HEAT = 1e-3             # created heat, relative to the mean heating, below which the Newton matrix is kept
MAX_MEAN_STEP = 0.2             # largest change of T_mean in one step, relative


def calculate_lateral_conductance(z_int, k_cond, roughness_length):
    """
    returns the conductance of each layer to the mean column [W m^-2 K^-1], (i), or None if no heat moves sideways
    z_int: interfaces of the layers [m], (i + 1); k_cond [W m^-1 K^-1]
    roughness_length: distance between the crests of the roughness [m]; None: facets too large to exchange heat
    """

    if roughness_length is None or not k_cond > 0:
        return None

    q = PATTERN_FACTOR * 2 * np.pi / roughness_length                    # [m^-1]
    conductance = k_cond * q**2 * np.diff(z_int)
    conductance[-1] += k_cond * q

    return conductance


class MeanColumn:
    """
    the mean column of a disk point, which its columns exchange heat with: T_mean (i), solved along with their temperatures
    conductance: of calculate_lateral_conductance (i); area: true area of each column (n); T_lay: a first guess (i, n)
    mean_heating: what the columns are heated with from outside, on average [W m^-2]
    """

    def __init__(self, response, conductance, area, T_lay, mean_heating):

        self.response, self.conductance, self.mean_heating = response, conductance, mean_heating
        self.share = area / area.sum()
        self.T_mean = T_lay @ self.share
        self.correction_matrix = None

    def calculate_heating(self):
        """ returns what the mean column sends into each layer of every column [W m^-2], (i, 1); they send conductance T back """

        return (self.conductance * self.T_mean)[:, None]

    def calculate_gain(self, T_lay):
        """
        returns the heat that each column gains sideways at temperatures T_lay [W m^-2], (n); taken from their own mean
        and not from T_mean, so that the gains add up to zero over the facets before T_mean has converged too
        """

        return self.conductance @ ((T_lay @ self.share)[:, None] - T_lay)

    def update(self, T_lay):
        """
        moves T_mean toward the mean of the columns solved beside it, and returns the heat that their exchange created,
        which must vanish, relative to the mean heating
        """

        difference = T_lay @ self.share - self.T_mean
        created_heat = np.sum(self.conductance * np.abs(difference)) / self.mean_heating

        # strongly coupled columns follow T_mean, so that setting it to their mean would take many steps: Newton's method
        # instead, whose matrix is kept once the temperatures have settled
        if self.correction_matrix is None or created_heat > SETTLED_HEAT:
            slope = self.response.calculate_mean_slope(T_lay, self.conductance, self.share)
            self.correction_matrix = np.linalg.inv(np.eye(self.T_mean.size) - slope)
        max_step = MAX_MEAN_STEP * self.T_mean
        self.T_mean = self.T_mean + np.clip(self.correction_matrix @ difference, -max_step, max_step)

        return created_heat
