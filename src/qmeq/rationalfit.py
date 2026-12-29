"""
Module for writing a function of energy as |B(E)|**2, where B(E) is a sum of a few simple poles.

The energies are mapped to the unit circle,

z = (1+i*x)/(1-i*x) = exp(i*angle),  x = (E-center)/scale = tan(angle/2).

Then the upper half of the complex energy plane is the disk |z| < 1, where B is a power series in z.
A pole of B in the lower half plane is z = 1/ratio with |ratio| < 1, and gives the coefficients ratio**n
of this series.
"""

import numpy as np
from numpy import pi
from scipy import linalg
from scipy import optimize

# Number of the energies. Half of them are between dmin and dmax
NENERGIES = 1024
# The logarithm of the function is needed, so smaller values relative to the maximum are replaced by this value
MIN_VALUE = 1e-8
# Size of the matrix with the coefficients of the power series
NCOEFFICIENTS = 200
# A singular value of this matrix, which is smaller relative to the largest one, does not need its own pole. With more
# poles some of them become almost equal
MIN_SINGULAR_VALUE = 5e-5
# A narrower pole could be between two energies, where the error of the fit is not seen
MAX_RATIO = 1 - pi / NENERGIES
# Number of the evaluations in the last fit. More of them give only a slightly smaller error
MAX_EVALUATIONS = 50


class RationalFit:
    """
    Fit of a function, which is zero outside of an energy range.

    Attributes
    ----------
    energies, values : ndarray
        Energies, and the values of the function, where the maximum is one.
    angles : ndarray
        The angles on the unit circle for these energies.
    amplitudes : ndarray
        Values of B(E) at these energies.
    ratios : ndarray
        Array with one value for each pole, see the description of the module.
    poles : ndarray
        Energies of the poles.
    """

    def __init__(self, function, dmin, dmax, npoles):
        """
        Initialization of the RationalFit class.

        Parameters
        ----------
        function : callable
            Gives a positive value or zero for an energy between dmin and dmax.
        dmin, dmax : float
            The energy range.
        npoles : int
            Largest number of the poles.
        """
        center, scale = (dmax + dmin) / 2, (dmax - dmin) / 2
        self.angles = self.make_angles(NENERGIES)
        self.energies = center + scale * np.tan(self.angles / 2)
        values = self.make_values(function, dmin, dmax, self.energies)
        self.values = values / values.max()
        self.generate_amplitudes()
        self.generate_ratios(npoles)
        self.refine()
        self.amplitudes = np.sqrt(values.max()) * self.amplitudes
        self.poles = center + 1j * scale * (self.ratios - 1) / (self.ratios + 1)

    @staticmethod
    def make_angles(nangles):
        """Makes the angles between -pi and pi. These two angles are infinite energies, so they are not included."""
        return 2 * pi * (np.arange(nangles) + 0.5) / nangles - pi

    @staticmethod
    def make_values(function, dmin, dmax, energies):
        """Makes the values of the function, which is zero below dmin and above dmax."""
        values = np.array([function(energy) if dmin <= energy <= dmax else 0.0 for energy in energies], dtype=float)
        if not (np.isfinite(values).all() and values.min() >= 0 and values.max() > 0):
            raise ValueError('The function has to be finite, and cannot be negative, or zero for all energies')
        return values

    def generate_amplitudes(self):
        """
        Generates B(E) without zeros in the upper half plane.

        Then log(B) is also a power series in z. The real part of 2*log(B) is the logarithm of the function,
        so its Fourier series gives the coefficients.
        """
        series = np.fft.fft(np.log(np.maximum(self.values, MIN_VALUE)))
        series[NENERGIES // 2 :] = 0
        series[0] /= 2
        self.amplitudes = np.exp(np.fft.ifft(series))

    def generate_ratios(self, npoles):
        """
        Generates the poles from the coefficients of the power series of B(E).

        The matrix series[i+j+1] would have the rank npoles, if B(E) was a sum of npoles poles. Its singular
        vectors are then sums of ratio**i. So they are multiplied by the same matrix, when i increases by one,
        and the ratios are the eigenvalues of this matrix.
        """
        series = np.fft.fft(self.amplitudes) / NENERGIES
        series *= np.exp(-1j * self.angles[0] * np.arange(NENERGIES))
        matrix = linalg.hankel(series[1 : NCOEFFICIENTS + 1], series[NCOEFFICIENTS : 2 * NCOEFFICIENTS])
        vecs, singular_values, _ = np.linalg.svd(matrix)
        nvalues = np.count_nonzero(singular_values > MIN_SINGULAR_VALUE * singular_values[0])
        vecs = vecs[:, : min(npoles, nvalues)]
        shift = np.linalg.lstsq(vecs[:-1], vecs[1:], rcond=None)[0]
        ratios = np.linalg.eigvals(shift)
        self.ratios = ratios * np.minimum(1, 0.999 * MAX_RATIO / abs(ratios))

    def refine(self):
        """
        Changes the ratios and the coefficients of the poles, until the sum of the squared errors is minimal.

        The ratios are MAX_RATIO*q/sqrt(1+|q|**2), so that any complex number q gives a valid pole.
        """
        ratios = self.ratios / MAX_RATIO
        qvalues = ratios / np.sqrt(1 - abs(ratios) ** 2)
        coefficients = np.linalg.lstsq(self.make_terms(self.ratios), self.amplitudes, rcond=None)[0]
        # The real and imaginary parts are the parameters
        parameters = np.concatenate([qvalues, coefficients]).view(float)
        # method='lm' can stop too early, because the common phase of the coefficients does not change the errors
        result = optimize.least_squares(self.make_errors, parameters, self.make_derivatives, max_nfev=MAX_EVALUATIONS)
        qvalues, coefficients = result.x.view(complex).reshape(2, -1)
        self.ratios = MAX_RATIO * qvalues / np.sqrt(1 + abs(qvalues) ** 2)
        self.amplitudes = self.make_terms(self.ratios) @ coefficients

    def make_terms(self, ratios):
        """Makes the values of 1/(E-pole) for all energies and poles, except for a constant factor of each pole."""
        z = np.exp(1j * self.angles)[:, None]
        return (1 + z) / (1 - ratios * z)

    def make_errors(self, parameters):
        """Makes the differences between the fit and the function."""
        qvalues, coefficients = parameters.view(complex).reshape(2, -1)
        ratios = MAX_RATIO * qvalues / np.sqrt(1 + abs(qvalues) ** 2)
        return abs(self.make_terms(ratios) @ coefficients) ** 2 - self.values

    def make_derivatives(self, parameters):
        """Makes the derivatives of make_errors() with respect to the parameters."""
        qvalues, coefficients = parameters.view(complex).reshape(2, -1)
        factors = 1 / np.sqrt(1 + abs(qvalues) ** 2)
        terms = self.make_terms(MAX_RATIO * qvalues * factors)
        z = np.exp(1j * self.angles)[:, None]
        # The derivatives of |B|**2 are 2*Re(conj(B)*dB)
        conj_amplitudes = (terms @ coefficients).conj()[:, None]
        by_coefficients = 2 * conj_amplitudes * terms
        by_ratios = by_coefficients * coefficients * terms * z / (1 + z)
        by_real = by_ratios * MAX_RATIO * factors * (1 - qvalues * qvalues.real * factors**2)
        by_imag = by_ratios * MAX_RATIO * factors * (1j - qvalues * qvalues.imag * factors**2)
        by_qvalues = np.stack([by_real.real, by_imag.real], axis=-1)
        by_coefficients = np.stack([by_coefficients.real, -by_coefficients.imag], axis=-1)
        return np.hstack([by_qvalues, by_coefficients]).reshape(len(z), -1)
