"""Utility classes and functions."""

import astropy.units as u


class dotdict(dict):
    """A `dict` whose keys can also be read, set and deleted as attributes.

    Examples
    --------
    >>> d = dotdict(a=1, b=2)
    >>> d.a
    1
    >>> d.b = 3
    >>> d['b']
    3
    >>> del d.a
    >>> 'a' in d
    False

    """

    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__

    def __dir__(self) -> list:
        """Expose the keys as attributes for tab completion."""
        return list(self.keys())


def _qe_as_float(band_qe: "float | u.Quantity") -> float:
    """Band QE as a plain electrons-per-photon float.

    Callers that average ``SystemThroughput.qe_freq`` get a Quantity in
    electron / photon; left in place it turns the photon rate into a
    non-dimensionless Quantity and ``mag_from_photons`` cannot take its log.
    """
    if isinstance(band_qe, u.Quantity):
        try:
            return float(band_qe.to_value(u.electron / u.photon))
        except u.UnitConversionError:
            return float(band_qe.to_value(u.dimensionless_unscaled))
    return float(band_qe)
