"""The visit store's recomputed throughput carries the run's relative illumination."""

import numpy as np
import pytest

from argus_sim.lightcurve import geometry as g

TABLE = {
    "airmass": [1.0, 2.0],
    "log_tp": [[np.log(0.8), np.log(0.6)], [np.log(0.9), np.log(0.7)]],
}


def test_throughput_without_a_curve_is_airmass_times_transparency():
    """A store without a curve recomputes the airmass table times transparency, as before."""
    band = np.array([0, 1])
    out = g.throughput(TABLE, band, np.array([1.0, 1.5]), np.array([1.0, 0.5]))
    np.testing.assert_allclose(out, [0.8, np.sqrt(0.9 * 0.7) * 0.5])


def test_throughput_scales_by_the_curve_at_the_field_angle():
    """With a curve, each pair is scaled by V at its field angle (held flat past the end); field_angle is required."""
    t = dict(
        TABLE, relative_illumination={"theta_deg": [[0.0, 2.0], [0.0, 2.0]], "rel_illum": [[1.0, 0.6], [1.0, 0.8]]}
    )
    band = np.array([0, 1, 0])
    fa = np.array([0.0, 1.0, 2.5])
    out = g.throughput(t, band, np.ones(3), np.ones(3), fa)
    np.testing.assert_allclose(out, [0.8, 0.9 * 0.9, 0.8 * 0.6])
    with pytest.raises(ValueError):
        g.throughput(t, band, np.ones(3), np.ones(3))
