"""Leinert et al. (1998) Table 16 zodiacal light: transcription spot checks and the interpolated map."""

import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator

from argus_sim.data.zodiacal_leinert1998 import (
    ABS_BETA_DEG,
    HELIO_LON_DEG,
    POLE_S10,
    ZODIACAL_S10,
    ZODIACAL_S10_FILLED,
)


def _at(lon, beta):
    return ZODIACAL_S10[list(HELIO_LON_DEG).index(lon), list(ABS_BETA_DEG).index(beta)]


@pytest.mark.parametrize(
    "lon, beta, s10",
    [
        (15, 0, 9000),
        (30, 0, 1940),
        (90, 0, 202),
        (180, 0, 180),
        (90, 60, 67),
        (180, 30, 105),
        (0, 75, 78),
        (150, 75, 56),
        (60, 45, 105),
        (120, 60, 60),
    ],
)
def test_spot_values_match_table_16(lon, beta, s10):
    """Values read off Table 16 of Leinert et al. (1998)."""
    assert _at(lon, beta) == s10


def test_grid_shape_and_order():
    """Strictly increasing axes and a table of matching shape."""
    assert ZODIACAL_S10.shape == (len(HELIO_LON_DEG), len(ABS_BETA_DEG))
    assert np.all(np.diff(HELIO_LON_DEG) > 0) and np.all(np.diff(ABS_BETA_DEG) > 0)
    assert HELIO_LON_DEG[[0, -1]].tolist() == [0, 180] and ABS_BETA_DEG[[0, -1]].tolist() == [0, 90]


def test_the_pole_is_one_value():
    """The beta = 90 column is the single ecliptic-pole value, 60 S10."""
    assert POLE_S10 == 60 and np.all(ZODIACAL_S10[:, -1] == POLE_S10)


def test_blanks_are_only_near_the_sun():
    """Only lambda - lambda_sun <= 10 and beta <= 10 are missing, and the fill touches nothing else."""
    blank = np.isnan(ZODIACAL_S10)
    lon, beta = np.meshgrid(HELIO_LON_DEG, ABS_BETA_DEG, indexing="ij")
    assert np.all((lon[blank] <= 10) & (beta[blank] <= 10))
    np.testing.assert_array_equal(ZODIACAL_S10_FILLED[~blank], ZODIACAL_S10[~blank])
    assert np.all(np.isfinite(ZODIACAL_S10_FILLED))


def test_interpolation_covers_the_sky_without_extrapolating():
    """Every (lambda - lambda_sun, |beta|) in 0-180 x 0-90 is inside the grid, and the pole gives 60 S10."""
    f = RegularGridInterpolator((HELIO_LON_DEG, ABS_BETA_DEG), ZODIACAL_S10_FILLED, bounds_error=True)
    rng = np.random.default_rng(0)
    pts = np.column_stack([rng.uniform(0, 180, 1000), rng.uniform(0, 90, 1000)])
    assert np.all(np.isfinite(f(pts)))
    np.testing.assert_allclose(f([[0, 90], [97, 90], [180, 90]]), 60.0)
