"""Relative illumination (telescope.relative_illumination_path): the table, its interpolation and the pair scaling."""

import numpy as np
import pytest

from argus_sim.config import Config
from argus_sim.throughput import illuminate, load_relative_illumination, relative_illumination_at


@pytest.fixture
def table(tmp_path):
    """Write a two-band table, rho rows out of order, and read it."""
    p = tmp_path / "ri.csv"
    p.write_text("band,theta_deg,rel_illum\nbeta,0.0,1.0\nbeta,2.0,0.8\nrho,2.0,0.9\nrho,0.0,1.0\n")
    return load_relative_illumination(str(p))


def test_table_is_linear_in_angle_and_flat_beyond_its_ends(table):
    """Linear between rows, flat past the last one; an unknown band is refused."""
    np.testing.assert_allclose(relative_illumination_at(table, "beta", [0.0, 1.0, 2.0, 3.0]), [1.0, 0.9, 0.8, 0.8])
    np.testing.assert_allclose(relative_illumination_at(table, "rho", [1.0]), [0.95])  # rows sorted on read
    with pytest.raises(ValueError):
        relative_illumination_at(table, "V", [0.0])


@pytest.mark.parametrize("v", ["0.0", "-0.1", "1.6", "nan"])
def test_bad_values_are_refused(tmp_path, v):
    """Illuminations outside (0, 1.5] are refused."""
    p = tmp_path / "bad.csv"
    p.write_text(f"band,theta_deg,rel_illum\nbeta,0.0,{v}\n")
    with pytest.raises(ValueError):
        load_relative_illumination(str(p))


def test_illumination_scales_signal_and_sky_but_not_the_floor():
    """Sky and signal scale; the read-noise and dark floor does not."""
    floor, sky, T = 2.0, 30.0, 0.5
    B, Tp = illuminate(floor + sky, T, 0.8, floor)
    assert B == pytest.approx(floor + 0.8 * sky) and Tp == pytest.approx(0.4)
    # sky-limited: the weight T^2 S / B falls by the illumination, so the depth by 1.25 log10 of it
    B, Tp = illuminate(1e-9 + sky, T, 0.8, 1e-9)
    assert (Tp**2 / B) / (T**2 / sky) == pytest.approx(0.8, rel=1e-6)
    # read-noise-limited: by its square
    B, Tp = illuminate(floor + 1e-9, T, 0.8, floor)
    assert (Tp**2 / B) / (T**2 / floor) == pytest.approx(0.64, rel=1e-6)


def test_config_default_is_off():
    """No table unless configured."""
    assert Config(sim_version="t").telescope.relative_illumination_path is None
