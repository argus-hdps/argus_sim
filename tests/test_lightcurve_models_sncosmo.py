"""The sncosmo wrapper of argus_sim.lightcurve.models."""

import numpy as np
import pytest

from argus_sim.lightcurve.models import from_sncosmo, register_bandpasses
from argus_sim.lightcurve.models._sncosmo import BANDFLUX_CHUNK

T0_MJD = 62000.0


def test_sncosmo_wrapper_matches_bandflux_and_is_dark_outside_the_model():
    sncosmo = pytest.importorskip("sncosmo")
    names = register_bandpasses()
    sn = sncosmo.Model("salt2")
    sn.set(z=0.04, t0=T0_MJD, x1=0.0, c=0.0)
    sn.set_source_peakabsmag(-19.3, "bessellb", "ab")
    f = from_sncosmo(sn)
    t = np.array([sn.mintime() - 1, T0_MJD, T0_MJD + 10, sn.maxtime() + 1])
    for b in ("beta", "rho"):
        m = f(t, b)
        assert np.isinf(m[[0, -1]]).all()
        np.testing.assert_allclose(m[1:3], sn.bandmag(names[b], "ab", t[1:3]), atol=1e-9)
    with pytest.raises(KeyError, match="bandpass"):
        f(t, "g")


def test_sncosmo_wrapper_chunks_long_inputs_without_changing_the_fluxes():
    """More epochs than one bandflux chunk, unsorted and in both bands, give sncosmo's own magnitudes."""
    sncosmo = pytest.importorskip("sncosmo")
    names = register_bandpasses()
    sn = sncosmo.Model("salt2")
    sn.set(z=0.04, t0=T0_MJD, x1=0.0, c=0.0)
    sn.set_source_peakabsmag(-19.3, "bessellb", "ab")
    rng = np.random.default_rng(3)
    n = 2 * BANDFLUX_CHUNK + 17
    t = rng.uniform(sn.mintime() + 0.1, sn.maxtime() - 0.1, n)
    band = rng.choice(["beta", "rho"], n)
    m = from_sncosmo(sn)(t, band)
    for b in ("beta", "rho"):
        k = band == b
        np.testing.assert_allclose(m[k], sn.bandmag(names[b], "ab", t[k]), atol=1e-9)
