"""The physical (HITRAN + lab ozone + Rayleigh + fitted aerosol) McDonald zenith transmission."""

from importlib.resources import files

import numpy as np
import pytest

from argus_sim.atmosphere import ANGIONE_1986, MCDONALD_ALT_M, isa_pressure_mb, rayleigh_tau
from argus_sim.atmosphere_physical import (
    DEFAULT_PWV_MM,
    GRID_NM,
    OUTPUT_FILE,
    build_transmission,
    load_components,
    layers,
    molecular_taus,
)


def _shipped():
    return np.loadtxt(str(files("argus_sim").joinpath("data", "throughputs", OUTPUT_FILE)), skiprows=1)


@pytest.fixture(scope="module")
def comp():
    """Load the cached component spectra once per module."""
    return load_components()


def test_physical_atmosphere_matches_angione():
    """The shipped profile reproduces the 1960-1980 McDonald u, b, v mean extinction to 0.01 mag."""
    ship = _shipped()
    for a in ANGIONE_1986.values():
        k = -2.5 * np.log10(np.interp(a["lam_nm"], ship[:, 0], ship[:, 1]))
        assert k == pytest.approx(a["k"], abs=0.01)


def test_physical_atmosphere_above_site_rayleigh():
    """The optical depth never falls below the Rayleigh depth at the site's pressure."""
    ship = _shipped()
    np.testing.assert_allclose(ship[:, 0], GRID_NM)
    tau = -np.log(ship[:, 1])
    assert np.all(tau >= rayleigh_tau(ship[:, 0], isa_pressure_mb(MCDONALD_ALT_M)) - 1e-9)


def test_physical_atmosphere_loads_in_system_throughput():
    """SystemThroughput reads the file; it matches the file at 450 nm and is more transparent at 600 than 400 nm."""
    from argus_sim import SystemThroughput

    tp = SystemThroughput(filters={"beta": True}, atmosphere_file=OUTPUT_FILE)
    assert tp.atmosphere_file.endswith(OUTPUT_FILE)
    w, atm = tp.wav.value, tp.filt_wav.atmosphere
    ship = _shipped()
    assert np.interp(450.0, w, atm) == pytest.approx(np.interp(450.0, ship[:, 0], ship[:, 1]), rel=1e-4)
    assert np.interp(600.0, w, atm) > np.interp(400.0, w, atm)


def test_pwv_rescaling_changes_only_h2o_bands(comp):
    """Doubling the PWV deepens the H2O bands and leaves the transmission elsewhere unchanged."""
    lam, t1, f1 = build_transmission(DEFAULT_PWV_MM, components=comp)
    _, t2, f2 = build_transmission(2 * DEFAULT_PWV_MM, components=comp)
    assert (f1["D"], f1["N"]) == (f2["D"], f2["N"])  # the aerosol fit is held at the default state
    h2o = f1["taus"]["h2o"]
    dry = h2o < 1e-5
    assert dry.sum() > 0.2 * lam.size
    np.testing.assert_allclose(t2[dry], t1[dry], rtol=1.5e-5)
    # everywhere, the change in ln T is exactly the change in the H2O optical depth
    np.testing.assert_allclose(np.log(t1) - np.log(t2), f2["taus"]["h2o"] - h2o, atol=1e-12)
    band = (lam > 925) & (lam < 960)
    assert np.mean(t2[band]) < np.mean(t1[band]) - 0.05
    # only the H2O component differs among the molecular optical depths
    m1, m2 = molecular_taus(comp, DEFAULT_PWV_MM), molecular_taus(comp, 2 * DEFAULT_PWV_MM)
    for k in ("rayleigh", "ozone", "o2"):
        np.testing.assert_array_equal(m1[k], m2[k])
    assert np.all(m2["h2o"] >= m1["h2o"])


def test_shipped_file_regenerates_from_components(comp):
    """The shipped file is exactly what build_transmission makes from the cached components at the defaults."""
    lam, T, _ = build_transmission(components=comp)
    ship = _shipped()
    np.testing.assert_allclose(ship[:, 0], lam)
    np.testing.assert_allclose(ship[:, 1], T, rtol=1e-8, atol=1e-10)


def test_layers_above_first_top():
    """A site above the lowest layer top keeps only the layers above it, with the full column above the site."""
    lay = layers(alt_m=2635.0)
    assert lay[0]["z_km"][0] == pytest.approx(2.635)
    assert all(L["z_km"][1] > L["z_km"][0] for L in lay)


def test_default_atmosphere_is_physical_and_bounded():
    """The default profile is the physical one, and linear resampling keeps it within [0, 1]."""
    from argus_sim import SystemThroughput

    tp = SystemThroughput(filters={"beta": True, "rho": True})
    assert tp.atmosphere_file.endswith("mcdonald_physical_atm.txt")
    assert 0.0 <= tp.filt_wav["atmosphere"].min() and tp.filt_wav["atmosphere"].max() <= 1.0


def test_mcdonald_atmosphere_matches_angione():
    """The adjusted profile reproduces the McDonald u, b, v means and keeps tau above the site's Rayleigh depth."""
    from argus_sim.atmosphere import adjust_to_mcdonald

    ref = np.loadtxt(str(files("argus_sim").joinpath("data", "throughputs", "pachon_modtran_atm_aerosols.txt")), skiprows=1)
    T, fit = adjust_to_mcdonald(ref[:, 0], ref[:, 1])
    for a in ANGIONE_1986.values():
        k = -2.5 * np.log10(np.interp(a["lam_nm"], ref[:, 0], T))
        assert k == pytest.approx(a["k"], abs=0.01)
    assert np.all(-np.log(T) >= rayleigh_tau(ref[:, 0], isa_pressure_mb(MCDONALD_ALT_M)) - 1e-9)
    shipped = np.loadtxt(str(files("argus_sim").joinpath("data", "throughputs", "mcdonald_adjusted_atm.txt")), skiprows=1)
    np.testing.assert_allclose(shipped[:, 1], T, rtol=1e-8, atol=1e-10)


def test_system_throughput_reads_the_atmosphere_file():
    """atmosphere_file selects the zenith profile."""
    from argus_sim import SystemThroughput

    p = SystemThroughput(filters={"beta": True}, atmosphere_file="pachon_modtran_atm_aerosols.txt")
    m = SystemThroughput(filters={"beta": True}, atmosphere_file="mcdonald_adjusted_atm.txt")
    i = np.argmin(abs(p.wav.value - 450))
    assert m.filt_wav.atmosphere[i] > p.filt_wav.atmosphere[i]
