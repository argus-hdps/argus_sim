"""HET DIMM seeing model, the per-band seeing wavelength scaling and the combined two-band depth."""

import astropy.time as atime
import numpy as np
import pytest

from argus_sim.observatory import het_seeing_by_ratchet, het_site_seeing, seeing_wavelength_factor


def _plan(n_nights=400, start="2029-01-01T01:00", step_min=16.0, per_night=36):
    """Ratchet mid-times and nights: ``per_night`` ratchets ``step_min`` apart on consecutive nights."""
    t0 = atime.Time(start).mjd
    mjd = np.concatenate([t0 + n + np.arange(per_night) * step_min / 1440.0 for n in range(n_nights)])
    nights = np.repeat(np.arange(n_nights) + 70000, per_night)
    return atime.Time(mjd, format="mjd"), nights


def test_het_seeing_month_medians_and_spread():
    """Each month's median and the between/within-night spreads of ln FWHM come back from a long draw."""
    t, nights = _plan(n_nights=730)
    s = het_seeing_by_ratchet(t, nights, seed=3)
    months = np.array([(ti - 6 / 24).datetime.month for ti in t[:: 36]]).repeat(36)
    for m in (1, 8):
        sel = months == m
        assert np.median(s[sel]) == pytest.approx(het_site_seeing[m]["median"], rel=0.05)
        ls = np.log(s[sel]).reshape(-1, 36)
        assert ls.mean(1).std() == pytest.approx(
            np.hypot(het_site_seeing[m]["sigma_night"], het_site_seeing[m]["sigma_within"] * 0.45), rel=0.25
        )
        assert (ls - ls.mean(1, keepdims=True)).std() == pytest.approx(het_site_seeing[m]["sigma_within"], rel=0.25)


def test_het_seeing_within_night_correlation():
    """Consecutive ratchets 16 min apart correlate as exp(-16 / 60) in the within-night residual."""
    t, nights = _plan(n_nights=600)
    ls = np.log(het_seeing_by_ratchet(t, nights, seed=1)).reshape(-1, 36)
    r = ls - ls.mean(1, keepdims=True)
    rho = np.corrcoef(r[:, :-1].ravel(), r[:, 1:].ravel())[0, 1]
    assert rho == pytest.approx(np.exp(-16 / 60), abs=0.06)


def test_het_seeing_is_shard_invariant():
    """A sub-span (a shard, or the weather-culled nights) draws the same seeing as the full plan."""
    t, nights = _plan(n_nights=20)
    full = het_seeing_by_ratchet(t, nights, seed=7)
    keep = np.isin(nights, nights[::72])  # every other night
    part = het_seeing_by_ratchet(t[keep], nights[keep], seed=7)
    np.testing.assert_array_equal(part, full[keep])
    assert not np.array_equal(het_seeing_by_ratchet(t, nights, seed=8), full)


def test_seeing_wavelength_factor():
    """Kolmogorov (lambda / ref)^-0.2, and no scaling without a reference wavelength."""
    assert seeing_wavelength_factor(450.0, 500.0) == pytest.approx((450 / 500) ** -0.2)
    assert seeing_wavelength_factor(650.0, 500.0) < 1.0 < seeing_wavelength_factor(450.0, 500.0)
    assert seeing_wavelength_factor(650.0, None) == 1.0


def test_band_effective_wavelengths():
    """The survey bands' photon-weighted effective wavelengths fall inside their passbands."""
    from argus_sim import ABPhot, SystemThroughput
    from argus_sim.spectral_sky import build_band_params

    tp = SystemThroughput(filters={"beta": True, "rho": True})
    ab = ABPhot(throughput=tp)
    bp = build_band_params(["beta", "rho"], tp, ab)
    assert 400 < bp["beta"]["lambda_eff_nm"] < 500
    assert 580 < bp["rho"]["lambda_eff_nm"] < 760


def test_combined_flat_fnu_limit():
    """Two bands at the same limit stack 1.25 log10 2 deeper; one band alone gives its own limit."""
    m = np.array([[20.0, 20.0], [20.0, 0.0]])
    ok = np.array([[True, True], [True, False]])
    comb = 1.25 * np.log10(np.where(ok, 10 ** (0.8 * m), 0.0).sum(1))
    assert comb[0] == pytest.approx(20.0 + 1.25 * np.log10(2))
    assert comb[1] == pytest.approx(20.0)


def test_enclosure_seeing_draws_and_sum(tmp_path):
    """Inverse-CDF draws follow the percentile table and are capped; FWHMs add as a 5/3-power sum."""
    from argus_sim.observatory import add_seeing, enclosure_seeing_by_ratchet, load_enclosure_seeing

    p = tmp_path / "enc.csv"
    p.write_text("percentile,combined_arcsec\n10,0.01\n50,0.05\n90,0.25\n99,0.42\n")
    tab = load_enclosure_seeing(str(p))
    e = enclosure_seeing_by_ratchet(tab, 20000, np.arange(20000), clip_arcsec=0.35)
    assert np.median(e) == pytest.approx(0.05, abs=0.005)
    assert np.percentile(e, 90) == pytest.approx(0.25, abs=0.02)
    assert e.max() <= 0.35 and (e == 0.35).mean() == pytest.approx(0.05, abs=0.01)
    np.testing.assert_array_equal(e[100:200], enclosure_seeing_by_ratchet(tab, 20000, np.arange(20000), 0.35)[100:200])
    assert add_seeing(1.0, 0.0) == pytest.approx(1.0)
    assert add_seeing(1.0, 1.0) == pytest.approx(2 ** 0.6)
    assert add_seeing(1.05, 0.25) == pytest.approx((1.05 ** (5 / 3) + 0.25 ** (5 / 3)) ** 0.6)


def test_mcdonald_atmosphere_matches_angione():
    """The adjusted profile reproduces the McDonald u, b, v means and keeps tau above the site's Rayleigh depth."""
    from importlib.resources import files

    from argus_sim.atmosphere import ANGIONE_1986, adjust_to_mcdonald, isa_pressure_mb, rayleigh_tau

    ref = np.loadtxt(str(files("argus_sim").joinpath("data", "throughputs", "pachon_modtran_atm_aerosols.txt")), skiprows=1)
    T, fit = adjust_to_mcdonald(ref[:, 0], ref[:, 1])
    for a in ANGIONE_1986.values():
        k = -2.5 * np.log10(np.interp(a["lam_nm"], ref[:, 0], T))
        assert k == pytest.approx(a["k"], abs=0.01)
    assert np.all(-np.log(T) >= rayleigh_tau(ref[:, 0], isa_pressure_mb(2070.0)) - 1e-9)
    shipped = np.loadtxt(str(files("argus_sim").joinpath("data", "throughputs", "mcdonald_adjusted_atm.txt")), skiprows=1)
    np.testing.assert_allclose(shipped[:, 1], T, rtol=1e-8, atol=1e-10)


def test_system_throughput_reads_the_atmosphere_file():
    """atmosphere_file selects the zenith profile; the default stays the Pachon one."""
    from argus_sim import SystemThroughput

    p = SystemThroughput(filters={"beta": True}, atmosphere_file="pachon_modtran_atm_aerosols.txt")
    m = SystemThroughput(filters={"beta": True}, atmosphere_file="mcdonald_adjusted_atm.txt")
    i = np.argmin(abs(p.wav.value - 450))
    assert m.filt_wav.atmosphere[i] > p.filt_wav.atmosphere[i]
    assert SystemThroughput(filters={"beta": True}).atmosphere_file.endswith("pachon_modtran_atm_aerosols.txt")
