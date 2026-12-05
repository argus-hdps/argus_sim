"""The MulensModel wrapper of argus_sim.lightcurve.models."""

import astropy.table as tbl
import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.time import Time

from argus_sim.lightcurve import inject
from argus_sim.lightcurve.models import from_mulens, heliocentric_correction_days

mm = pytest.importorskip("MulensModel")

ZP = {
    "beta": {"zp_photons_per_sec": 799612683.97, "band_qe": 0.62771},
    "rho": {"zp_photons_per_sec": 836648274.55, "band_qe": 0.45953},
}
T0_MJD = 62000.0
T0_JD = T0_MJD + 2400000.5


def _paczynski(t, t0, u0, te):
    uu = np.hypot(u0, (t - t0) / te)
    return (uu**2 + 2) / (uu * np.sqrt(uu**2 + 4))


def _vis(mjd, band="beta", exptime=60.0, ra=None, dec=None):
    mjd = np.atleast_1d(np.asarray(mjd, float))
    n = len(mjd)
    v = tbl.Table(
        {
            "mjd": mjd,
            "band": np.broadcast_to(np.asarray(band), (n,)).astype(str),
            "exptime_s": np.full(n, exptime),
            "n_frames": np.ones(n, int),
            "sigma_bkg_e": np.full(n, 40.0),
            "throughput": np.full(n, 0.55),
            "tel_id": np.zeros(n, int),
            "subarray": np.zeros(n, int),
            "ratchet": np.zeros(n, int),
            "night": np.full(n, int(T0_MJD), int),
        }
    )
    if ra is not None:
        v.meta.update(ra=ra, dec=dec)
    return v


# ---------------------------------------------------------------- MulensModel


def test_point_lens_follows_paczynski():
    model = mm.Model({"t_0": T0_JD, "u_0": 0.1, "t_E": 20.0})
    f = from_mulens(model, baseline=18.0, time_system="jd")
    t = T0_MJD + np.linspace(-60, 60, 241)
    for b in ("beta", "rho"):
        expect = 18.0 - 2.5 * np.log10(_paczynski(t, T0_MJD, 0.1, 20.0))
        np.testing.assert_allclose(f(t, b), expect, atol=1e-9)


def test_blending_dilutes_the_magnification_per_band():
    model = mm.Model({"t_0": T0_JD, "u_0": 0.1, "t_E": 20.0})
    f = from_mulens(
        model, baseline={"beta": 18.0, "rho": 17.0}, source_fraction={"beta": 0.5, "rho": 1.0}, time_system="jd"
    )
    a = _paczynski(T0_MJD, T0_MJD, 0.1, 20.0)
    assert f([T0_MJD], "beta")[0] == pytest.approx(18.0 - 2.5 * np.log10(0.5 * a + 0.5))
    assert f([T0_MJD], "rho")[0] == pytest.approx(17.0 - 2.5 * np.log10(a))
    far = T0_MJD + 1e4
    np.testing.assert_allclose(f([far, far], ["beta", "rho"]), [18.0, 17.0], atol=1e-6)


def test_bad_arguments_are_refused():
    model = mm.Model({"t_0": T0_JD, "u_0": 0.1, "t_E": 20.0})
    with pytest.raises(ValueError, match="source_fraction"):
        from_mulens(model, baseline=18.0, source_fraction=0.0)
    with pytest.raises(ValueError, match="time_system"):
        from_mulens(model, baseline=18.0, time_system="bjd")
    with pytest.raises(ValueError, match="two sources"):
        from_mulens(model, baseline=18.0, source_flux_ratio=0.5)
    with pytest.raises(KeyError, match="baseline"):
        from_mulens(model, baseline={"beta": 18.0}, time_system="jd")([T0_MJD], "rho")
    binary_source = mm.Model({"t_0_1": T0_JD, "u_0_1": 0.1, "t_0_2": T0_JD + 10, "u_0_2": 0.2, "t_E": 20.0})
    with pytest.raises(ValueError, match="source_flux_ratio"):
        from_mulens(binary_source, baseline=18.0)


def test_two_sources_take_a_flux_ratio_per_band():
    model = mm.Model({"t_0_1": T0_JD, "u_0_1": 0.1, "t_0_2": T0_JD + 10, "u_0_2": 0.2, "t_E": 20.0})
    f = from_mulens(model, baseline=18.0, source_flux_ratio={"beta": 0.2, "rho": 1.0}, time_system="jd")
    t = np.array([T0_MJD, T0_MJD + 10])
    for b, q in (("beta", 0.2), ("rho", 1.0)):
        a = (_paczynski(t, T0_MJD, 0.1, 20.0) + q * _paczynski(t, T0_MJD + 10, 0.2, 20.0)) / (1 + q)
        np.testing.assert_allclose(f(t, b), 18.0 - 2.5 * np.log10(a), atol=1e-9)


def test_heliocentric_correction_matches_astropy_at_the_site():
    coords = SkyCoord(270.0, -29.0, unit="deg")
    mcdonald = EarthLocation.from_geodetic(-104.02 * u.deg, 30.68 * u.deg, 2070 * u.m)
    jd = T0_JD + np.array([0.0, 37.3, 91.25, 182.6, 300.9])
    exact = Time(jd, format="jd", scale="utc", location=mcdonald).light_travel_time(coords, kind="heliocentric")
    np.testing.assert_allclose(heliocentric_correction_days(jd, coords) * 86400, exact.to_value(u.s), atol=0.1)
    assert np.abs(exact.to_value(u.s)).max() < 500.5


def test_hjd_is_the_default_time_system():
    coords = "18:00:00 -29:00:00"
    model = mm.Model({"t_0": T0_JD, "u_0": 0.01, "t_E": 2.0})
    t = T0_MJD + np.linspace(-0.2, 0.2, 9)
    hjd = from_mulens(model, baseline=18.0, coords=coords)(t, "beta")
    shift = heliocentric_correction_days(t + 2400000.5, SkyCoord(coords, unit=(u.hourangle, u.deg)))
    np.testing.assert_allclose(hjd, 18.0 - 2.5 * np.log10(_paczynski(t + shift, T0_MJD, 0.01, 2.0)), atol=1e-9)
    with pytest.raises(ValueError, match="position"):
        from_mulens(mm.Model({"t_0": T0_JD, "u_0": 0.1, "t_E": 20.0}), baseline=18.0)([T0_MJD], "beta")


def test_parallax_takes_its_position_from_the_visits():
    params = {"t_0": T0_JD, "u_0": 0.1, "t_E": 40.0, "pi_E_N": 0.3, "pi_E_E": -0.2}
    t = T0_MJD + np.linspace(-80, 80, 33)
    explicit = from_mulens(mm.Model(params), baseline=18.0, coords="18:00:00 +29:00:00")
    follows = from_mulens(mm.Model(params), baseline=18.0)
    np.testing.assert_allclose(
        follows(t, "beta", vis=_vis(t, ra=270.0, dec=29.0, exptime=0.0)), explicit(t, "beta"), atol=1e-9
    )
    other = from_mulens(mm.Model(params), baseline=18.0, coords="06:00:00 +29:00:00")
    np.testing.assert_allclose(
        follows(t, "beta", vis=_vis(t, ra=90.0, dec=29.0, exptime=0.0)), other(t, "beta"), atol=1e-9
    )
    assert not np.allclose(explicit(t, "beta"), other(t, "beta"))
    with pytest.raises(ValueError, match="parallax"):
        from_mulens(mm.Model(params), baseline=18.0, time_system="jd")(t, "beta")
    with pytest.raises(ValueError, match="arcsec"):
        explicit(t, "beta", vis=_vis(t, ra=271.0, dec=29.0))


def test_exposures_are_averaged_in_flux_about_mid_exposure():
    model = mm.Model({"t_0": T0_JD, "u_0": 0.001, "t_E": 0.5})
    t = T0_MJD + np.array([-0.002, -0.0003, 0.0, 0.01])
    vis = _vis(t)
    mid = from_mulens(model, baseline=18.0, time_system="jd")(t, "beta", vis=vis)
    np.testing.assert_allclose(mid, 18.0 - 2.5 * np.log10(_paczynski(t + 30 / 86400, T0_MJD, 0.001, 0.5)))
    n = 64
    avg = from_mulens(model, baseline=18.0, time_system="jd", n_sub=n)(t, "beta", vis=vis)
    sub = t[:, None] + (np.arange(n) + 0.5)[None, :] / n * 60 / 86400
    expect = 18.0 - 2.5 * np.log10(_paczynski(sub, T0_MJD, 0.001, 0.5).mean(axis=1))
    np.testing.assert_allclose(avg, expect, atol=1e-9)
    assert avg[1] > mid[1]  # the exposure that straddles the peak is fainter than its mid-exposure value


def test_outside_the_window_the_source_is_at_baseline():
    model = mm.Model({"t_0": T0_JD, "u_0": 0.1, "t_E": 20.0})
    f = from_mulens(model, baseline=18.0, time_system="jd", window=(T0_MJD - 50, T0_MJD + 50))
    assert f([T0_MJD - 51, T0_MJD + 51], "beta").tolist() == [18.0, 18.0]
    assert f([T0_MJD], "beta")[0] < 16.0


def test_inject_runs_a_microlensing_event():
    model = mm.Model({"t_0": T0_JD, "u_0": 0.05, "t_E": 10.0, "pi_E_N": 0.1, "pi_E_E": 0.1})
    t = T0_MJD + np.linspace(-30, 30, 200)
    vis = _vis(t, band=np.where(np.arange(200) % 2 == 0, "beta", "rho"), ra=300.0, dec=40.0)
    f = from_mulens(model, baseline={"beta": 17.5, "rho": 16.8}, source_fraction=0.8)
    lc = inject(vis, f, ZP, rng=np.random.default_rng(1), source_poisson=False)
    np.testing.assert_allclose(lc["mag_true"], f(t, vis["band"], vis=vis))
    assert lc["mag_true"].min() < 15.0 and lc["detected"].all()
