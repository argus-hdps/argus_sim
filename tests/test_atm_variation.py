"""Per-ratchet chromatic atmosphere (observatory.atm_variation): climatology, survey throughput, visit store, inject.

The store-level tests use the survey run named by ARGUS_LC_RUN (see conftest.py) and skip without it.
"""

import json
import os
import shutil
import warnings

import astropy.table as tbl
import astropy.time as atime
import numpy as np
import pyarrow.parquet as pq
import pytest

from argus_sim import atmosphere_model as am
from argus_sim.lightcurve import geometry as g
from argus_sim.lightcurve import inject
from argus_sim.lightcurve.photometry import color_term, sed_colors

ZP = {
    "beta": {"zp_photons_per_sec": 799614287.18, "band_qe": 0.79196},
    "rho": {"zp_photons_per_sec": 836648274.55, "band_qe": 0.45953},
}


# ------------------------------------------------------------------ climatology
def _plan(n_nights=40, per_night=6, seed=0):
    nights = np.repeat(61000 + np.arange(n_nights), per_night)
    seeds = np.random.default_rng(seed).integers(0, 2**63, size=len(nights))
    return nights, seeds


def test_climatology_is_reproducible_and_shard_safe():
    """Same seed, same states; a sub-span draws the full run's states; another seed differs."""
    nights, seeds = _plan()
    a = am.climatology_by_ratchet(nights, seeds, seed=3)
    b = am.climatology_by_ratchet(nights, seeds, seed=3)
    for k in am.ATM_KEYS:
        np.testing.assert_array_equal(a[k], b[k])
    # a sub-span (a shard) draws the same states for its ratchets
    sub = slice(60, 150)
    s = am.climatology_by_ratchet(nights[sub], seeds[sub], seed=3)
    for k in am.ATM_KEYS:
        np.testing.assert_array_equal(s[k], a[k][sub])
    # another run seed draws other nights
    c = am.climatology_by_ratchet(nights, seeds, seed=4)
    assert not np.allclose(c["atm_pwv_mm"], a["atm_pwv_mm"])


def test_climatology_is_per_night_with_a_small_aerosol_jitter():
    """Night-level draws with the configured spreads; only tau_a500 varies within a night."""
    nights, seeds = _plan(n_nights=400, per_night=4)
    a = am.climatology_by_ratchet(nights, seeds, seed=1)
    per_night = lambda k: a[k].reshape(-1, 4)  # noqa: E731
    for k in ("atm_alpha", "atm_pwv_mm", "atm_ozone_du"):
        assert np.all(per_night(k) == per_night(k)[:, :1])
    lt = np.log10(per_night("atm_tau_a500"))
    assert 0.03 < np.std(lt - lt.mean(1, keepdims=True)) * np.sqrt(4 / 3) < 0.07  # within-night jitter, 0.05 dex
    assert 0.25 < np.std(lt.mean(1)) < 0.35  # night to night, 0.3 dex
    assert np.median(a["atm_pwv_mm"]) == pytest.approx(5.0, rel=0.1)
    assert np.mean(a["atm_ozone_du"]) == pytest.approx(300.0, abs=3.0)
    assert np.std(per_night("atm_alpha")[:, 0]) == pytest.approx(0.3, rel=0.15)
    np.testing.assert_array_equal(a["atm_pressure_hpa"], am.AtmosphereParams().pressure_hpa)


def test_default_state_leaves_the_throughput_unchanged_and_interpolation_is_accurate():
    """The default state gives dmag exactly 0, and the interpolation matches the closed form."""
    for b, t in am.dmag_table(am.AtmosphereParams()).items():
        np.testing.assert_array_equal(t, 0.0)
    q = am.AtmosphereParams(tau_a500=0.6, alpha=2.2, pwv_mm=12.0, ozone_du=260.0)  # 10x the default aerosol
    tab = am.dmag_table(q)
    x = np.linspace(1.0, 3.0, 61)
    ext, ref = am.band_extinction(q, x), am.band_extinction(am.AtmosphereParams(), x)
    for b in tab:
        err = am.dmag_at(am.ATM_AIRMASS_GRID, tab[b], x) - (ext[b] - ref[b])
        assert np.max(np.abs(err)) < 1e-4
        # one table per row gives the same as the shared table
        rows = np.broadcast_to(tab[b], (len(x), len(am.ATM_AIRMASS_GRID)))
        np.testing.assert_array_equal(
            am.dmag_at(am.ATM_AIRMASS_GRID, rows, x), am.dmag_at(am.ATM_AIRMASS_GRID, tab[b], x)
        )


# ------------------------------------------------------------------ survey worker
@pytest.fixture(scope="module")
def survey():
    """Return a Survey with stub sharpness tables."""
    from argus_sim.survey import Survey

    sv = Survey(with_cradle=False)
    sv._sharpness_tables = {b: (np.array([0.0]), np.array([0.5, 4.0]), np.full((1, 2), 0.05)) for b in ("beta", "rho")}
    return sv


def test_worker_scales_the_throughput_by_the_ratchet_state(survey):
    """The ratchet's throughput carries its state's extinction change; the default state is bit-identical."""
    from argus_sim.spectral_sky import build_band_params

    bp = build_band_params(["beta", "rho"], survey.throughputs, survey.ab)
    t = atime.Time("2026-06-15T06:00:00")
    grid = tbl.Table(
        {"alt": np.array([80.0, 45.0, 80.0, 45.0]), "az": np.zeros(4), "filter": np.array(["beta"] * 2 + ["rho"] * 2)}
    )
    args = (0, t, bp, 0.87, 0.15, None, None, 7)
    off = survey._proc_ratchet(*args, n_dark=14, grid_tab=grid)
    default = {k: float(v) for k, v in zip(am.ATM_KEYS, am.AtmosphereParams())}
    same = survey._proc_ratchet(*args, n_dark=14, grid_tab=grid, atm=default)
    np.testing.assert_array_equal(same["signal_tp"], off["signal_tp"])  # the default state is the grey-only model
    np.testing.assert_array_equal(same["bkg_e"], off["bkg_e"])
    assert same["seeing"] == off["seeing"] and same["transparency"] == off["transparency"]  # no extra rng draw
    hazy = dict(default, atm_tau_a500=2 * am.DEFAULT_TAU_A500)
    res = survey._proc_ratchet(*args, n_dark=14, grid_tab=grid, atm=hazy)
    assert res["atm"] == hazy
    X = off["airmass"]
    ext = am.band_extinction(am.params_from_record(hazy), X, model=survey.atm_band_model())
    ref = am.band_extinction(am.AtmosphereParams(), X, model=survey.atm_band_model())
    band = np.asarray(grid["filter"])
    want = np.where(band == "beta", ext["beta"] - ref["beta"], ext["rho"] - ref["rho"])
    got = -2.5 * np.log10(res["signal_tp"] / off["signal_tp"])
    np.testing.assert_allclose(got, want, atol=1e-4)
    assert np.all(got > 0) and got[1] > got[0]  # more aerosol: fainter, more so at higher airmass


# ------------------------------------------------------------------ visit store throughput
TABLE = {"airmass": [1.0, 2.0], "log_tp": [[np.log(0.8), np.log(0.6)], [np.log(0.9), np.log(0.7)]]}


def test_store_throughput_without_atmosphere_is_unchanged_and_with_it_needs_the_tables():
    """Old tables ignore atm_dmag; new tables apply it per row and band and require it."""
    band, X, tr = np.array([0, 1]), np.array([1.0, 1.5]), np.array([1.0, 0.5])
    old = g.throughput(TABLE, band, X, tr)
    np.testing.assert_array_equal(g.throughput(TABLE, band, X, tr, atm_dmag=np.ones((2, 2, 3))), old)
    grid = [0.0, 1.0, 2.0]
    t = dict(TABLE, atm_airmass=grid)
    dmag = np.zeros((2, 2, 3))
    dmag[0, 0] = [0.0, 0.1, 0.2]  # row 0, band 0
    dmag[1, 1] = [0.0, 0.2, 0.4]  # row 1, band 1
    out = g.throughput(t, band, X, tr, atm_dmag=dmag)
    np.testing.assert_allclose(out, old * 10 ** (-0.4 * np.array([0.1, 0.3])))
    with pytest.raises(ValueError):
        g.throughput(t, band, X, tr)


# ------------------------------------------------------------------ inject with an SED
def _visits(n=40, seed=0, atm=True, state=None):
    rng = np.random.default_rng(seed)
    v = tbl.Table(
        {
            "mjd": 62000.0 + np.arange(n) / 1440.0,
            "band": np.where(np.arange(n) % 2 == 0, "beta", "rho"),
            "tel_id": rng.integers(0, 1200, n),
            "exptime_s": np.full(n, 60.0),
            "n_frames": np.ones(n, dtype=int),
            "sigma_bkg_e": rng.uniform(35.0, 50.0, n),
            "throughput": rng.uniform(0.45, 0.62, n),
            "airmass": np.repeat([1.0, 2.0], n // 2),
            "ratchet": np.repeat([0, 1], n // 2),
        }
    )
    if atm:
        for k, val in zip(am.ATM_KEYS, state or am.AtmosphereParams()):
            v[k] = np.full(n, float(val))
    return v


def _const(mag):
    return lambda mjd, band: np.full(len(mjd), mag)


def _flat(lam_nm):
    return np.ones_like(np.asarray(lam_nm, np.float64))


@pytest.mark.parametrize("cadence", ["slot", "native"])
def test_inject_with_atmosphere_columns_or_a_flat_sed_is_unchanged(cadence):
    """Atmosphere columns without sed change nothing; a flat-f_nu SED has no colour and no colour term."""
    with_cols, without = _visits(), _visits(atm=False)
    ref = inject(without, _const(17.0), ZP, rng=np.random.default_rng(5), cadence=cadence)
    a = inject(with_cols, _const(17.0), ZP, rng=np.random.default_rng(5), cadence=cadence)
    assert a.colnames == ref.colnames
    for k in ref.colnames:
        np.testing.assert_array_equal(np.asarray(a[k]), np.asarray(ref[k]))
    for vis in (with_cols, without):
        b = inject(vis, _const(17.0), ZP, rng=np.random.default_rng(5), cadence=cadence, sed=_flat, sed_band="beta")
        np.testing.assert_allclose(b["color_term"], 0.0, atol=1e-12)
        for k in ref.colnames:
            if ref[k].dtype.kind == "f":
                np.testing.assert_allclose(np.asarray(b[k], float), np.asarray(ref[k], float), rtol=1e-12, atol=1e-12)
            else:
                np.testing.assert_array_equal(np.asarray(b[k]), np.asarray(ref[k]))


def test_inject_with_an_sed_sets_the_colours_and_the_colour_term():
    """The model sets sed_band; the other band gets the SED's colour; electrons are scaled by the colour term."""
    vis = _visits()
    ref = inject(vis, _const(17.0), ZP, rng=np.random.default_rng(5))
    seen = []

    def model(mjd, band):
        seen.append(set(np.asarray(band).astype(str)))
        return np.full(len(mjd), 17.0)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = inject(vis, model, ZP, rng=np.random.default_rng(5), sed=3500.0, sed_band="rho")
    assert seen == [{"rho"}]  # the model is only asked for the normalisation band
    col = sed_colors(3500.0, "rho")
    assert col["rho"] == 0.0 and col["beta"] > 1.0  # a 3,500 K star is red
    off = np.where(np.asarray(vis["band"]) == "beta", col["beta"], 0.0)
    ct = color_term(vis, 3500.0)
    np.testing.assert_allclose(out["color_term"], ct)
    np.testing.assert_allclose(out["mag_true"], 17.0 + off)  # natural-system magnitude above the atmosphere
    np.testing.assert_allclose(out["flux_true_e"], ref["flux_true_e"] * 10 ** (-0.4 * (off + ct)), rtol=1e-12)
    # a callable f_nu(lambda) gives the same as the temperature
    np.testing.assert_allclose(color_term(vis, am.blackbody_fnu(3500.0)), ct)


def test_inject_with_an_sed_passes_the_visits_to_a_model_that_wants_them():
    """A model with a vis parameter still gets the rows, and is evaluated in sed_band."""
    vis = _visits()

    def model(mjd, band, vis):
        assert len(vis) == len(mjd) and set(np.asarray(band).astype(str)) == {"beta"}
        return 17.0 + 0.1 * np.asarray(vis["airmass"])

    out = inject(vis, model, ZP, rng=np.random.default_rng(5), sed=6000.0, sed_band="beta")
    off = np.where(np.asarray(vis["band"]) == "rho", sed_colors(6000.0, "beta")["rho"], 0.0)
    np.testing.assert_allclose(out["mag_true"], 17.0 + 0.1 * np.asarray(vis["airmass"]) + off)


def test_inject_without_atmosphere_columns_uses_the_default_state():
    """Without atm_* columns the colour term is that of the default state, which the survey throughput assumed."""
    out = inject(_visits(atm=False), _const(17.0), ZP, rng=np.random.default_rng(5), sed=4000.0, sed_band="beta")
    np.testing.assert_allclose(out["color_term"], color_term(_visits(), 4000.0), rtol=1e-12)


def test_inject_needs_sed_and_sed_band_together():
    """Sed without sed_band, or sed_band without sed, is refused."""
    vis = _visits()
    with pytest.raises(ValueError, match="sed_band"):
        inject(vis, _const(17.0), ZP, rng=np.random.default_rng(5), sed=4000.0)
    with pytest.raises(ValueError, match="only used with sed"):
        inject(vis, _const(17.0), ZP, rng=np.random.default_rng(5), sed_band="beta")
    with pytest.raises(KeyError, match="sed_band"):
        inject(vis, _const(17.0), ZP, rng=np.random.default_rng(5), sed=4000.0, sed_band="zz")


@pytest.mark.parametrize(
    ("sed", "error", "match"),
    [
        (True, TypeError, "blackbody temperature"),
        (np.ones(10), TypeError, "blackbody temperature"),
        (-3000.0, ValueError, "positive"),
        (lambda lam: -np.ones_like(lam), ValueError, "non-negative"),
        (lambda lam: np.where(np.asarray(lam) > 540.0, 1.0, np.nan), ValueError, "finite"),
        (lambda lam: np.zeros_like(lam), ValueError, "zero throughout band"),
    ],
)
def test_inject_refuses_a_bad_sed(sed, error, match):
    """A bool, an array, a non-positive temperature, a negative or non-finite SED, or one dark in a band."""
    with pytest.raises(error, match=match):
        inject(_visits(), _const(17.0), ZP, rng=np.random.default_rng(5), sed=sed, sed_band="beta")


def test_natural_mags_are_ab_for_a_flat_source_and_match_the_full_system_electrons():
    """A flat 0-mag AB source is 0 mag in every band, and the magnitudes agree with ABPhot.electrons_from_sed.

    Without atmosphere, with the optics curve, and with the band-averaged optics when band_model drops the curve.
    """
    import astropy.units as u

    from argus_sim.ab_system import ABPhot

    m0 = am.natural_mags(lambda lam: np.full(np.shape(lam), 10 ** (-0.4 * 48.60)))
    for v in m0.values():
        assert v == pytest.approx(0.0, abs=1e-9)
    ab = ABPhot()
    lam = np.linspace(300.0, 1100.0, 8001) * u.nm
    unit = u.erg / u.s / u.cm**2 / u.Hz
    no_curve = am.band_model(optics=False)
    for T in (3500.0, 10000.0):
        f = am.blackbody_fnu(T)
        for curve, model in ((True, None), (False, no_curve)):
            nat = am.natural_mags(f, model)
            for b in ("beta", "rho"):
                e = ab.electrons_from_sed(b, lam, f(lam.value) * unit, airmass=0.0, optics_curve=curve).value
                e0 = ab.electrons_from_sed(b, lam, np.ones(lam.size) * unit, airmass=0.0, optics_curve=curve).value
                # m_b of the SED relative to a flat source of the same f_nu scale (0 mag at f_nu = 1)
                assert nat[b] + 48.60 == pytest.approx(-2.5 * np.log10(e / e0), abs=1e-3)


@pytest.mark.parametrize(("band", "expected", "tol"), [("beta", 33.9, 1.0), ("rho", 10.6, 1.2)])
def test_hot_minus_cool_colour_term_per_airmass(band, expected, tol):
    """10,000 K minus 3,500 K blackbody, per unit airmass from X = 1 to 2 at the default state (mmag)."""
    vis = _visits()
    hot, cool = color_term(vis, 10000.0), color_term(vis, 3500.0)
    sel = np.asarray(vis["band"]) == band
    X = np.asarray(vis["airmass"])
    d = (hot - cool)[sel]
    slope = (d[X[sel] == 2.0].mean() - d[X[sel] == 1.0].mean()) * 1000.0
    assert slope == pytest.approx(expected, abs=tol)
    # the hot source is bluer: it loses more light than a flat-f_nu source, the cool one less
    assert np.all(hot[sel] - cool[sel] > 0)


# ------------------------------------------------------------------ visit store (ARGUS_LC_RUN)
@pytest.fixture(scope="module")
def store(lc_index, tmp_path_factory):
    """Return a copy of the run's store, alone."""
    alone = str(tmp_path_factory.mktemp("atm") / "store")
    shutil.copytree(lc_index, alone, ignore=shutil.ignore_patterns("build"))
    return alone


def _a_visit_table(run, path):
    from argus_sim import skymap_shim as sh

    t = pq.read_table(os.path.join(path, "tiles.parquet"), columns=["tanseg_id", "n_rows"])
    tid = int(t["tanseg_id"].to_numpy()[np.argmax(t["n_rows"].to_numpy())])
    ra, dec = sh.tile_center(np.array([tid]))
    return run.visits(float(np.asarray(ra)[0]), float(np.asarray(dec)[0]), position="exact")


@pytest.mark.needs_lc_run
def test_a_store_without_atmosphere_columns_opens_and_uses_the_default_state(store, tmp_path):
    """Strip the atmosphere from the store (as one built before it): it opens, and the colour term is the default's."""
    from argus_sim.lightcurve import SurveyRun

    old = str(tmp_path / "old")
    shutil.copytree(store, old)
    path = os.path.join(old, "ratchets.parquet")
    t = pq.read_table(path)
    pq.write_table(t.drop_columns([k for k in t.column_names if k in am.ATM_KEYS or k.startswith("atm_dmag")]), path)
    idx = json.load(open(os.path.join(old, "index.json")))
    idx["throughput_table"].pop("atm_airmass", None)
    with open(os.path.join(old, "index.json"), "w") as f:
        json.dump(idx, f)
    with SurveyRun(old) as run:
        vis = _a_visit_table(run, old)
        assert len(vis) and not any(k in vis.colnames for k in am.ATM_KEYS)
        out = run.inject(vis, _const(17.0), rng=np.random.default_rng(2), sed=4000.0, sed_band="beta")
        np.testing.assert_allclose(out["color_term"], color_term(vis, 4000.0))


@pytest.mark.needs_lc_run
def test_a_store_with_atmosphere_columns_carries_them_into_visits(store):
    """A store of an atm_variation run gives atm_* visit columns and a colour term in inject."""
    from argus_sim.lightcurve import SurveyRun

    with SurveyRun(store) as run:
        if not any(n.startswith("atm_dmag_") for n in pq.read_schema(os.path.join(store, "ratchets.parquet")).names):
            pytest.skip("ARGUS_LC_RUN was made without observatory.atm_variation")
        vis = _a_visit_table(run, store)
        assert all(k in vis.colnames for k in am.ATM_KEYS)
        rp = np.searchsorted(run.ratchets["ratchet"], vis["ratchet"])
        for k in am.ATM_KEYS:
            np.testing.assert_array_equal(vis[k], np.asarray(run.ratchets[k])[rp])
        out = run.inject(vis, _const(17.0), rng=np.random.default_rng(2), sed=4000.0, sed_band="beta")
        assert "color_term" in out.colnames and np.all(np.isfinite(out["color_term"]))


# ------------------------------------------------------------------ inject with a time-varying spectrum
AB0 = 10 ** (-0.4 * 48.60)  # f_nu of a 0-mag AB source (erg s^-1 cm^-2 Hz^-1)


def _fast_visits():
    """Return visits whose first four rows are fast slots (sixty 1-s frames)."""
    v = _visits()
    v["n_frames"][:4] = 60
    v["exptime_s"][:4] = 1.0
    return v


def test_a_spectrum_constant_in_time_matches_the_sed_path():
    """A fixed spectrum through spectrum= gives the electrons and colour term of sed= with its own normalisation."""
    vis = _visits()
    bb = am.blackbody_fnu(4500.0)
    scale = 1e-27 / bb(500.0)

    def spectrum(lam, mjd):
        return np.tile(scale * bb(lam), (len(mjd), 1))

    a = inject(vis, None, ZP, rng=np.random.default_rng(5), spectrum=spectrum)
    m_beta = am.natural_mags(lambda lam: scale * bb(lam))["beta"]
    b = inject(vis, _const(m_beta), ZP, rng=np.random.default_rng(5), sed=4500.0, sed_band="beta")
    for k in ("mag_true", "color_term", "flux_true_e", "flux_obs_e", "mag_obs"):
        np.testing.assert_allclose(np.asarray(a[k]), np.asarray(b[k]), rtol=1e-7, atol=1e-7)


def test_a_flat_zero_mag_spectrum_is_zero_mag_with_no_colour_term():
    """f_nu = 3631 Jy (AB 0) gives mag_true 0, colour term 0 and the electrons of a 0-mag model."""
    vis = _visits()
    out = inject(vis, None, ZP, rng=np.random.default_rng(5), spectrum=lambda lam, t: np.full((len(t), len(lam)), AB0))
    ref = inject(vis, _const(0.0), ZP, rng=np.random.default_rng(5))
    np.testing.assert_allclose(out["mag_true"], 0.0, atol=1e-9)
    np.testing.assert_allclose(out["color_term"], 0.0, atol=1e-9)
    np.testing.assert_allclose(out["flux_true_e"], ref["flux_true_e"], rtol=1e-9)


@pytest.mark.parametrize("cadence", ["slot", "native"])
def test_a_time_varying_spectrum_is_evaluated_at_each_rows_mean_frame_time(cadence):
    """A flat spectrum brightening linearly in time: each row's magnitude is the spectrum at its mean frame time."""
    vis = _fast_visits()
    t0 = float(vis["mjd"][0])

    def spectrum(lam, mjd):
        amp = 1.0 + 100.0 * (np.asarray(mjd) - t0)
        return AB0 * 10 ** (-0.4 * 18.0) * amp[:, None] * np.ones(len(lam))

    out = inject(vis, None, ZP, rng=np.random.default_rng(5), spectrum=spectrum, cadence=cadence)
    t = np.asarray(vis["mjd"]) + 0.5 * (np.asarray(vis["n_frames"]) - 1) * np.asarray(vis["exptime_s"]) / 86400.0
    expect = 18.0 - 2.5 * np.log10(1.0 + 100.0 * (t - t0))
    if cadence == "native":
        expect = np.repeat(expect, np.asarray(vis["n_frames"]))
    np.testing.assert_allclose(out["mag_true"], expect, atol=1e-9)
    assert len(out) == int(np.sum(vis["n_frames"])) if cadence == "native" else len(out) == len(vis)


def test_rows_where_the_source_has_no_flux_get_no_electrons():
    """Before a transient starts (zero flux) the true flux is 0, the magnitude infinite and the colour term 0."""
    vis = _visits()
    t1 = float(vis["mjd"][10])

    def spectrum(lam, mjd):
        return np.where(np.asarray(mjd)[:, None] >= t1, AB0 * 1e-7, 0.0) * np.ones(len(lam))

    out = inject(vis, None, ZP, rng=np.random.default_rng(5), spectrum=spectrum)
    early = np.asarray(vis["mjd"]) < t1
    assert np.all(np.asarray(out["flux_true_e"])[early] == 0) and np.all(np.isinf(np.asarray(out["mag_true"])[early]))
    assert np.all(np.asarray(out["color_term"])[early] == 0)
    np.testing.assert_allclose(np.asarray(out["mag_true"])[~early], 17.5, atol=1e-9)


def test_inject_refuses_a_bad_spectrum():
    """A model or sed with spectrum, a spectrum of the wrong shape, or a negative one, is refused."""
    vis = _visits()
    good = lambda lam, t: np.full((len(t), len(lam)), AB0)  # noqa: E731
    with pytest.raises(ValueError, match="give no model"):
        inject(vis, _const(17.0), ZP, rng=np.random.default_rng(5), spectrum=good)
    with pytest.raises(ValueError, match="shape"):
        inject(vis, None, ZP, rng=np.random.default_rng(5), spectrum=lambda lam, t: np.ones(len(lam)))
    with pytest.raises(ValueError, match="non-negative"):
        inject(vis, None, ZP, rng=np.random.default_rng(5), spectrum=lambda lam, t: -good(lam, t))


def test_sncosmo_spectrum_converts_f_lambda_to_f_nu():
    """An sncosmo source with the f_lambda of a flat 0-mag AB spectrum injects at mag_true 0."""
    sncosmo = pytest.importorskip("sncosmo")
    from argus_sim.lightcurve.photometry import sncosmo_spectrum

    phase = np.linspace(-50.0, 50.0, 11)
    wave = np.linspace(2000.0, 12000.0, 501)
    flam = np.tile(AB0 * 2.99792458e18 / wave**2, (len(phase), 1))
    model = sncosmo.Model(sncosmo.TimeSeriesSource(phase, wave, flam, zero_before=True))
    vis = _visits()
    model.set(t0=float(vis["mjd"][0]))
    out = inject(vis, None, ZP, rng=np.random.default_rng(5), spectrum=sncosmo_spectrum(model))
    np.testing.assert_allclose(out["mag_true"], 0.0, atol=2e-3)
