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
from argus_sim.lightcurve.photometry import color_term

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


@pytest.mark.parametrize("cadence", ["slot", "native"])
def test_inject_without_sed_or_columns_is_bit_identical(cadence):
    """Atmosphere columns without sed, or sed without columns, change nothing."""
    with_cols, without = _visits(), _visits(atm=False)
    ref = inject(without, _const(17.0), ZP, rng=np.random.default_rng(5), cadence=cadence)
    a = inject(with_cols, _const(17.0), ZP, rng=np.random.default_rng(5), cadence=cadence)
    with pytest.warns(UserWarning, match="sed ignored"):
        b = inject(without, _const(17.0), ZP, rng=np.random.default_rng(5), cadence=cadence, sed=5000.0)
    for out in (a, b):
        assert out.colnames == ref.colnames
        for k in ref.colnames:
            np.testing.assert_array_equal(np.asarray(out[k]), np.asarray(ref[k]))


def test_inject_with_an_sed_scales_the_source_by_its_colour_term():
    """The source's electrons are scaled by 10^(-0.4 colour term); mag_true stays the model's."""
    vis = _visits()
    ref = inject(vis, _const(17.0), ZP, rng=np.random.default_rng(5))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = inject(vis, _const(17.0), ZP, rng=np.random.default_rng(5), sed=3500.0)
    ct = color_term(vis, 3500.0)
    np.testing.assert_allclose(out["color_term"], ct)
    np.testing.assert_allclose(out["flux_true_e"], ref["flux_true_e"] * 10 ** (-0.4 * ct), rtol=1e-12)
    np.testing.assert_allclose(out["mag_true"], 17.0)  # the model magnitude
    # a callable f_nu(lambda) gives the same as the temperature
    np.testing.assert_allclose(color_term(vis, am.blackbody_fnu(3500.0)), ct)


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
def test_a_store_without_atmosphere_columns_opens_and_ignores_sed(store, tmp_path):
    """Strip the atmosphere from the store (as a store built before it): it opens, and inject ignores sed."""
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
        ref = run.inject(vis, _const(17.0), rng=np.random.default_rng(2))
        with pytest.warns(UserWarning, match="sed ignored"):
            out = run.inject(vis, _const(17.0), rng=np.random.default_rng(2), sed=4000.0)
        for k in ref.colnames:
            np.testing.assert_array_equal(np.asarray(out[k]), np.asarray(ref[k]))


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
        out = run.inject(vis, _const(17.0), rng=np.random.default_rng(2), sed=4000.0)
        assert "color_term" in out.colnames and np.all(np.isfinite(out["color_term"]))
