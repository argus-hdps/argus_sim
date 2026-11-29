"""Exact coverage on the HDPS tanseg/minipix grid: closure on the layout's figures, the southern edge,
parity with coverage_exact.covering() on minipix centres, backend parity, the accumulator and the depth formula."""

import astropy.time as atime
import erfa
import numpy as np
import pytest

from argus_sim import c
from argus_sim import skymap_shim as sh
from argus_sim.coverage_exact import Layout, Schedule, covering, crds, get_backend, u
from argus_sim.tanseg_coverage import (
    MINIPIX_AREA_DEG2,
    MinipixAccumulator,
    RatchetPairs,
    TansegCoverage,
    icrs_to_array_rotation,
    minipix_limmag,
    owned_mask,
)

NIGHT = (atime.Time("2026-06-15T00:00"), atime.Time("2026-06-16T00:00"))


@pytest.fixture(scope="module")
def layout():
    return Layout.from_config("A170r_1200", ["beta", "rho", "beta", "rho"])


@pytest.fixture(scope="module")
def ratchet():
    site = crds.EarthLocation(lat=c.observatory.latitude * u.deg, lon=c.observatory.longitude * u.deg)
    ex = Schedule().exposures(*NIGHT, site)
    first = np.unique(ex["ratchet"], return_index=True)[1]
    i = first[10]
    return ex["time"][i], float(ex["theta_deg"][i]), ex


@pytest.fixture(scope="module")
def engine(layout):
    """The whole-footprint engine: ~2 min of pairs() + several min of owned_mask on CPU; only the slow closure test."""
    return TansegCoverage(layout, backend="auto")


@pytest.fixture(scope="module")
def one(engine, ratchet):
    t, th, _ = ratchet
    return engine.pairs(icrs_to_array_rotation(t, th))


# pairs() is row-independent: a dec band of tiles gives exactly the full engine's pairs for those rows
BAND = (28.0, 32.0)


@pytest.fixture(scope="module")
def band_engine(layout):
    return TansegCoverage(layout, backend="auto", dec_range=BAND)


@pytest.fixture(scope="module")
def band_one(band_engine, ratchet):
    t, th, _ = ratchet
    return band_engine.pairs(icrs_to_array_rotation(t, th))


def _h(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def _looks(engine, p):
    """Covering OTA count per (tile row, minipix), over one ratchet, as a dict of dense rows."""
    xp = engine.xp
    rows = xp.unique(xp.concatenate([p.full_row, p.part_row]))
    cnt = xp.zeros((len(rows), sh.N_MINIPIX), xp.int32)
    xp.add.at(cnt, xp.searchsorted(rows, p.full_row), 1)
    xp.add.at(cnt, xp.searchsorted(rows, p.part_row), p.part_mask.astype(xp.int32))
    return rows, cnt


@pytest.mark.slow
def test_closes_on_the_layout_figures(engine, one):
    """Owned covered minipixes: 8,058 deg2 instantaneous; >= 2 OTAs on 17.6% of the footprint (array_arrangement's figures)."""
    xp = engine.xp
    rows, cnt = _looks(engine, one)
    own = owned_mask(engine.tanseg_id[_h(rows)], xp)
    covered = (cnt > 0) & own
    area = float(covered.sum()) * MINIPIX_AREA_DEG2
    assert area == pytest.approx(8058, rel=0.004)
    assert float(((cnt >= 2) & own).sum()) / float(covered.sum()) == pytest.approx(0.176, abs=0.004)


def test_owned_minipixes_tile_the_sky_once():
    """Owned minipixes partition the sky: over whole dec bands of tiles their area is the zone's area (to 0.2%)."""
    for lo, hi in ((70.0, 71.0), (-20.0, -19.4)):
        tl = sh.tiles(lo, hi)
        dc, h = np.unique(tl["dec_center"]), sh.SPACING_DEG / 2
        zone = 2 * np.pi * np.degrees(1.0) ** 2 * np.sum(np.sin(np.radians(dc + h)) - np.sin(np.radians(dc - h)))
        assert float(owned_mask(tl["tanseg_id"]).sum()) * MINIPIX_AREA_DEG2 == pytest.approx(zone, rel=0.002)


def test_southern_edge_is_the_layout_edge(layout, ratchet):
    """The southern edge of the footprint at the default site is the layout edge (of-date declination -21.47 deg),
    not the edge of NSIDE-256 cells.

    The edge is a CIRS declination: in ICRS it moves with RA by up to ~0.15 deg in 2026 (precession since J2000),
    so the minipix centres are carried to CIRS before their declination is taken.
    """
    t, th, ex = ratchet
    # only tiles south of -20 deg are examined, so an engine over those tiles gives the same pairs (~100x cheaper)
    engine = TansegCoverage(layout, backend="auto", dec_range=(-90.0, -19.5))
    xp = engine.xp
    xi, eta = sh.minipix_offsets(xp)
    first = np.unique(ex["ratchet"], return_index=True)[1]
    for i in first[[0, 10, 20]]:
        t = ex["time"][i]
        p = engine.pairs(icrs_to_array_rotation(t, float(ex["theta_deg"][i])))
        M = xp.asarray(erfa.c2i06a(t.tt.jd1, t.tt.jd2))
        dmin = 99.0
        for rows, masks in ((p.full_row, None), (p.part_row, p.part_mask)):
            sel = engine.T[rows, 2] < np.sin(np.radians(-20))
            r = rows[sel]
            P = (
                engine.T[r][:, None, :]
                + xi[None, :, None] * engine.E[r][:, None, :]
                + eta[None, :, None] * engine.N[r][:, None, :]
            )
            P /= xp.linalg.norm(P, axis=-1, keepdims=True)
            dec = xp.degrees(xp.arcsin((P @ M.T)[..., 2]))
            if masks is not None:
                dec = xp.where(masks[sel], dec, 99.0)
            if dec.size:
                dmin = min(dmin, float(dec.min()))
        assert dmin == pytest.approx(-21.47, abs=0.01)


def test_matches_covering_on_minipix_centres(band_engine, band_one, layout, ratchet):
    engine, one = band_engine, band_one
    t, th, ex = ratchet
    rng = np.random.default_rng(4)
    rows, cnt = _looks(engine, one)
    rows_h, cnt_h = _h(rows), _h(cnt)
    pick = rng.choice(len(rows_h), 300, replace=False)
    mp = rng.integers(0, sh.N_MINIPIX, (300, 40))
    xi, eta = sh.minipix_offsets()
    T, E, N = (_h(a[rows[pick]]) for a in (engine.T, engine.E, engine.N))
    P = T[:, None, :] + xi[mp][..., None] * E[:, None, :] + eta[mp][..., None] * N[:, None, :]
    P /= np.linalg.norm(P, axis=-1, keepdims=True)
    # ICRS -> CIRS with the same bias-precession-nutation the engine applies (no aberration)
    Pc = P.reshape(-1, 3) @ erfa.c2i06a(t.tt.jd1, t.tt.jd2).T
    ra = np.degrees(np.arctan2(Pc[:, 1], Pc[:, 0])) % 360.0
    dec = np.degrees(np.arcsin(np.clip(Pc[:, 2], -1, 1)))
    # the one ratchet the engine evaluated
    k = ex["ratchet"][np.argmin(np.abs(ex["time"].mjd - t.mjd))]
    sel = ex["ratchet"] == k
    t0, t1 = ex["time"][sel][0] - 1 * u.s, ex["time"][sel][-1] + 1 * u.s
    cv = covering(ra, dec, t0, t1, layout=layout, backend="numpy")
    n_exp = sel.sum()
    ref = np.bincount(cv.point, minlength=len(ra)) // n_exp
    mine = cnt_h[pick[:, None], mp].ravel()
    assert (ref == mine).all()


def test_backends_agree(layout, ratchet):
    if get_backend("auto") is np:
        pytest.skip("no working GPU")
    t, th, _ = ratchet
    R = icrs_to_array_rotation(t, th)
    a = TansegCoverage(layout, backend="numpy", dec_range=(20.0, 40.0)).pairs(R)
    b = TansegCoverage(layout, backend="cupy", dec_range=(20.0, 40.0)).pairs(R)
    for k in ("full_row", "full_ota", "part_row", "part_ota", "part_mask"):
        assert np.array_equal(getattr(a, k), _h(getattr(b, k)))


def test_pair_sensor_offsets(band_engine, band_one, ratchet):
    engine, one = band_engine, band_one
    # the sensor offsets are the field angle's gnomonic components, inside the field, with the angle unchanged
    t, th, _ = ratchet
    R = icrs_to_array_rotation(t, th)
    plain = engine.pair_field_angles(one, R)
    full, part = engine.pair_field_angles(one, R, sensor=True)
    for a, (b, xi, eta) in zip(plain, (full, part)):
        a, b, xi, eta = map(_h, (a, b, xi, eta))
        np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(np.degrees(np.arctan(np.hypot(xi, eta))), a, atol=1e-9)
    _, xi, eta = map(_h, full)
    assert (np.abs(xi) <= engine.tl).all() and (np.abs(eta) <= engine.ts).all()  # tile centres of FULL pairs
    # FULL tile centres reach to within half a tile of the edges, and xi runs past the short half-width: xi is long
    edge = 2 * engine.tile_half_tan
    assert np.abs(xi).max() > engine.tl - edge and np.abs(eta).max() > engine.ts - edge
    assert np.abs(xi).max() > engine.ts


def test_same_band_looks_add(layout):
    eng = TansegCoverage(layout, backend="numpy", dec_range=(30.0, 31.0))
    acc = MinipixAccumulator(eng, None)
    g_otas = np.flatnonzero(eng.ota_band == 0)[:2]
    mask = np.zeros((1, sh.N_MINIPIX), bool)
    mask[0, :100] = True
    p = RatchetPairs(
        full_row=np.array([3, 3]),
        full_ota=g_otas,
        part_row=np.array([5]),
        part_ota=g_otas[:1],
        part_mask=mask,
        n_tiles_in_view=0,
    )
    w = np.zeros(eng.n_tiles)
    w[[3, 5]] = 2.0
    acc.add(p, {0: w, 1: w}, n_epochs=14)
    assert (acc.nobs[0, 3] == 28).all() and np.allclose(acc.ivar[0, 3], 56.0)
    assert (acc.nobs[0, 5, :100] == 14).all() and (acc.nobs[0, 5, 100:] == 0).all()
    assert acc.nobs[1].sum() == 0


def test_depth_formula_matches_ab(layout):
    from argus_sim import ABPhot, SystemThroughput

    tp = SystemThroughput(throughput_loss=c.telescope.throughput_loss, filters={"beta": True, "rho": True})
    ab = ABPhot(collecting_area=c.telescope.collecting_area, throughput_loss=c.telescope.throughput_loss, throughput=tp)
    ivar = np.array([[1e-4, 3e-5]])
    nobs = np.array([[100, 50]], np.uint16)
    m = minipix_limmag(ivar, nobs, None, ab, "beta", 0.8, 5.0, 60.0, 1.0)
    zp = float(ab.photons_from_mag("beta", 0.0).value)
    rate = 5.0 / np.sqrt(ivar) / 60.0 / 0.8
    np.testing.assert_allclose(m, -2.5 * np.log10(rate / zp), atol=1e-9)


def test_fast_exposures_counted_in_units_and_chunking_is_exact(layout):
    from argus_sim.tanseg_coverage import FAST_UNIT

    eng = TansegCoverage(layout, backend="numpy", dec_range=(30.0, 32.0))
    g_otas = np.flatnonzero(eng.ota_band == 0)[:2]
    rng = np.random.default_rng(3)
    rows = np.sort(rng.choice(eng.n_tiles, 40, replace=False))
    mask = rng.random((20, sh.N_MINIPIX)) < 0.4
    p = RatchetPairs(
        full_row=rows[:20],
        full_ota=np.resize(g_otas, 20),
        part_row=rows[20:],
        part_ota=np.resize(g_otas, 20),
        part_mask=mask,
        n_tiles_in_view=0,
    )
    w = np.zeros(eng.n_tiles)
    w[rows] = rng.random(40)
    a = MinipixAccumulator(eng, None, chunk_rows=4096)
    b = MinipixAccumulator(eng, None, chunk_rows=7)  # many chunks, same answer
    for acc in (a, b):
        acc.add(p, {0: w, 1: w}, n_epochs=14)
        acc.add(p, {0: w, 1: w}, n_epochs=14 * FAST_UNIT, fast=True)
    assert np.array_equal(a.nobs, b.nobs) and np.array_equal(a.fast_units, b.fast_units)
    np.testing.assert_allclose(a.ivar, b.ivar, rtol=1e-6)
    assert (a.nobs[0, rows[0]] == 14).all() and (a.fast_units[0, rows[0]] == 14).all()
    with pytest.raises(ValueError):
        a.add(p, {0: w, 1: w}, n_epochs=100, fast=True)


def test_mixed_cadence_depth_matches_the_hand_computed_snr(layout):
    """One 60 s and one 1 s ratchet on one minipix: the limit is the flux whose summed SNR^2 is snr^2."""
    from argus_sim.tanseg_coverage import fast_unit

    eng = TansegCoverage(layout, backend="numpy", dec_range=(30.0, 31.0))
    acc = MinipixAccumulator(eng, None, base_cadence_s=60.0, fast_cadence_s=1.0)
    ota = np.flatnonzero(eng.ota_band == 0)[:1]
    p = RatchetPairs(
        full_row=np.array([3]),
        full_ota=ota,
        part_row=np.zeros(0, int),
        part_ota=np.zeros(0, int),
        part_mask=np.zeros((0, sh.N_MINIPIX), bool),
        n_tiles_in_view=0,
    )
    T, s, B60, B1 = 0.5, 0.05, 200.0, 4.0  # throughput, sharpness, per-exposure background variance (e-^2)
    w60, w1 = np.zeros(eng.n_tiles), np.zeros(eng.n_tiles)
    w60[3], w1[3] = T**2 * s / B60, T**2 * s / B1
    acc.add(p, {0: w60, 1: w60}, n_epochs=15)
    acc.add(p, {0: w1, 1: w1}, n_epochs=15 * fast_unit(60.0, 1.0), fast=True)
    # SNR^2 = F^2 [15 (60 T)^2 s / B60 + 900 (1 T)^2 s / B1] for an above-atmosphere rate F (e-/s)
    snr, qe, zp = 5.0, 0.8, 1e10
    F = snr / np.sqrt(15 * (60 * T) ** 2 * s / B60 + 900 * T**2 * s / B1)

    class _AB:
        def mag_from_photons(self, band, rate):
            return -2.5 * np.log10(np.asarray(rate.value) / zp)

    m = minipix_limmag(
        acc.ivar[0, 3:4, :1], acc.nobs[0, 3:4, :1], acc.fast_units[0, 3:4, :1], _AB(), "beta", qe, snr, 60.0, 1.0
    )
    assert m[0, 0] == pytest.approx(-2.5 * np.log10(F / qe / zp), abs=1e-5)
    # the old reading (count-weighted mean exposure time on unscaled sums) is off by a large margin here
    old = minipix_limmag(
        acc.ivar[0, 3:4, :1] * 0 + 15 * w60[3] + 900 * w1[3],
        acc.nobs[0, 3:4, :1],
        acc.fast_units[0, 3:4, :1],
        _AB(),
        "beta",
        qe,
        snr,
        60.0,
        1.0,
        ivar_scaled=False,
    )
    assert abs(old[0, 0] - m[0, 0]) > 0.1


def test_fast_unit_follows_the_cadences():
    from argus_sim.tanseg_coverage import FAST_UNIT, fast_unit

    assert fast_unit(60.0, 1.0) == FAST_UNIT == 60 and fast_unit(60.0, 2.0) == 30 and fast_unit(30.0, 30.0) == 1
    for base, fast in ((60.0, 7.0), (1.0, 60.0)):
        with pytest.raises(ValueError):
            fast_unit(base, fast)


def test_fast_unit_of_the_accumulator_is_the_cadence_ratio(layout):
    eng = TansegCoverage(layout, backend="numpy", dec_range=(30.0, 31.0))
    acc = MinipixAccumulator(eng, None, base_cadence_s=60.0, fast_cadence_s=2.0)
    ota = np.flatnonzero(eng.ota_band == 0)[:1]
    p = RatchetPairs(np.array([3]), ota, np.zeros(0, int), np.zeros(0, int), np.zeros((0, sh.N_MINIPIX), bool), 0)
    w = np.zeros(eng.n_tiles)
    w[3] = 1.0
    acc.add(p, {0: w, 1: w}, n_epochs=13 * 30, fast=True)  # an odd n_dark: fine with the 30-exposure unit
    assert (acc.fast_units[0, 3] == 13).all()
    np.testing.assert_allclose(acc.ivar[0, 3], 13 * 30 * (2.0 / 60.0) ** 2, rtol=1e-6)


def test_run_ivar_convention_reads_old_runs_the_old_way(monkeypatch):
    import argus_sim.tanseg_coverage as tc

    assert tc.run_ivar_convention({tc.IVAR_CONVENTION_KEY: tc.IVAR_CONVENTION, "fast_unit": 30}) == (True, 30)
    warned = []
    monkeypatch.setattr(tc.log, "warning", lambda msg, *a, **k: warned.append(msg))
    assert tc.run_ivar_convention({}) == (False, 60)
    assert warned and "biased" in warned[0]


def test_rotation_and_engine_take_their_site_from_the_config(layout):
    import copy

    t = atime.Time("2026-06-15T06:00")
    cfg = copy.deepcopy(c)
    assert np.array_equal(icrs_to_array_rotation(t, 0.0, cfg), icrs_to_array_rotation(t, 0.0))
    cfg.observatory.latitude = c.observatory.latitude - 20.0
    assert not np.allclose(icrs_to_array_rotation(t, 0.0, cfg), icrs_to_array_rotation(t, 0.0))
    a = TansegCoverage(layout, backend="numpy", config=cfg)
    b = TansegCoverage(layout, backend="numpy")
    assert a.tanseg_id.min() < b.tanseg_id.min() and a.config is cfg


def test_worker_returns_full_system_throughput():
    import astropy.table as tbl
    import astropy.time as atime2

    from argus_sim.observatory import pickering_airmass
    from argus_sim.spectral_sky import build_band_params
    from argus_sim.survey import Survey

    from argus_sim.spectral_sky import signal_throughput

    sv = Survey(with_cradle=False)
    bands = sorted(set(c.filter_strategy.options))
    sv._sharpness_tables = {b: (np.array([0.0]), np.array([0.5, 4.0]), np.full((1, 2), 0.05)) for b in bands}
    bp = build_band_params(bands, sv.throughputs, sv.ab)
    alt = np.array([80.0, 55.0, 40.0])
    grid = tbl.Table({"alt": alt, "az": np.array([10.0, 120.0, 250.0]), "filter": np.array([bands[0]] * 3)})
    res = sv._proc_ratchet(
        0, atime2.Time("2026-06-15T06:00:00"), bp, 0.87, 0.15, None, None, 1, n_dark=14, grid_tab=grid
    )
    exp = signal_throughput(bp[bands[0]], pickering_airmass(alt)) * res["transparency"]
    np.testing.assert_allclose(res["signal_tp"], exp, rtol=1e-12)
