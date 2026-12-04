"""Per-OTA delivered PSFs.

The shared-convolution sharpness grid, the assignment CSV, the bundled table on every OTA
reproducing the per-band lookup, the 2-D lookup on sensor positions, and the cache.
"""

import numpy as np
import pytest
from astropy.io import fits

from argus_sim.config import DEFAULT_PSF_FITS, Config, ConfigException
from argus_sim.coverage_exact import Layout
from argus_sim.psf import DeliveredPSF
from argus_sim.psf_assignment import (
    OtaSharpness,
    assigned_tables,
    build_ota_sharpness,
    load_psf_assignment,
    make_psf_assignment,
    write_psf_assignment,
)
from argus_sim.survey import PIXEL_PHASES, SEEING_TABLE_ARCSEC, build_sharpness_tables, sharpness_at


@pytest.fixture(scope="module")
def layout():
    return Layout.from_config("A170r_1200", ["beta", "rho", "beta", "rho"])


@pytest.fixture(scope="module")
def psf():
    return DeliveredPSF.from_config(Config(sim_version="t"))


def _cfg(assignment, cache):
    cfg = Config(sim_version="t", nproc=2)
    cfg.telescope.psf_assignment_path = str(assignment)
    cfg.telescope.psf_sharpness_cache = str(cache)
    return cfg


def test_sharpness_grid_is_the_with_seeing_stamps(psf):
    # one convolution per seeing for all phases gives exactly the stamps with_seeing makes one at a time
    seeings = SEEING_TABLE_ARCSEC[::5]
    for band, i in (("beta", 0), ("rho", 4)):
        a = psf.field_angles(band)[i]
        want = [
            np.mean(
                [
                    np.sum(psf.with_seeing(float(s), band=band, field_angle_deg=float(a), pixel_phase=ph)[0] ** 2)
                    for ph in PIXEL_PHASES
                ]
            )
            for s in seeings
        ]
        np.testing.assert_array_equal(psf.sharpness_grid(band, i, seeings, PIXEL_PHASES), want)


def test_make_assignment_uses_each_table_once_per_band(layout, tmp_path):
    n = int((np.asarray(layout.band) == "beta").sum())
    files = [f"t{i:04d}.fits" for i in range(n)]
    rows = make_psf_assignment(layout, files, seed=3)
    assert len(rows) == len(layout.tel_id)
    for band in ("beta", "rho"):
        assert sorted(f for _, b, f in rows if b == band) == files
    beta = {f: t for t, b, f in rows if b == "beta"}
    rho = {f: t for t, b, f in rows if b == "rho"}
    assert all(beta[f] != rho[f] for f in files)  # a file's two bands sit on different OTAs
    few = make_psf_assignment(layout, files[: n // 3], seed=3)
    counts = np.unique([f for _, b, f in few if b == "beta"], return_counts=True)[1]
    assert counts.max() <= int(np.ceil(n / (n // 3)))
    path = tmp_path / "a.csv"
    write_psf_assignment(rows, path)
    got = load_psf_assignment(path)
    assert got[rows[0][0]] == (rows[0][1], str(tmp_path / rows[0][2]))  # relative paths resolve against the CSV


def test_assignment_must_match_the_layout(layout):
    good = {int(t): (str(b), "x.fits") for t, b in zip(layout.tel_id, layout.band)}
    assert len(assigned_tables(layout, good)) == len(layout.tel_id)
    t0 = int(layout.tel_id[0])
    wrong = dict(good)
    wrong[t0] = ("rho" if good[t0][0] == "beta" else "beta", "x.fits")
    with pytest.raises(ConfigException, match="bands differ"):
        assigned_tables(layout, wrong)
    missing = dict(good)
    del missing[t0]
    with pytest.raises(ConfigException, match="have no table"):
        assigned_tables(layout, missing)


def test_bundled_table_on_every_ota_reproduces_the_band_lookup(layout, psf, tmp_path):
    # the regression: every OTA on the bundled table gives today's per-band sharpness, bit for bit
    path = tmp_path / "bundled.csv"
    write_psf_assignment([(int(t), str(b), DEFAULT_PSF_FITS) for t, b in zip(layout.tel_id, layout.band)], path)
    cfg = _cfg(path, tmp_path / "cache.npz")
    tab = build_ota_sharpness(cfg, layout, SEEING_TABLE_ARCSEC, PIXEL_PHASES)
    assert not tab.has_xy.any()
    ref = build_sharpness_tables(psf, ["beta", "rho"])
    rng = np.random.default_rng(1)
    ota = rng.integers(0, len(layout.tel_id), 20000)
    fa = rng.uniform(0, 2.2, len(ota))
    mids = (ref["beta"][0][1:] + ref["beta"][0][:-1]) / 2
    fa[: len(mids)] = mids  # angles exactly on the midpoints
    se = rng.uniform(0.3, 4.5, len(ota))
    got = tab.lookup(ota, fa, np.full(len(ota), np.nan), np.full(len(ota), np.nan), se)
    band = np.asarray(layout.band)[ota]
    want = np.empty(len(ota))
    for b in ("beta", "rho"):
        s = band == b
        want[s] = sharpness_at(ref[b], fa[s], se[s])
    np.testing.assert_array_equal(got, want)


def test_cache_is_reused_and_invalidated(layout, tmp_path):
    path = tmp_path / "bundled.csv"
    write_psf_assignment([(int(t), str(b), DEFAULT_PSF_FITS) for t, b in zip(layout.tel_id, layout.band)], path)
    cache = tmp_path / "cache.npz"
    cfg = _cfg(path, cache)
    first = build_ota_sharpness(cfg, layout, SEEING_TABLE_ARCSEC, PIXEL_PHASES)
    stamp = cache.stat().st_mtime_ns
    again = build_ota_sharpness(cfg, layout, SEEING_TABLE_ARCSEC, PIXEL_PHASES)
    assert cache.stat().st_mtime_ns == stamp and again.key == first.key
    np.testing.assert_array_equal(again.log_sharpness, first.log_sharpness)
    other = build_ota_sharpness(cfg, layout, SEEING_TABLE_ARCSEC[::2], PIXEL_PHASES)  # a new grid rebuilds
    assert other.key != first.key and other.log_sharpness.shape[-1] == len(SEEING_TABLE_ARCSEC[::2])


def _positioned_table(path):
    """The bundled table's on-axis and edge rows, at two sensor positions, in both bands."""
    with fits.open(DEFAULT_PSF_FITS) as h:
        d, hdr = h[1].data, h[1].header
        keep = [i for i, (b, t) in enumerate(zip(d["BAND"], d["THETA"])) if t in (np.float32(0.0), np.float32(2.03))]
        cols = [
            fits.Column(name="BAND", format="4A", array=d["BAND"][keep]),
            fits.Column(name="THETA", format="E", unit="deg", array=d["THETA"][keep]),
            fits.Column(name="PSF", format=hdr["TFORM3"], array=d["PSF"][keep]),
            fits.Column(name="X_MM", format="E", array=np.where(d["THETA"][keep] > 1, 20.0, 0.0)),
            fits.Column(name="Y_MM", format="E", array=np.where(d["THETA"][keep] > 1, -15.0, 0.0)),
        ]
        t = fits.BinTableHDU.from_columns(cols)
        t.header["OVERSAMP"], t.header["NPIX"] = hdr["OVERSAMP"], hdr["NPIX"]
        fits.HDUList([fits.PrimaryHDU(), t]).writeto(path)


def test_two_d_lookup_takes_the_nearest_sensor_position(layout, tmp_path):
    table = tmp_path / "psf_pos.fits"
    _positioned_table(table)
    p = DeliveredPSF(table, plate_scale=Config(sim_version="t").telescope.plate_scale, pixel_size=3.76)
    np.testing.assert_array_equal(p.sensor_positions("beta"), [[0.0, 0.0], [20.0, -15.0]])
    path = tmp_path / "pos.csv"
    write_psf_assignment([(int(t), str(b), str(table)) for t, b in zip(layout.tel_id, layout.band)], path)
    tab = build_ota_sharpness(_cfg(path, tmp_path / "c.npz"), layout, SEEING_TABLE_ARCSEC, PIXEL_PHASES)
    assert tab.has_xy.all()
    ota = np.flatnonzero(np.asarray(layout.band) == "beta")[:2]
    # the field angle says "edge" for the first and "axis" for the second; the sensor position wins
    s = SEEING_TABLE_ARCSEC[6]  # on the grid, so no interpolation in seeing
    got = tab.lookup(ota, [2.0, 0.0], [1.0, 19.0], [-1.0, -14.0], [s, s])
    want = [p.sharpness_grid("beta", i, [s], PIXEL_PHASES)[0] for i in (0, 1)]
    np.testing.assert_allclose(got, want, rtol=1e-12)
    assert got[0] > got[1]  # on axis is sharper


def test_profile_and_assignment_do_not_mix(layout, tmp_path):
    path = tmp_path / "bundled.csv"
    write_psf_assignment([(int(t), str(b), DEFAULT_PSF_FITS) for t, b in zip(layout.tel_id, layout.band)], path)
    cfg = _cfg(path, tmp_path / "c.npz")
    cfg.telescope.ee50_profile_path = "profile.csv"
    with pytest.raises(ConfigException, match="ee50_profile_path"):
        build_ota_sharpness(cfg, layout, SEEING_TABLE_ARCSEC, PIXEL_PHASES)


def test_sensor_signs_are_checked():
    from argus_sim.config import TelescopeUnit

    assert TelescopeUnit(psf_sensor_signs=[1, -1]).psf_sensor_signs == [1, -1]
    with pytest.raises(ConfigException, match="psf_sensor_signs"):
        TelescopeUnit(psf_sensor_signs=[1, 2])


def test_save_load_round_trip(tmp_path):
    t = OtaSharpness(
        np.array([3, 7]),
        np.array([[0.0, 1.0], [0.5, np.nan]]),
        np.full((2, 2, 2), np.nan),
        np.log(np.full((2, 2, 3), 0.1)),
        np.array([0.5, 1.0, 2.0]),
        "k",
    )
    t.save(tmp_path / "t.npz")
    u = OtaSharpness.load(tmp_path / "t.npz")
    assert u.key == "k" and np.array_equal(u.theta, t.theta, equal_nan=True)
    # a padded row (one tabulated angle) never selects its padding
    assert np.allclose(u.lookup([1, 1], [0.0, 5.0], [np.nan] * 2, [np.nan] * 2, [1.0, 1.0]), 0.1)


def test_two_d_lookup_is_linear_between_positions_and_nearest_outside():
    rng = np.random.default_rng(2)
    xy = np.c_[rng.uniform(-20, 20, 12), rng.uniform(-15, 15, 12)]
    xy[:4] = [[-21, -16], [21, -16], [21, 16], [-21, 16]]  # the corners: the hull is the sensor
    seeing = np.array([0.5, 1.0, 2.0])
    L = np.log(0.05) - 0.01 * xy[:, 0] + 0.02 * xy[:, 1]  # linear in position, so linear interpolation is exact
    t = OtaSharpness(
        np.array([0]), np.full((1, 12), np.nan), xy[None], np.repeat(L[None, :, None], 3, axis=2), seeing, "k"
    )
    px, py = rng.uniform(-20, 20, 200), rng.uniform(-15, 15, 200)
    got = t.lookup(np.zeros(200, int), np.zeros(200), px, py, np.ones(200))
    np.testing.assert_allclose(np.log(got), np.log(0.05) - 0.01 * px + 0.02 * py, rtol=1e-12)
    np.testing.assert_allclose(t.lookup([0] * 12, [0.0] * 12, xy[:, 0], xy[:, 1], [1.0] * 12), np.exp(L), rtol=1e-12)
    out = t.lookup([0], [0.0], [30.0], [20.0], [1.0])  # beyond the corner: the nearest position (21, 16)
    np.testing.assert_allclose(out, np.exp(L[2]), rtol=1e-12)


def test_lookup_counts_rows_clamped_to_the_grids():
    seeing = np.array([0.5, 1.0, 2.0])
    blur = np.array([0.0, 0.5, 1.0])
    t = OtaSharpness(
        np.array([0]),
        np.array([[0.0, 1.0]]),
        np.full((1, 2, 2), np.nan),
        np.log(np.full((1, 2, 3, 3, 3), 0.1)),
        seeing,
        "k",
        blur,
    )
    n = 8
    s = np.array([0.3, 1.0, 1.0, 3.0, 1.0, 1.0, 1.0, 1.0])  # two below/above the seeing grid
    bm = np.array([0.2, 0.2, 1.5, 0.2, 0.2, 0.2, 0.2, 0.2])  # one beyond the blur grid
    t.lookup(np.zeros(n, int), np.zeros(n), np.full(n, np.nan), np.full(n, np.nan), s, bm, np.zeros(n))
    f = t.clip_fractions()
    assert f["rows"] == n and f["seeing"] == pytest.approx(2 / n) and f["blur"] == pytest.approx(1 / n)
    assert t._clip_warned
