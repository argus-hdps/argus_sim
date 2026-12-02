"""Image motion within an exposure.

Chromatic refraction, drift against refraction at a fitted tracking rate, jitter, and the per-OTA sharpness tables'
blur axes.
"""

import numpy as np
import pytest
from scipy.signal import fftconvolve

from argus_sim.config import DEFAULT_PSF_FITS, Config
from argus_sim.coverage_exact import Layout
from argus_sim.image_motion import (
    SIDEREAL_DEG_PER_S,
    ImageMotion,
    dcr_coefficients,
    drift_field,
    optimal_tracking_rate,
    refractivity,
    residual_velocity,
)
from argus_sim.psf import DeliveredPSF
from argus_sim.psf_assignment import BLUR_ANGLES, BLUR_SIGMAS, build_ota_sharpness, write_psf_assignment
from argus_sim.survey import PIXEL_PHASES, SEEING_TABLE_ARCSEC

LAT = 30.6716


@pytest.fixture(scope="module")
def layout():
    return Layout.from_config("A170r_1200", ["beta", "rho", "beta", "rho"])


@pytest.fixture(scope="module")
def psf():
    return DeliveredPSF.from_config(Config(sim_version="t"))


def test_refraction_disperses_more_in_the_blue():
    n = refractivity([365.0, 525.0, 700.0])
    assert 2.0e-4 < n[1] < 2.5e-4 and n[0] > n[1] > n[2]  # McDonald pressure: ~78% of sea level
    k = dcr_coefficients(["beta", "rho"], "blackbody:5772")
    assert 0.15 < k["beta"] < 0.4 and 0.05 < k["rho"] < k["beta"]
    assert dcr_coefficients(["beta"], "blackbody:3500")["beta"] != k["beta"]  # the SED matters


def test_no_refraction_no_drift_at_sidereal(layout):
    rh, rd, cd, _ = drift_field(layout.alt_deg, layout.az_deg, LAT, pressure_mb=0.0)
    v = residual_velocity(rh, rd, cd, SIDEREAL_DEG_PER_S)
    assert np.abs(v).max() < 1e-6  # arcsec/s


def test_optimal_rate_beats_sidereal_and_keeps_a_pattern(layout):
    om = optimal_tracking_rate(layout.alt_deg, layout.az_deg, LAT)
    assert 0.999 < om / SIDEREAL_DEG_PER_S < 1.0  # refraction slows the apparent rise and set
    rh, rd, cd, _ = drift_field(layout.alt_deg, layout.az_deg, LAT)
    v_opt = np.linalg.norm(residual_velocity(rh, rd, cd, om), axis=-1)
    v_sid = np.linalg.norm(residual_velocity(rh, rd, cd, SIDEREAL_DEG_PER_S), axis=-1)
    assert np.mean(v_opt**2) < 0.5 * np.mean(v_sid**2)
    for f in (0.9999, 1.0001):  # the minimum
        v = np.linalg.norm(residual_velocity(rh, rd, cd, om * f), axis=-1)
        assert np.mean(v**2) > np.mean(v_opt**2)
    assert np.percentile(v_opt, 95) > 2 * np.median(v_opt)  # no rate cancels it everywhere


def test_blur_sigmas():
    k = {"beta": 0.25}
    m = ImageMotion(LAT, SIDEREAL_DEG_PER_S, 0.3, "both", k, "t", pressure_mb=0.0)
    M, mn = m.sigmas("beta", [89.999], [0.0], 60.0)  # zenith, no refraction: jitter only, round
    np.testing.assert_allclose([M[0], mn[0]], [0.3] * 2, rtol=1e-6)
    m.jitter_axes = "ra"
    M, mn = m.sigmas("beta", [89.999], [0.0], 60.0)
    np.testing.assert_allclose([M[0], mn[0]], [0.3, 0.0], atol=1e-4)
    m = ImageMotion(LAT, SIDEREAL_DEG_PER_S, 0.0, "both", k, "t")
    M, mn = m.sigmas("beta", [30.0, 60.0], [90.0, 90.0], 1e-9)  # no drift in a 1 ns exposure: DCR alone
    z = np.radians(90 - np.array([30.0, 60.0]))
    np.testing.assert_allclose(M, 0.25 * np.tan(z), rtol=0.02)  # tan of the apparent zenith distance
    np.testing.assert_allclose(mn, 0.0, atol=1e-4)


def test_blur_grid(psf):
    s = SEEING_TABLE_ARCSEC[[3, 9]]
    G = psf.sharpness_blur_grid("beta", 2, s, PIXEL_PHASES, BLUR_SIGMAS, BLUR_ANGLES)
    np.testing.assert_array_equal(G[:, 0, 0], psf.sharpness_grid("beta", 2, s, PIXEL_PHASES))
    np.testing.assert_array_equal(G, np.swapaxes(G, 1, 2))
    assert np.all(np.diff(np.diagonal(G, axis1=1, axis2=2), axis=1) < 0)  # more blur, less sharp
    # a round blur against an explicit Gaussian kernel convolved in real space
    i = 3
    sig_px = BLUR_SIGMAS[i] * (psf.pixel_size / psf.plate_scale) / psf._spacing
    r = int(6 * sig_px) + 1
    y, x = np.mgrid[-r : r + 1, -r : r + 1]
    ker = np.exp(-(x**2 + y**2) / (2 * sig_px**2))
    img = psf._with_seeing_kernel(psf._optics("beta", 2), float(s[0]))
    img = np.maximum(fftconvolve(img, ker / ker.sum(), mode="same"), 0)
    want = np.mean([np.sum(psf._bin_stamp(img / img.sum(), psf._phase_offsets(ph, None)) ** 2) for ph in PIXEL_PHASES])
    np.testing.assert_allclose(G[0, i, i], want, rtol=1e-3)


def test_tables_with_blur_axes(layout, tmp_path):
    path = tmp_path / "bundled.csv"
    write_psf_assignment([(int(t), str(b), DEFAULT_PSF_FITS) for t, b in zip(layout.tel_id, layout.band)], path)
    cfg = Config(sim_version="t", nproc=2)
    cfg.telescope.psf_assignment_path = str(path)
    cfg.telescope.psf_sharpness_cache = str(tmp_path / "c.npz")
    seeings = SEEING_TABLE_ARCSEC[::5]
    plain = build_ota_sharpness(cfg, layout, seeings, PIXEL_PHASES)
    cfg.telescope.image_motion = True
    tab = build_ota_sharpness(cfg, layout, seeings, PIXEL_PHASES)
    assert tab.key != plain.key and tab.log_sharpness.shape[-2:] == (len(BLUR_SIGMAS),) * 2
    np.testing.assert_array_equal(tab.log_sharpness[..., 0, 0], plain.log_sharpness)
    ota, fa, nan = np.array([0, 5]), np.array([0.1, 1.9]), np.full(2, np.nan)
    se = seeings[[1, 2]]
    zero = tab.lookup(ota, fa, nan, nan, se, np.zeros(2), np.zeros(2))
    np.testing.assert_allclose(zero, plain.lookup(ota, fa, nan, nan, se), rtol=1e-12)
    blurred = tab.lookup(ota, fa, nan, nan, se, np.full(2, 0.4), np.full(2, 0.2))
    assert np.all(blurred < zero)
    with pytest.raises(ValueError):
        tab.lookup(ota, fa, nan, nan, se)
    with pytest.raises(ValueError):
        plain.lookup(ota, fa, nan, nan, se, np.zeros(2), np.zeros(2))
    again = type(tab).load(cfg.telescope.psf_sharpness_cache)
    np.testing.assert_array_equal(again.blur, BLUR_SIGMAS)


def _mounts(layout, eps_arcsec=(0.0, 0.0), flex=0.0, track_s=900.0):
    from argus_sim.image_motion import MountErrors

    m = MountErrors.draw(layout, 15.0, 5.0, track_s, seed=3)
    m.eps_xy[:] = np.radians(np.asarray(eps_arcsec) / 3600.0)
    m.flex_edge_arcsec[:] = flex
    return m


def _motion(mounts, omega=SIDEREAL_DEG_PER_S, pressure=0.0):
    n = len(mounts.flex_edge_arcsec)
    return ImageMotion(LAT, omega, 0.0, "both", {"beta": 0.0}, "t", pressure_mb=pressure, mounts=mounts,
                       mount_omega=np.full(n, omega))


def test_platform_positions_and_draws(layout):
    from argus_sim.image_motion import MountErrors

    d = MountErrors.draw(layout, 15.0, 5.0, 900.0, seed=3)
    n_mounts = len(np.unique(layout.subarray))
    assert len(d.flex_edge_arcsec) == n_mounts and np.all(np.abs(d.flex_edge_arcsec) <= 5.0)
    assert np.all(np.degrees(np.linalg.norm(d.eps_xy, axis=1)) * 3600 <= 15.0)
    for k in range(n_mounts):  # each platform spans its own east and west edges
        u = d.ota_u[d.ota_mount == k]
        assert max(-u.min(), u.max()) == pytest.approx(1.0) and min(-u.min(), u.max()) > 0.98
    assert np.array_equal(d.ota_mount, np.searchsorted(np.unique(layout.subarray), layout.subarray))


def test_polar_tilt_drift_is_omega_eps_cross_r(layout):
    eps = 15.0  # arcsec, tilted toward the meridian (+x in the hour-angle frame)
    mo = _motion(_mounts(layout, (eps, 0.0)))
    ota = np.arange(len(layout.tel_id))
    v, _ = mo.velocity(layout.alt_deg, layout.az_deg, ota)
    from argus_sim.image_motion import _altaz_to_hadec

    ha, dec = (np.radians(a) for a in _altaz_to_hadec(layout.alt_deg, layout.az_deg, LAT))
    r = np.stack([np.cos(dec) * np.cos(ha), np.cos(dec) * np.sin(ha), np.sin(dec)], -1)
    want = SIDEREAL_DEG_PER_S * 3600 * np.radians(eps / 3600) * np.linalg.norm(np.cross([1.0, 0, 0], r), axis=-1)
    np.testing.assert_allclose(np.linalg.norm(v, axis=-1), want, rtol=1e-6, atol=1e-12)
    assert np.linalg.norm(v, axis=-1).max() < 1.1e-3  # 15": at most ~1.1e-3 "/s, 0.065" in a 60 s exposure


def test_flexure_is_a_linear_east_west_drift_along_ra(layout):
    mo = _motion(_mounts(layout, flex=5.0, track_s=900.0))
    ota = np.arange(len(layout.tel_id))
    v, _ = mo.velocity(layout.alt_deg, layout.az_deg, ota)
    np.testing.assert_allclose(v[:, 0], -5.0 * mo.mounts.ota_u / 900.0, atol=1e-9)
    np.testing.assert_allclose(v[:, 1], 0.0, atol=1e-9)
    M, mn = mo.sigmas("beta", layout.alt_deg, layout.az_deg, 60.0, ota)
    np.testing.assert_allclose(M, np.abs(5.0 * mo.mounts.ota_u / 900.0) * 60 / np.sqrt(12), atol=1e-7)


def test_per_mount_rates_from_config(layout):
    cfg = Config(sim_version="t")
    m = ImageMotion.from_config(cfg, layout)
    assert len(m.mount_omega) == 8
    assert np.all(np.abs(m.mount_omega / m.omega_deg_per_s - 1) < 1e-4)  # each mount sees its own rings
    ota = np.arange(len(layout.tel_id))
    for k in range(8):  # each mount's rate is its own minimum
        sel = ota[m.mounts.ota_mount == k]
        base = np.mean(np.sum(m.velocity(layout.alt_deg[sel], layout.az_deg[sel], sel)[0] ** 2, -1))
        for f in (0.99999, 1.00001):
            m.mount_omega[k] *= f
            assert np.mean(np.sum(m.velocity(layout.alt_deg[sel], layout.az_deg[sel], sel)[0] ** 2, -1)) > base
            m.mount_omega[k] /= f
    man = m.manifest()
    assert len(man["mounts"]["polar_tilt_arcsec"]) == 8 and len(man["mount_tracking_rate_over_sidereal"]) == 8
