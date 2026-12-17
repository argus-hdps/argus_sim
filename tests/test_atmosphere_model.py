"""The parametric, differentiable atmospheric transmission (atmosphere_model)."""

import astropy.units as u
import numpy as np
import pytest

from argus_sim.atmosphere_model import (
    AtmosphereParams,
    DEFAULT_ALPHA,
    DEFAULT_TAU_A500,
    band_extinction,
    band_model,
    pack_components,
    transmission,
)
from argus_sim.atmosphere_physical import build_transmission

AIRMASSES = (1.0, 1.5, 2.0)
H, C, KB = 6.62607015e-34, 2.99792458e8, 1.380649e-23


def _bb(temp_k):
    """Blackbody f_nu as a function of wavelength (nm), arbitrary normalisation."""

    def f(lam_nm):
        nu = C / (np.asarray(lam_nm) * 1e-9)
        return nu**3 / np.expm1(H * nu / (KB * temp_k))

    return f


@pytest.fixture(scope="module")
def reference():
    """Return the existing default zenith transmission and its aerosol fit."""
    lam, T0, fit = build_transmission()
    return lam, T0, fit


@pytest.fixture(scope="module")
def model():
    """Band integrands for beta and rho on the bundled throughput."""
    return band_model()


def _band_mag(model, t_grid):
    """Band extinction from a transmission on the component grid, through the same integrator."""
    g = t_grid[: model.components["lam_nm"].size]
    t_nu = g[model.i0] * (1 - model.w1) + g[model.i0 + 1] * model.w1
    out = {}
    for b, w in model.weights.items():
        out[b] = -2.5 * np.log10(np.trapezoid(w * t_nu, model.nu) / np.trapezoid(w, model.nu))
    return out


def test_default_aerosol_matches_fit(reference):
    """The 500 nm aerosol defaults are the live (D, N) fit at 550 nm moved to a 500 nm reference."""
    _, _, fit = reference
    assert DEFAULT_ALPHA == pytest.approx(fit["N"], abs=1e-6)
    assert DEFAULT_TAU_A500 == pytest.approx(fit["D"] * (500.0 / 550.0) ** -fit["N"], abs=1e-6)
    assert AtmosphereParams().pressure_hpa == pytest.approx(fit["pressure_mb"], rel=1e-12)


@pytest.mark.parametrize("x", AIRMASSES)
def test_beer_mode_matches_build_transmission_per_wavelength(reference, x):
    """With H2O raised to X, T equals build_transmission ** X to 5e-6 in ln T at every wavelength.

    The only differences are the 6-digit rounding of tau_a500 and alpha (<= 5e-7 in tau per airmass at 300 nm)
    and the H2O floors, so 5e-6 in ln T (5 micro-mag) is a 5x margin at X = 2.
    """
    lam, T0, _ = reference
    T = transmission(AtmosphereParams(), x, h2o_scaling="beer")
    np.testing.assert_allclose(np.log(T), x * np.log(T0), atol=5e-6, rtol=0)


@pytest.mark.parametrize("x", AIRMASSES)
def test_band_extinction_matches_build_transmission(reference, model, x):
    """Band-integrated, both bands agree with build_transmission ** X to <= 0.2 mmag.

    beta: in both H2O treatments (the band has no H2O bands that matter).  rho: in ``beer`` mode, which is the
    existing airmass treatment; the default k-distribution scaling differs by design in partly saturated H2O bins
    (rho -0.45 mmag at X = 1.5, -1.03 mmag at X = 2; identical at X = 1).
    """
    _, T0, _ = reference
    ref = _band_mag(model, T0**x)
    beer = band_extinction(AtmosphereParams(), x, model=model, h2o_scaling="beer")
    kd = band_extinction(AtmosphereParams(), x, model=model)
    for b in ("beta", "rho"):
        assert abs(beer[b] - ref[b]) <= 2e-4
    assert abs(kd["beta"] - ref["beta"]) <= 2e-4
    expected_kd_minus_beer = {1.0: 0.0, 1.5: -0.45e-3, 2.0: -1.03e-3}[x]
    assert kd["rho"] - beer["rho"] == pytest.approx(expected_kd_minus_beer, abs=0.1e-3)


def test_band_extinction_matches_pipeline_eta():
    """Against ArgusSim's own eta(X) table (shipped file through SystemThroughput), beer mode is within 0.5 mmag.

    Both use the optics transmission curve (band_model's default).

    The pipeline interpolates the zenith T onto the throughput grid and then raises it to X; this module raises to X
    on the 0.1 nm component grid and then interpolates.  Across the O2 B band and the 690-700 nm H2O lines in rho
    the two orders differ by 0.15 mmag at X = 1.5 and 0.34 mmag at X = 2 (beta < 0.001 mmag).
    """
    from argus_sim import ABPhot, SystemThroughput
    from argus_sim.spectral_sky import build_band_params, signal_throughput

    tp = SystemThroughput(filters={"beta": True, "rho": True})
    bp = build_band_params(["beta", "rho"], tp, ABPhot(tp, collecting_area=1.0 * u.cm**2))
    m = band_model(tp)
    for x in AIRMASSES:
        e = band_extinction(AtmosphereParams(), x, model=m, h2o_scaling="beer")
        for b in ("beta", "rho"):
            pipe = -2.5 * np.log10(signal_throughput(bp[b], x) / signal_throughput(bp[b], 0.0))
            assert abs(e[b] - pipe) <= (1e-5 if b == "beta" else 5e-4)


def test_broadcasting():
    """Params and airmass broadcast; X = 0 is no extinction."""
    p = AtmosphereParams(pwv_mm=np.array([2.0, 5.0, 15.0]))
    x = np.array([[0.0], [1.0], [2.0]])
    T = transmission(p, x)
    assert T.shape == (3, 3, pack_components()["lam_nm"].size)
    e = band_extinction(p, x)
    assert e["rho"].shape == (3, 3)
    np.testing.assert_allclose(e["rho"][0], 0.0, atol=1e-12)
    assert np.all(np.diff(e["rho"][2]) > 0)  # more water, more rho extinction
    with pytest.raises(ValueError):
        transmission(p, 1.0, h2o_scaling="linear")


# Sensitivities at X = 1.3 (mmag): (beta, rho) for each change of the default state
SENSITIVITIES = {
    "aerosol x0.5": (dict(tau_a500=0.5 * DEFAULT_TAU_A500), (-50.9, -26.6)),
    "aerosol x2": (dict(tau_a500=2.0 * DEFAULT_TAU_A500), (101.5, 53.1)),
    "pwv 15 mm": (dict(pwv_mm=15.0), (None, 11.5)),
    "pwv 2 mm": (dict(pwv_mm=2.0), (None, -4.5)),
    "ozone +50 DU": (dict(ozone_du=350.0), (1.1, 5.0)),
    "ozone -50 DU": (dict(ozone_du=250.0), (-1.1, -5.1)),
}


@pytest.mark.parametrize("name", list(SENSITIVITIES))
def test_sensitivities(name):
    """Band extinction changes at X = 1.3 reproduce the reference sensitivities to 10%; PWV leaves beta ~0."""
    kw, expect = SENSITIVITIES[name]
    p0 = AtmosphereParams()
    e0 = band_extinction(p0, 1.3)
    e1 = band_extinction(p0._replace(**kw), 1.3)
    for b, ref in zip(("beta", "rho"), expect):
        d = 1e3 * (e1[b] - e0[b])
        if ref is None:
            assert abs(d) < 0.5
        else:
            assert d == pytest.approx(ref, rel=0.10)


def test_colour_term():
    """Extinction slope (X 1 to 2) of a 10,000 K minus a 3,500 K blackbody: +33.9 (beta), +10.6 (rho) mmag/airmass."""
    p = AtmosphereParams()

    def slope(temp):
        e1 = band_extinction(p, 1.0, sed=_bb(temp))
        e2 = band_extinction(p, 2.0, sed=_bb(temp))
        return {b: e2[b] - e1[b] for b in e1}

    hot, cool = slope(10000.0), slope(3500.0)
    assert 1e3 * (hot["beta"] - cool["beta"]) == pytest.approx(33.9, rel=0.10)
    assert 1e3 * (hot["rho"] - cool["rho"]) == pytest.approx(10.6, rel=0.10)


def test_sed_array_equals_callable(model):
    """An SED given on the throughput frequency grid matches the same SED given as a callable."""
    sed = _bb(5000.0)
    a = band_extinction(AtmosphereParams(), 1.3, sed=sed, model=model)
    b = band_extinction(AtmosphereParams(), 1.3, sed=sed(2.99792458e17 / model.nu), model=model)
    for k in a:
        assert a[k] == pytest.approx(b[k], abs=1e-12)


FIELDS = AtmosphereParams._fields


def _jax_grads(model, h2o_scaling):
    """Per band: the jax value, and per parameter (jax.grad, central difference).  None when jax is unavailable.

    Runs in a spawned process (see the test) so the pytest process never starts jax's threads.
    """
    try:
        import jax
        import jax.numpy as jnp
    except ImportError:
        return None
    out = {}
    with jax.enable_x64(True):
        p0 = AtmosphereParams(*[jnp.asarray(float(v)) for v in AtmosphereParams()])
        for band in ("beta", "rho"):

            def f(p, band=band):
                return band_extinction(p, 1.3, model=model, xp=jnp, h2o_scaling=h2o_scaling)[band]

            g = jax.grad(f)(p0)
            res = {"value": float(f(p0))}
            for name in FIELDS:
                v = float(getattr(p0, name))
                h = 1e-4 * max(abs(v), 1e-2)
                lo = float(f(p0._replace(**{name: jnp.asarray(v - h)})))
                hi = float(f(p0._replace(**{name: jnp.asarray(v + h)})))
                res[name] = (float(getattr(g, name)), (hi - lo) / (2 * h))
            out[band] = res
    return out


@pytest.mark.parametrize("h2o_scaling", ["kdist", "beer"])
def test_jax_grad_matches_finite_differences(model, h2o_scaling):
    """jax.grad of band_extinction w.r.t. every parameter is finite and matches central differences to 1e-4.

    jax runs in a spawned subprocess: once jax has started its thread pool in a process, a later os.fork (the
    survey tests' multiprocessing pools) can deadlock, and did when this ran in the pytest process.
    """
    import importlib.util
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    if importlib.util.find_spec("jax") is None:
        pytest.skip("jax is not installed (optional extra 'atm')")
    with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as ex:
        out = ex.submit(_jax_grads, model, h2o_scaling).result()
    if out is None:
        pytest.skip("jax is not importable")
    for band, res in out.items():
        ref = float(band_extinction(AtmosphereParams(), 1.3, model=model, h2o_scaling=h2o_scaling)[band])
        assert res["value"] == pytest.approx(ref, abs=1e-10)
        for name in FIELDS:
            gv, fd = res[name]
            assert np.isfinite(gv)
            assert gv == pytest.approx(fd, rel=1e-4, abs=1e-9), (band, name)


def test_tabulated_h2o_matches_the_exact_k_distribution():
    """The tabulated H2O path is within 1e-3 mmag of the exact sum in a band integral, beyond the table too."""
    from argus_sim.atmosphere_model import _transmission_nu, _trapezoid, band_support, blackbody_fnu

    rng = np.random.default_rng(3)
    n = 64
    p = AtmosphereParams(
        np.full(n, 788.0),
        rng.uniform(250, 350, n),
        rng.uniform(0.02, 0.3, n),
        rng.uniform(0.5, 2.5, n),
        np.concatenate([rng.uniform(0.5, 40.0, n - 2), [300.0, 500.0]]),  # the last two columns exceed the table
    )
    x = np.concatenate([rng.uniform(1.0, 3.0, n - 2), [20.0, 20.0]])
    for b in ("beta", "rho"):
        s = band_support(b)
        f = blackbody_fnu(2500.0)(s.lam_nm)
        mags = []
        for tab in (False, True):
            t = _transmission_nu(p, x, s.model, np, "kdist", tabulated=tab)
            mags.append(-2.5 * np.log10(_trapezoid(s.weights * f * t, s.nu, np)))
        np.testing.assert_allclose(mags[1], mags[0], atol=1e-6)
