r"""Parametric, differentiable atmospheric transmission built from the physical-atmosphere components.

The zenith components of :mod:`argus_sim.atmosphere_physical` (Rayleigh, ozone, O2 lines + O2-O2 CIA, the H2O
k-distribution) and a power-law aerosol are recombined in closed form for a state
theta = (p, N_O3, tau_a500, alpha, PWV) and an airmass X:

    T(lam; theta, X) = exp(-[tau_R(lam) p / p0 + sigma_O3(lam) N_O3 + tau_O2(lam)] X - tau_a500 (lam / 500 nm)^-alpha X)
                       * sum_j w_j(lam) exp(-k_j(lam) PWV X)

with k_j = tau_j / PWV_ref the H2O optical depth per mm in g-interval j.  Every species takes the same airmass X, as
the rest of ArgusSim does (the zenith profile raised to X); no per-species airmass (e.g. ozone's higher layer) is
modelled.  Two differences from ``build_transmission(...) ** X`` follow from the closed form and are intended:

* H2O scales inside the k-distribution, sum_j w_j exp(-tau_j PWV X / PWV_ref), instead of raising the bin-mean
  transmission to X.  The two agree at X = 1 and differ only in partly saturated H2O bins (the k-distribution is
  the better approximation of the bin-mean line-by-line transmission at X != 1, as it is for a PWV change).  In
  the rho band this moves the extinction of an AB source by -0.41 mmag at X = 1.5 and -0.95 mmag at X = 2 (beta:
  < 0.002 mmag).  ``h2o_scaling="beer"`` gives the existing (sum_j w_j exp(-k_j PWV))^X instead.
* The O2 lines are stored as -ln of a bin-mean transmission, so ``tau_O2 X`` is exactly the existing ``T_O2 ** X``.

The array functions take an array module ``xp`` (``numpy`` by default; ``jax.numpy`` works and is differentiable,
e.g. ``jax.grad`` through :func:`band_extinction`).  jax is optional (the ``atm`` extra) and never imported here.
Once jax has run in a process, do not fork it afterwards (the survey's multiprocessing pools fork): jax's thread pool
can deadlock the child.  Use jax in a separate or spawned process, as tests/test_atmosphere_model.py does.

``band_extinction`` gives the band magnitude offset -2.5 log10(eta(theta, X) / eta(X=0)), with eta the photon-rate
signal efficiency

    eta(X) = int R(nu) QE(nu) O(nu) T(nu; theta, X) f_nu(nu) dnu / nu  /  int R(nu) QE(nu) O(nu) f_nu(nu) dnu / nu

for a flat-f_nu (AB) source by default or a given SED, with O the optics transmission curve.
:func:`argus_sim.spectral_sky.build_band_params` tabulates the same eta for the survey.  Before it used the optics
curve it replaced O by a band-averaged constant (``band_model(optics=False)``); relative to X = 1.15, where the
constants were defined, that overstated the flat-source beta extinction by 11 mmag at X = 2 and 23 mmag at X = 3 and
understated it by 2 mmag at X = 1 (rho: 1.4 mmag at X = 2).  Runs and visit stores made before the change carry that
residual, the same for every SED.

Per-ratchet variation (``observatory.atm_variation``, off by default): :func:`climatology_by_ratchet` draws a state per
ratchet, :func:`dmag_table` gives its flat-f_nu extinction change from the default state on :data:`ATM_AIRMASS_GRID`,
which the survey applies to its throughput and records with the state (epoch records and visit store, ``atm_*``), and
:func:`sed_color_term` gives a source's colour term at a recorded state for ``inject(..., sed=...)``, and
:func:`natural_mags` the source's above-atmosphere magnitudes through the same response.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Callable, NamedTuple

import numpy as np

from .atmosphere import MCDONALD_ALT_M, P0_MB, isa_pressure_mb, rayleigh_tau
from .atmosphere_physical import DEFAULT_OZONE_DU, DEFAULT_PWV_MM, DU_PER_CM2, load_components

# Aerosol of the default profile.  build_transmission fits D (lam / 550 nm)^-N to the Angione & de Vaucouleurs (1986)
# McDonald means with the molecular components at the default PWV and ozone: D = 0.050781, N = 1.813522.  At a
# 500 nm reference the same curve is tau_a500 = D (500 / 550)^-N = 0.060362 with alpha = N (the power law only
# changes its reference wavelength).  Checked against the live fit in tests/test_atmosphere_model.py.
DEFAULT_TAU_A500 = 0.060362
DEFAULT_ALPHA = 1.813522
AEROSOL_REF_NM = 500.0
# H2O g-interval optical depths that are infinite (saturated bins, all above 933 nm) are capped at this finite value
# so their derivative is 0 rather than nan (inf x 0) under autodiff.  exp(-k PWV X) underflows to exactly 0 for
# PWV X >~ 0.4 mm and is < 1e-8 for PWV X > 0.01 mm (these bins lie outside the beta and rho filters anyway).
H2O_TAU_CAP = 1.0e4


class AtmosphereParams(NamedTuple):
    """Atmospheric state theta; fields may be scalars or broadcastable arrays (a NamedTuple, so a jax pytree).

    Defaults are the assumptions of the default profile ``mcdonald_physical_atm.txt``: ISA pressure at McDonald
    (2,070 m, 788.07 hPa), 300 DU ozone, the fitted aerosol at a 500 nm reference, PWV 5 mm.
    """

    pressure_hpa: float = float(isa_pressure_mb(MCDONALD_ALT_M))
    ozone_du: float = DEFAULT_OZONE_DU
    tau_a500: float = DEFAULT_TAU_A500
    alpha: float = DEFAULT_ALPHA
    pwv_mm: float = DEFAULT_PWV_MM


def pack_components(components: dict | None = None, lam_max_nm: float | None = None) -> dict:
    """Per-wavelength arrays of the closed form from :func:`atmosphere_physical.load_components`.

    Returns ``lam_nm``, ``tau_rayleigh_p0`` (Rayleigh at 1013.25 hPa), ``o3_xsec_du`` (zenith tau per DU),
    ``tau_o2`` (lines + CIA), ``h2o_w`` (g weights, (n_g,)) and ``h2o_k`` (zenith tau per mm PWV, (n_lam, n_g)).
    ``lam_max_nm`` truncates the grid (e.g. to the throughput grid's 1000 nm).
    """
    comp = components if components is not None else load_components()
    lam = np.asarray(comp["lam_nm"], np.float64)
    sel = slice(None) if lam_max_nm is None else lam <= lam_max_nm + 1e-9
    k = np.minimum(np.asarray(comp["h2o_tau_g"], np.float64), H2O_TAU_CAP) / float(comp["pwv_ref_mm"])
    return {
        "lam_nm": lam[sel],
        "tau_rayleigh_p0": rayleigh_tau(lam, P0_MB)[sel],
        "o3_xsec_du": (np.asarray(comp["o3_xsec"], np.float64) * DU_PER_CM2)[sel],
        "tau_o2": (np.asarray(comp["o2_lines"], np.float64) + np.asarray(comp["o2_cia"], np.float64))[sel],
        "h2o_w": np.asarray(comp["g_weights"], np.float64),
        "h2o_k": k[sel],
    }


@lru_cache(maxsize=1)
def _default_packed() -> dict:
    return pack_components()


# Grid of the H2O column u = PWV X (mm) on which _h2o_table tabulates the k-distribution transmission.  Log-linear
# interpolation on it reproduces the exact sum to < 2e-5 in transmission and < 1e-3 mmag in a band integral; columns
# beyond it are computed exactly.
H2O_TABLE_U = np.concatenate([[0.0], np.geomspace(1e-3, 4000.0, 512)])


def _h2o_table(components: dict) -> np.ndarray:
    """Return ln sum_j w_j exp(-k_j u) on (H2O_TABLE_U, component wavelength), cached in ``components``."""
    tab = components.get("_h2o_table")
    if tab is None:
        k, w = np.asarray(components["h2o_k"]), np.asarray(components["h2o_w"])
        tab = np.empty((len(H2O_TABLE_U), k.shape[0]))
        for i, u in enumerate(H2O_TABLE_U):
            tab[i] = np.log(np.maximum(np.exp(-k * u) @ w, 1e-300))
        components["_h2o_table"] = tab
    return tab


def _h2o_kdist_tabulated(components: dict, u: np.ndarray) -> np.ndarray:
    """K-distribution H2O transmission at columns ``u`` (shape (n,)) by interpolating :func:`_h2o_table`."""
    tab = _h2o_table(components)
    grid = H2O_TABLE_U
    j = np.clip(np.searchsorted(grid, u, side="right") - 1, 0, len(grid) - 2)
    a = ((u - grid[j]) / (grid[j + 1] - grid[j]))[:, None]
    out = np.exp(tab[j] * (1.0 - a) + tab[j + 1] * a)
    far = u > grid[-1]
    if np.any(far):
        k, w = np.asarray(components["h2o_k"]), np.asarray(components["h2o_w"])
        out[far] = np.exp(-k * u[far][:, None, None]) @ w
    return out


def transmission(
    params: AtmosphereParams,
    airmass,
    components: dict | None = None,
    xp=np,
    h2o_scaling: str = "kdist",
    tabulated: bool = False,
):
    """Transmission T(lam; theta, X) on the component grid, shape broadcast(params, airmass) + (n_lam,).

    ``components`` is a :func:`pack_components` dict (default: the bundled components, 300-1150 nm).
    ``h2o_scaling``: ``"kdist"`` (default) puts PWV X inside the k-distribution; ``"beer"`` raises the bin-mean
    H2O transmission at PWV to X, as ``build_transmission(...) ** X`` does.  ``tabulated`` (numpy and kdist only)
    interpolates the k-distribution in the column PWV X instead of summing its 19 terms (:data:`H2O_TABLE_U`), about
    60 times faster for that term and within 1e-3 mmag of the exact sum in a band integral.
    """
    if h2o_scaling not in ("kdist", "beer"):
        raise ValueError(f"h2o_scaling must be 'kdist' or 'beer', not {h2o_scaling!r}")
    c = components if components is not None else _default_packed()
    lam = xp.asarray(c["lam_nm"])

    def col(v):
        return xp.asarray(v, dtype=xp.float64 if xp is np else None)[..., None]

    x = col(airmass)
    tau = (
        xp.asarray(c["tau_rayleigh_p0"]) * (col(params.pressure_hpa) / P0_MB)
        + xp.asarray(c["o3_xsec_du"]) * col(params.ozone_du)
        + xp.asarray(c["tau_o2"])
        + col(params.tau_a500) * (lam / AEROSOL_REF_NM) ** (-col(params.alpha))
    )
    # H2O: (..., n_lam, n_g) summed over g with the weights
    k, w = xp.asarray(c["h2o_k"]), xp.asarray(c["h2o_w"])
    if h2o_scaling == "kdist" and tabulated and xp is np:
        u = np.asarray(col(params.pwv_mm) * x, np.float64)
        shape = np.broadcast_shapes(u.shape[:-1], tau.shape[:-1])
        t_h2o = _h2o_kdist_tabulated(c, np.broadcast_to(u[..., 0], shape).ravel()).reshape(shape + (len(lam),))
    elif h2o_scaling == "kdist":
        t_h2o = xp.exp(-k * (col(params.pwv_mm) * x)[..., None]) @ w
    else:  # floor before the log so a saturated bin has a finite (zero) derivative
        t_h2o = xp.exp(x * xp.log(xp.maximum(xp.exp(-k * col(params.pwv_mm)[..., None]) @ w, 1e-30)))
    return xp.exp(-tau * x) * t_h2o


class BandModel(NamedTuple):
    """Precomputed band integrands on the throughput frequency grid (see :func:`band_model`)."""

    components: dict  # packed components, truncated to the throughput grid
    nu: np.ndarray  # throughput frequency grid (Hz, ascending)
    i0: np.ndarray  # interpolation indices/weights from the component grid onto nu
    w1: np.ndarray
    weights: dict  # band -> R QE T_optics / nu on nu (T_optics = 1 if built with optics=False)


def band_model(
    throughput=None, components: dict | None = None, bands=("beta", "rho"), optics: bool = True
) -> BandModel:
    """Precompute the band weights and the component-to-throughput-grid interpolation.

    ``throughput`` is a :class:`argus_sim.throughput.SystemThroughput` (default: a new one with ``bands``).  The
    transmission is linearly interpolated in wavelength onto the throughput grid, as SystemThroughput interpolates
    the zenith profile file.  The band weights are filter x QE x the optics transmission curve, the full system
    response, as ``build_band_params`` uses; ``optics=False`` drops the optics curve (the band-averaged constant of
    runs made before build_band_params used the curve).
    """
    if throughput is None:
        from .throughput import SystemThroughput

        throughput = SystemThroughput(filters={b: True for b in bands})
    lam_tp = np.asarray(getattr(throughput.wav, "value", throughput.wav), np.float64)
    nu = np.asarray(getattr(throughput.freq, "value", throughput.freq), np.float64)
    qe = np.asarray(getattr(throughput.qe_freq, "value", throughput.qe_freq), np.float64)
    pk = pack_components(components, lam_max_nm=float(np.ceil(lam_tp.max() * 10 + 1) / 10))
    grid = pk["lam_nm"]
    lam_nu = lam_tp[::-1]  # wavelength at each nu sample
    i0 = np.clip(np.searchsorted(grid, lam_nu) - 1, 0, grid.size - 2)
    w1 = np.clip((lam_nu - grid[i0]) / (grid[i0 + 1] - grid[i0]), 0.0, 1.0)
    # The frequency grid is the wavelength grid reversed
    t_opt = np.asarray(throughput.optics_wav, np.float64)[::-1] if optics else 1.0
    weights = {b: np.asarray(throughput.filt_freq[b], np.float64) * qe * t_opt / nu for b in bands}
    return BandModel(pk, nu, i0, w1, weights)


@lru_cache(maxsize=1)
def _default_band_model() -> BandModel:
    return band_model()


def _trapezoid(y, x, xp):
    return xp.sum(0.5 * (y[..., 1:] + y[..., :-1]) * (x[1:] - x[:-1]), axis=-1)


def _transmission_nu(params, airmass, m: BandModel, xp, h2o_scaling, tabulated: bool = False):
    """Transmission interpolated onto the throughput frequency grid, shape broadcast(params, airmass) + (n_nu,)."""
    T = transmission(params, airmass, m.components, xp=xp, h2o_scaling=h2o_scaling, tabulated=tabulated)
    i0 = xp.asarray(m.i0)
    w1 = xp.asarray(m.w1)
    return T[..., i0] * (1.0 - w1) + T[..., i0 + 1] * w1


def _sed_on_grid(sed, m: BandModel, xp):
    if sed is None:
        return 1.0
    if callable(sed):
        return xp.asarray(sed(2.99792458e17 / m.nu))
    return xp.asarray(sed)


def band_extinction(
    params: AtmosphereParams,
    airmass,
    sed: Callable | np.ndarray | None = None,
    model: BandModel | None = None,
    xp=np,
    h2o_scaling: str = "kdist",
) -> dict:
    """Band extinction (mag) per band: -2.5 log10(eta(theta, X) / eta(0)), photon-weighted as ArgusSim's eta(X).

    Parameters
    ----------
    params : AtmosphereParams
        Atmospheric state; fields broadcast with ``airmass``.
    airmass : float or array
        Airmass X (0 gives 0 mag).
    sed : callable or array, optional
        Source f_nu (any normalisation): a callable of wavelength (nm), or an array on the throughput frequency grid
        (``model.nu``).  Default: flat f_nu (an AB source), the convention of the survey zero points.
    model : BandModel, optional
        From :func:`band_model`; default the bundled throughput for beta and rho.
    xp : module
        ``numpy`` or ``jax.numpy``.
    h2o_scaling : str
        ``"kdist"`` (default) or ``"beer"``; see :func:`transmission`.

    Returns
    -------
    dict
        Band name -> extinction (mag), shape broadcast(params, airmass).

    """
    m = model if model is not None else _default_band_model()
    t_nu = _transmission_nu(params, airmass, m, xp, h2o_scaling)
    nu = xp.asarray(m.nu)
    f = _sed_on_grid(sed, m, xp)
    out = {}
    for b, w in m.weights.items():
        wb = xp.asarray(w) * f
        out[b] = -2.5 * xp.log10(_trapezoid(wb * t_nu, nu, xp) / _trapezoid(wb, nu, xp))
    return out


# ---------------------------------------------------------------------- per-ratchet variation (survey and visit store)
# Per-ratchet atmospheric state recorded in the epoch records and the visit store (ratchets.parquet), in this order.
ATM_KEYS = ("atm_pressure_hpa", "atm_ozone_du", "atm_tau_a500", "atm_alpha", "atm_pwv_mm")
# Airmass grid of the per-ratchet extinction tables (atm_dmag).  The survey and the visit store both evaluate the
# chromatic throughput factor by linear interpolation on it (:func:`dmag_at`), so the two agree exactly.  Linear
# interpolation of dmag(X) on it is good to < 0.1 mmag at X <= 3 for aerosol up to 10x the default
# (tests/test_atm_variation.py), and to 2 mmag between X = 3 and 10.
ATM_AIRMASS_GRID = np.concatenate([[0.0], np.linspace(1.0, 3.0, 21), [3.5, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0, 40.0]])


def params_from_record(rec, index=None) -> AtmosphereParams:
    """Return the :class:`AtmosphereParams` in the ``atm_*`` fields of ``rec`` (a dict, npz or table), at ``index``."""
    return AtmosphereParams(
        *(np.asarray(rec[k], np.float64) if index is None else np.asarray(rec[k], np.float64)[index] for k in ATM_KEYS)
    )


def climatology_by_ratchet(
    nights,
    ratchet_seeds,
    seed=None,
    *,
    tau_a500: float = DEFAULT_TAU_A500,
    tau_a500_dex: float = 0.3,
    tau_a500_jitter_dex: float = 0.05,
    alpha: float = DEFAULT_ALPHA,
    alpha_sd: float = 0.3,
    pwv_mm: float = DEFAULT_PWV_MM,
    pwv_dex: float = 0.2,
    pwv_seasonal_dex: float = 0.0,
    pwv_peak_day: float = 200.0,
    ozone_du: float = DEFAULT_OZONE_DU,
    ozone_sd_du: float = 20.0,
    pressure_hpa: float | None = None,
) -> dict:
    """Draw the atmospheric state of every ratchet from a simple climatology.

    Per night: log10 tau_a500 ~ N(log10 ``tau_a500``, ``tau_a500_dex``); alpha ~ N(``alpha``, ``alpha_sd``), clipped
    at 0; log10 PWV ~ N(log10 ``pwv_mm`` + ``pwv_seasonal_dex`` cos(2 pi (doy - ``pwv_peak_day``) / 365.25),
    ``pwv_dex``); ozone ~ N(``ozone_du``, ``ozone_sd_du``), clipped at 1 DU.  Per ratchet, tau_a500 also gets a
    lognormal jitter of ``tau_a500_jitter_dex``.  The pressure is fixed (default: ISA at McDonald, as
    :class:`AtmosphereParams`).

    Each night draws from its own generator seeded by (``seed``, night) and each ratchet's jitter from its own seed
    in ``ratchet_seeds`` (the survey's plan-wide ratchet seeds), so a shard or sub-span draws the same states as the
    full run, and the survey's other draws are untouched.

    Returns
    -------
    dict
        :data:`ATM_KEYS` -> float64 array, one value per ratchet.

    """
    nights = np.asarray(nights, np.int64)
    seeds = np.asarray(ratchet_seeds)
    n = len(nights)
    out = {k: np.empty(n) for k in ATM_KEYS}
    out["atm_pressure_hpa"][:] = AtmosphereParams().pressure_hpa if pressure_hpa is None else float(pressure_hpa)
    for night in np.unique(nights):
        idx = np.flatnonzero(nights == night)
        rng = np.random.default_rng([0 if seed is None else int(seed), 6007, int(night)])
        z = rng.standard_normal(4)
        doy = (float(night) - 51544.0) % 365.25  # days since 1 January (J2000 epoch), for the seasonal term
        lpwv = np.log10(pwv_mm) + pwv_seasonal_dex * np.cos(2 * np.pi * (doy - pwv_peak_day) / 365.25)
        out["atm_tau_a500"][idx] = 10.0 ** (np.log10(tau_a500) + tau_a500_dex * z[0])
        out["atm_alpha"][idx] = max(alpha + alpha_sd * z[1], 0.0)
        out["atm_pwv_mm"][idx] = 10.0 ** (lpwv + pwv_dex * z[2])
        out["atm_ozone_du"][idx] = max(ozone_du + ozone_sd_du * z[3], 1.0)
    if tau_a500_jitter_dex:
        jit = np.array([np.random.default_rng([int(s), 6011]).standard_normal() for s in seeds])
        out["atm_tau_a500"] *= 10.0 ** (tau_a500_jitter_dex * jit)
    return out


def dmag_table(
    params: AtmosphereParams,
    model: BandModel | None = None,
    grid: np.ndarray = ATM_AIRMASS_GRID,
    reference: AtmosphereParams | None = None,
    h2o_scaling: str = "kdist",
) -> dict:
    """Extinction of a flat-f_nu source at ``params`` minus that at ``reference`` (default state), per band, on ``grid``.

    ``params`` holds scalars.  Returns band -> (len(grid),) array in mag (0 at X = 0, and everywhere at the default
    state).  The survey multiplies its airmass-tabulated throughput by 10^(-0.4 dmag(X)) (see :func:`dmag_at`), so
    the default state reproduces the grey-only throughput exactly.
    """
    m = model if model is not None else _default_band_model()
    grid = np.asarray(grid, np.float64)
    ext = band_extinction(params, grid, model=m, h2o_scaling=h2o_scaling)
    ref = band_extinction(
        reference if reference is not None else AtmosphereParams(), grid, model=m, h2o_scaling=h2o_scaling
    )
    return {b: np.asarray(ext[b] - ref[b], np.float64) for b in ext}


def dmag_at(grid, table, airmass) -> np.ndarray:
    """Linear interpolation of ``table`` (one row of len(grid), or one row per airmass value) at ``airmass``.

    Airmass outside the grid is clamped to its ends.  Used by both the survey and the visit store.
    """
    grid = np.asarray(grid, np.float64)
    x = np.clip(np.asarray(airmass, np.float64), grid[0], grid[-1])
    t = np.asarray(table, np.float64)
    i = np.clip(np.searchsorted(grid, x, side="right") - 1, 0, len(grid) - 2)
    w = (x - grid[i]) / (grid[i + 1] - grid[i])
    if t.ndim == 1:
        lo, hi = t[i], t[i + 1]
    else:
        t = np.broadcast_to(t, x.shape + grid.shape)
        lo = np.take_along_axis(t, i[..., None], -1)[..., 0]
        hi = np.take_along_axis(t, i[..., None] + 1, -1)[..., 0]
    return (1.0 - w) * lo + w * hi


def blackbody_fnu(temperature_k: float) -> Callable:
    """Return f_nu(lambda_nm) of a blackbody of ``temperature_k`` (arbitrary normalisation), for an ``sed``."""
    T = float(temperature_k)
    if not T > 0:
        raise ValueError(f"blackbody temperature must be positive, not {temperature_k!r}")

    def fnu(lam_nm):
        nu = 2.99792458e17 / np.asarray(lam_nm, np.float64)
        return (nu / 1e15) ** 3 / np.expm1(6.62607015e-34 * nu / (1.380649e-23 * T))

    return fnu


def sed_color_term(
    params: AtmosphereParams,
    airmass,
    sed,
    model: BandModel | None = None,
    h2o_scaling: str = "kdist",
    chunk: int = 64,
) -> dict:
    """Extinction of a source of SED ``sed`` minus that of a flat-f_nu source, per band, at each (params, airmass).

    ``params`` fields and ``airmass`` are 1-D arrays of one length (or scalars); evaluated in chunks of ``chunk``
    rows.  ``sed`` as in :func:`band_extinction`.  Returns band -> array (mag); positive means the source loses more
    light than an AB source would.
    """
    m = model if model is not None else _default_band_model()
    x = np.atleast_1d(np.asarray(airmass, np.float64))
    p = AtmosphereParams(*(np.broadcast_to(np.asarray(v, np.float64), x.shape) for v in params))
    f = _sed_on_grid(sed, m, np)
    out = {b: np.empty(len(x)) for b in m.weights}
    for s in range(0, len(x), chunk):
        sl = slice(s, s + chunk)
        t_nu = _transmission_nu(AtmosphereParams(*(v[sl] for v in p)), x[sl], m, np, h2o_scaling, tabulated=True)
        for b, w in m.weights.items():
            ext_sed = -2.5 * np.log10(_trapezoid(w * f * t_nu, m.nu, np) / _trapezoid(w * f, m.nu, np))
            ext_flat = -2.5 * np.log10(_trapezoid(w * t_nu, m.nu, np) / _trapezoid(w, m.nu, np))
            out[b][sl] = ext_sed - ext_flat
    return out


def natural_mags(sed, model: BandModel | None = None) -> dict:
    """Natural-system AB magnitude of a source of SED ``sed`` above the atmosphere, per band.

    m_b = -2.5 log10( int w_b f_nu dnu / int w_b dnu ) - 48.60, with w_b = R QE O / nu the photon-counting weights of
    :func:`band_model` (filter x detector QE x optics, the response that :func:`sed_color_term` uses).  A flat-f_nu
    source has the same magnitude in every band, so the survey zero points (for a flat source) convert m_b to
    electrons (in runs made before build_band_params used the optics curve, up to the residual of the module
    docstring: 2 mmag at X = 1 and 11 mmag at X = 2 in beta).  ``sed`` is a callable f_nu(lambda_nm) or an array on ``model.nu``: in erg s^-1 cm^-2 Hz^-1 the
    magnitudes are absolute, in any other normalisation only their differences (the colours) mean anything.
    This differs from :meth:`argus_sim.ab_system.ABPhot.mag_from_sed`, which integrates through the filter alone.
    """
    m = model if model is not None else _default_band_model()
    f = _sed_on_grid(sed, m, np)
    return {
        b: -2.5 * np.log10(_trapezoid(w * f, m.nu, np) / _trapezoid(w, m.nu, np)) - 48.60 for b, w in m.weights.items()
    }


class BandSupport(NamedTuple):
    """One band's part of a :class:`BandModel`: where its weights are non-zero (see :func:`band_support`)."""

    lam_nm: np.ndarray  # wavelengths (nm) of the band's frequency samples, in frequency order
    nu: np.ndarray  # frequency samples (Hz, ascending)
    weights: np.ndarray  # R QE O / nu on nu
    model: BandModel  # a BandModel restricted to these samples, with the components cut to what they need


@lru_cache(maxsize=8)
def _default_band_support(band: str) -> BandSupport:
    return _band_support(band, _default_band_model())


def band_support(band: str, model: BandModel | None = None) -> BandSupport:
    """Return ``band``'s non-zero part of ``model``: evaluate a source's spectrum at ``lam_nm`` for :func:`source_mags`.

    The atmosphere is then computed only on the component wavelengths these samples interpolate from.  The result
    for the default model is cached.
    """
    return _default_band_support(band) if model is None else _band_support(band, model)


def _band_support(band: str, model: BandModel | None = None) -> BandSupport:
    m = model if model is not None else _default_band_model()
    if band not in m.weights:
        raise KeyError(f"no band model for band {band!r}; it has {sorted(m.weights)}")
    w = np.asarray(m.weights[band], np.float64)
    idx = np.flatnonzero(w > 0)
    lo, hi = int(m.i0[idx].min()), int(m.i0[idx].max()) + 2
    n_lam = len(m.components["lam_nm"])
    comps = {
        k: (v[lo:hi] if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n_lam else v)
        for k, v in m.components.items()
        if not k.startswith("_")  # cached tables (_h2o_table) are rebuilt for the cut grid
    }
    sub = BandModel(comps, m.nu[idx], m.i0[idx] - lo, m.w1[idx], {band: w[idx]})
    return BandSupport(2.99792458e17 / m.nu[idx], m.nu[idx], w[idx], sub)


def source_mags(
    params: AtmosphereParams, airmass, fnu, support: BandSupport, h2o_scaling: str = "kdist", chunk: int = 256
) -> tuple[np.ndarray, np.ndarray]:
    """Natural-system magnitudes of a source with a spectrum per row, above the atmosphere and through it.

    ``fnu`` has shape (n, len(support.lam_nm)): f_nu (erg s^-1 cm^-2 Hz^-1) of each row's spectrum at
    ``support.lam_nm``; ``params`` fields and ``airmass`` are length n (or scalars).  Returns ``(m_nat, m_atm)``:

        m_nat = -2.5 log10( int w f_nu dnu / int w dnu ) - 48.60                 (natural_mags, per row)
        m_atm = -2.5 log10( int w f_nu T dnu / int w T dnu ) - 48.60

    with w the band's weights and T(theta, X) the atmosphere.  m_atm is the magnitude that the survey's flat-f_nu
    zero point and throughput (which include a flat source's extinction) convert to electrons, and
    m_atm - m_nat is the row's colour term (:func:`sed_color_term` for a fixed spectrum).
    """
    m, w, nu = support.model, support.weights, support.nu
    f = np.asarray(fnu, np.float64)
    if f.ndim != 2 or f.shape[1] != len(nu):
        raise ValueError(f"fnu must have shape (n, {len(nu)}), not {f.shape}")
    n = f.shape[0]
    x = np.broadcast_to(np.asarray(airmass, np.float64), (n,))
    p = AtmosphereParams(*(np.broadcast_to(np.asarray(v, np.float64), (n,)) for v in params))
    m_nat = -2.5 * np.log10(_trapezoid(w * f, nu, np) / _trapezoid(w, nu, np)) - 48.60
    m_atm = np.empty(n)
    for s in range(0, n, chunk):
        sl = slice(s, s + chunk)
        t = _transmission_nu(AtmosphereParams(*(v[sl] for v in p)), x[sl], m, np, h2o_scaling, tabulated=True)
        m_atm[sl] = -2.5 * np.log10(_trapezoid(w * f[sl] * t, nu, np) / _trapezoid(w * t, nu, np)) - 48.60
    return m_nat, m_atm
