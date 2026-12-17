r"""Prototype: joint per-ratchet fit of the chromatic atmosphere to reference-star photometry (needs jax: ``atm`` extra).

A synthetic ratchet: ``n_cam`` cameras (default 200, a random subset of the A170r layout with its beta/rho band
assignment, or boresights drawn uniformly over airmass 1-2.5), each with ``n_star`` reference stars of known catalog
magnitude above the atmosphere (blackbody SEDs, 3,500-10,000 K, a crude Gaia-XP-like mix).  Each star's instrumental
magnitude minus its catalog magnitude is

    d_cs = A_b(theta, X_c, T_s) + z_c + g(alt_c, az_c) + noise,

with A_b the band extinction of :func:`argus_sim.atmosphere_model.band_extinction` (a star of temperature T at airmass
X in band b of camera c), z_c a per-camera zero point (sd 0.02 mag), g a smooth grey cloud term (quadratic in the
tangent-plane position of the boresight, sd 0.01 mag) and noise a 3 mmag floor plus a Poisson-like term, plus a
3 mmag catalog error.  The truth theta is drawn from :func:`climatology_by_ratchet`; the fit uses catalog temperatures
with a 2% error.  The fit is a damped Gauss-Newton (Levenberg-Marquardt) over theta' = (ln tau_a500, alpha, ln PWV,
ozone / 100 DU) and the linear nuisances (z_c, grey coefficients), with the Jacobian in theta from ``jax.jacfwd``.
Pressure is fixed.  Priors: z_c ~ N(0, ``zp_prior``) and theta ~ the climatology (widths scaled by
``theta_prior_scale``).

What is and is not identifiable
-------------------------------
* A free z_c absorbs every per-camera constant: the grey cloud at that camera and the flat-f_nu (AB) extinction
  A_b(theta, X_c, AB).  With a flat z_c prior, theta is constrained ONLY through the colour terms
  A_b(theta, X_c, T) - A_b(theta, X_c, AB), i.e. by the colour spread of the stars within a camera, scaled by its
  airmass; the spread in airmass across cameras is what separates a colour term proportional to X from a
  per-camera colour error.  The weak z_c prior (0.02 mag) adds a little information from the mean extinction versus
  airmass, but the grey basis (which contains zd^2, nearly X - 1) soaks most of it up.
* Per band, the colour term is close to one number per unit airmass (a slope against colour, plus a small
  curvature), so two bands give roughly two constraints on four parameters.  tau_a500 and alpha mostly enter as
  aerosol colour in beta and rho; ozone only through the Chappuis colour in rho; PWV only through the weak H2O
  colour in rho (the 650-700 nm lines).  Measured (200 cameras x 100 stars, 20 realisations): the posterior sd is
  ~0.09 of the prior for tau_a500, ~0.4 for alpha and PWV and ~0.7 for ozone, with ln tau-alpha correlated at -0.8.
  theta is NOT identifiable on its own: a noiseless fit with flat theta priors matches the data to ~10 micromag and
  the colour terms to 0.03 mmag while landing 40% off in tau_a500, 0.7 in alpha and 40 DU in ozone (a flat
  direction of the colour terms).  The colour terms are the well-measured quantity; theta is a parametrisation of them.
* What the calibration needs is not theta itself but the per-camera AB zero point Z_c = z_c + g_c + A_b(theta, X_c,
  AB) and the colour terms; those are what the summary reports (mmag), against a grey-only fit that keeps theta at the
  climatology centre and fits only z_c and g.

Usage::

    OMP_NUM_THREADS=4 uv run --extra atm python examples/atmosphere_joint_fit.py --n-real 20

Prototype only, not a pipeline: the star SEDs are blackbodies, the forward model interpolates the extinction on a
log-temperature grid (sub-0.1 mmag against the exact integral at the default state), and the cradle is static.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from argus_sim.atmosphere_model import (
    AtmosphereParams,
    DEFAULT_ALPHA,
    DEFAULT_TAU_A500,
    _default_band_model,
    _transmission_nu,
    band_extinction,
    blackbody_fnu,
    climatology_by_ratchet,
)
from argus_sim.atmosphere_physical import DEFAULT_OZONE_DU, DEFAULT_PWV_MM

C_NM_HZ = 2.99792458e17
BANDS = ("beta", "rho")
# Climatology of climatology_by_ratchet (nightly widths) as the theta prior: centre and sd of theta'.
THETA_NAMES = ("tau_a500", "alpha", "pwv_mm", "ozone_du")
PRIOR_MEAN = np.array([np.log(DEFAULT_TAU_A500), DEFAULT_ALPHA, np.log(DEFAULT_PWV_MM), DEFAULT_OZONE_DU / 100.0])
PRIOR_SD = np.array([0.3 * np.log(10.0), 0.3, 0.2 * np.log(10.0), 0.20])
T_GRID = np.geomspace(3200.0, 11000.0, 40)  # temperature nodes of the forward model


def theta_to_params(u, xp=np) -> AtmosphereParams:
    """Map theta' = (ln tau_a500, alpha, ln PWV, ozone / 100 DU) to :class:`AtmosphereParams` (default pressure)."""
    return AtmosphereParams(
        pressure_hpa=AtmosphereParams().pressure_hpa,
        ozone_du=100.0 * u[3],
        tau_a500=xp.exp(u[0]),
        alpha=u[1],
        pwv_mm=xp.exp(u[2]),
    )


def params_to_theta(p: AtmosphereParams) -> np.ndarray:
    """Inverse of :func:`theta_to_params` (pressure dropped)."""
    return np.array([np.log(p.tau_a500), p.alpha, np.log(p.pwv_mm), p.ozone_du / 100.0], np.float64)


# ----------------------------------------------------------------------------------------------- synthetic ratchet
def camera_geometry(n_cam: int, rng, geometry: str = "layout"):
    """Boresight alt, az (deg) and band index (0 beta, 1 rho) of ``n_cam`` cameras.

    ``layout``: a random subset of the default ring layout and its band table (airmass 1-1.6 for the static cradle).
    ``uniform``: uniform in solid angle over airmass 1-2.5, bands alternating.
    """
    if geometry == "layout":
        from argus_sim.ring_layout import load_band_table, load_ring_layout

        t = load_ring_layout()
        bands = load_band_table(t.meta["band_table"])
        idx = rng.choice(len(t), n_cam, replace=False)
        alt = 90.0 - np.asarray(t["zenith_dist"], np.float64)[idx]
        az = np.asarray(t["az"], np.float64)[idx]
        band = np.array([0 if bands[int(i)] == "b" else 1 for i in np.asarray(t["tel_id"])[idx]])
        return alt, az, band
    if geometry == "uniform":
        cos_zd = rng.uniform(1.0 / 2.5, 1.0, n_cam)  # uniform in solid angle over X in [1, 2.5]
        alt = 90.0 - np.degrees(np.arccos(cos_zd))
        az = rng.uniform(0.0, 360.0, n_cam)
        return alt, az, np.arange(n_cam) % 2
    raise ValueError(f"geometry must be 'layout' or 'uniform', not {geometry!r}")


def grey_basis(alt, az) -> np.ndarray:
    """Low-order grey basis (n_cam, 5): u, v, u^2, uv, v^2 of the tangent-plane position (u, v) = zd (sin az, cos az).

    No constant term: a constant is degenerate with the mean zero point (set by the zero-point prior).
    """
    zd = np.radians(90.0 - np.asarray(alt))
    a = np.radians(np.asarray(az))
    u, v = zd * np.sin(a), zd * np.cos(a)
    return np.stack([u, v, u * u, u * v, v * v], axis=1)


def draw_temperatures(n: int, rng) -> np.ndarray:
    """Crude Gaia-XP-like mix at G 10-15: 60% FGK dwarfs, 25% K giants / cool dwarfs, 15% A/F; clipped 3500-10000 K."""
    kind = rng.choice(3, n, p=[0.60, 0.25, 0.15])
    logt = np.where(
        kind == 0,
        rng.normal(np.log10(5800.0), 0.05, n),
        np.where(kind == 1, rng.normal(np.log10(4500.0), 0.04, n), rng.uniform(np.log10(6500.0), 4.0, n)),
    )
    return np.clip(10.0**logt, 3500.0, 10000.0)


def draw_magnitudes(n: int, rng, lo=10.0, hi=15.0, slope=0.35) -> np.ndarray:
    """Magnitudes with counts proportional to 10^(slope m) on [lo, hi]."""
    a, b = 10.0 ** (slope * lo), 10.0 ** (slope * hi)
    return np.log10(a + rng.uniform(0, 1, n) * (b - a)) / slope


def phot_sigma(mag, floor=0.003, k12=0.002) -> np.ndarray:
    """Photometric error (mag): ``floor`` in quadrature with a Poisson-like ``k12`` 10^(0.2 (m - 12))."""
    return np.hypot(floor, k12 * 10.0 ** (0.2 * (np.asarray(mag) - 12.0)))


def _trapz_weights(nu):
    q = np.empty_like(nu)
    d = np.diff(nu)
    q[0], q[-1] = d[0] / 2, d[-1] / 2
    q[1:-1] = (d[:-1] + d[1:]) / 2
    return q


def make_ratchet(
    rng,
    n_cam: int = 200,
    n_star: int = 100,
    geometry: str = "layout",
    zp_sd: float = 0.02,
    grey_sd: float = 0.01,
    cat_sd: float = 0.003,
    temp_err: float = 0.02,
    night: int = 0,
    model=None,
) -> dict:
    """Synthetic reference-star photometry of one ratchet (truth computed by exact band integrals per star)."""
    m = model if model is not None else _default_band_model()
    alt, az, band = camera_geometry(n_cam, rng, geometry)
    X = 1.0 / np.sin(np.radians(alt))
    clim = climatology_by_ratchet([night], [int(rng.integers(2**31))], seed=int(rng.integers(2**31)))
    truth = AtmosphereParams(*(float(clim[k][0]) for k in clim))
    zp = rng.normal(0.0, zp_sd, n_cam)
    phi = grey_basis(alt, az)
    g = phi @ rng.standard_normal(phi.shape[1])
    g = (g - g.mean()) / g.std() * grey_sd

    cam = np.repeat(np.arange(n_cam), n_star)
    temp = draw_temperatures(n_cam * n_star, rng)
    mag = draw_magnitudes(n_cam * n_star, rng)
    t_nu = _transmission_nu(truth, X, m, np, "kdist")  # (n_cam, n_nu)
    q = _trapz_weights(m.nu)
    lam = C_NM_HZ / m.nu
    ext = np.empty(n_cam * n_star)
    for c in range(n_cam):
        sl = slice(c * n_star, (c + 1) * n_star)
        f = np.stack([blackbody_fnu(t)(lam) for t in temp[sl]])  # (n_star, n_nu)
        wf = f * (m.weights[BANDS[band[c]]] * q)
        ext[sl] = -2.5 * np.log10((wf @ t_nu[c]) / wf.sum(axis=1))
    sig_phot = phot_sigma(mag)
    d = ext + zp[cam] + g[cam] + rng.normal(0, 1, cam.size) * sig_phot + rng.normal(0, cat_sd, cam.size)
    temp_cat = temp * (1.0 + temp_err * rng.standard_normal(temp.size))
    return dict(
        alt=alt,
        az=az,
        X=X,
        band=band,
        cam=cam,
        temp=temp,
        temp_cat=temp_cat,
        mag=mag,
        d=d,
        sigma=np.hypot(sig_phot, cat_sd),
        truth=truth,
        zp=zp,
        grey=g,
        phi=phi,
        ext_true=ext,
    )


# ------------------------------------------------------------------------------------------------- forward model
class Forward:
    """Extinction of every star (and of an AB source per camera) as a function of theta', in jax.

    The band integral against a blackbody is tabulated per camera on :data:`T_GRID` and interpolated linearly in
    log T at each star's catalog temperature.
    """

    def __init__(self, model=None):  # noqa: D107
        import jax
        import jax.numpy as jnp

        self.jax, self.jnp = jax, jnp
        self.m = model if model is not None else _default_band_model()
        q = _trapz_weights(self.m.nu)
        lam = C_NM_HZ / self.m.nu
        f = np.stack([blackbody_fnu(t)(lam) for t in T_GRID] + [np.ones_like(lam)])  # (nT + 1, n_nu); last AB
        basis = []
        for b in BANDS:
            wf = f * (self.m.weights[b] * q)
            basis.append(wf / wf.sum(axis=1, keepdims=True))
        self.basis = jnp.asarray(np.stack(basis))  # (2, nT + 1, n_nu)
        self._jit_pred = jax.jit(self._pred)
        self._jit_jac = jax.jit(jax.jacfwd(lambda u, *a: self._pred(u, *a)[0]))

    @staticmethod
    def interp(temp_cat):
        """Lower node index and log-T weight of each catalog temperature on :data:`T_GRID`."""
        lt, lg = np.log(np.clip(temp_cat, T_GRID[0], T_GRID[-1])), np.log(T_GRID)
        i0 = np.clip(np.searchsorted(lg, lt) - 1, 0, len(lg) - 2)
        return i0, (lt - lg[i0]) / (lg[i0 + 1] - lg[i0])

    def _pred(self, u, X, band, cam, i0, w1):
        jnp = self.jnp
        t_nu = _transmission_nu(theta_to_params(u, jnp), X, self.m, jnp, "kdist")  # (n_cam, n_nu)
        e = -2.5 * jnp.log10(jnp.einsum("cn,btn->bct", t_nu, self.basis))  # (2, n_cam, nT + 1)
        e = jnp.where(band[:, None] == 1, e[1], e[0])
        star = e[cam, i0] * (1.0 - w1) + e[cam, i0 + 1] * w1
        return star, e[:, -1]

    def pred(self, u, data):
        """Star extinctions (n_star_total,) and per-camera AB extinction (n_cam,) at theta' ``u``."""
        args = self._args(data)
        s, ab = self._jit_pred(self.jnp.asarray(u), *args)
        return np.asarray(s), np.asarray(ab)

    def jac(self, u, data):
        """Jacobian of the star extinctions in theta', (n_star_total, 4)."""
        return np.asarray(self._jit_jac(self.jnp.asarray(u), *self._args(data)))

    def _args(self, data):
        if "_args" not in data:
            i0, w1 = self.interp(data["temp_cat"])
            jnp = self.jnp
            data["_args"] = tuple(jnp.asarray(a) for a in (data["X"], data["band"], data["cam"], i0, w1))
        return data["_args"]


# ------------------------------------------------------------------------------------------------------------ fit
def fit_ratchet(
    fwd: Forward,
    data: dict,
    chromatic: bool = True,
    zp_prior: float = 0.02,
    theta_prior_scale: float = 1.0,
    max_iter: int = 30,
) -> dict:
    """MAP fit of theta' (if ``chromatic``), zero points and grey coefficients by Levenberg-Marquardt.

    Returns theta', the zero points, the grey coefficients, the AB zero point per camera, the theta' covariance and the
    final chi^2.  ``chromatic=False`` keeps theta' at the prior centre (the grey-only fit: one linear solve).
    """
    n_cam = len(data["X"])
    cam, phi = data["cam"], data["phi"]
    w = 1.0 / data["sigma"]
    j_lin = np.zeros((cam.size, n_cam + phi.shape[1]))
    j_lin[np.arange(cam.size), cam] = 1.0
    j_lin[:, n_cam:] = phi[cam]
    n_t = 4 if chromatic else 0
    # prior precision (diagonal): theta', zero points, grey (essentially flat)
    p_sd = np.concatenate([PRIOR_SD[:n_t] * theta_prior_scale, np.full(n_cam, zp_prior), np.full(phi.shape[1], 10.0)])
    p_mu = np.concatenate([PRIOR_MEAN[:n_t], np.zeros(n_cam + phi.shape[1])])

    def unpack(p):
        u = p[:n_t] if chromatic else PRIOR_MEAN
        return u, p[n_t:]

    def objective(p):
        u, lin = unpack(p)
        s, ab = fwd.pred(u, data)
        r = (data["d"] - s - j_lin @ lin) * w
        return r, s, ab, float(r @ r + np.sum(((p - p_mu) / p_sd) ** 2))

    p = p_mu.copy()
    lam = 1e-3 if chromatic else 0.0  # the grey-only problem is linear: one undamped step is exact
    r, _s, ab, chi2 = objective(p)
    for _ in range(max_iter):
        u, _lin = unpack(p)
        jt = fwd.jac(u, data) if chromatic else np.zeros((cam.size, 0))
        J = np.concatenate([jt, j_lin], axis=1) * w[:, None]
        A = J.T @ J + np.diag(1.0 / p_sd**2)
        g = J.T @ r - (p - p_mu) / p_sd**2
        improved = False
        for _try in range(10):
            step = np.linalg.solve(A + lam * np.diag(np.diag(A)), g)
            r2, _s2, ab2, chi2_new = objective(p + step)
            if chi2_new < chi2:
                p, r, ab, improved = p + step, r2, ab2, True
                lam = max(lam / 10, 1e-9)
                break
            lam *= 10
        if not improved or abs(chi2 - chi2_new) < 1e-6 * max(chi2, 1.0) or not chromatic:
            chi2 = min(chi2, chi2_new)
            break
        chi2 = chi2_new
    u, lin = unpack(p)
    cov = np.linalg.inv(A)[:n_t, :n_t] if chromatic else np.zeros((0, 0))
    zp, a = lin[:n_cam], lin[n_cam:]
    return dict(
        u=np.asarray(u, np.float64),
        zp=zp,
        grey_coef=a,
        Z_ab=zp + phi @ a + ab,
        cov=cov,
        chi2=chi2,
        n_data=cam.size,
    )


# ----------------------------------------------------------------------------------------------------- evaluation
def colour_terms(params: AtmosphereParams, X, model=None, hot=10000.0, cool=3500.0) -> dict:
    """Extinction of a ``hot`` minus a ``cool`` blackbody (mag), per band, at each airmass ``X``."""
    xs = np.atleast_1d(X)
    hot_e = band_extinction(params, xs, sed=blackbody_fnu(hot), model=model)
    cool_e = band_extinction(params, xs, sed=blackbody_fnu(cool), model=model)
    return {b: np.asarray(hot_e[b] - cool_e[b]) for b in BANDS}


def evaluate(fwd: Forward, data: dict, fit: dict) -> dict:
    """Errors of a fit (fit minus truth): theta, per-camera AB zero point and colour term per band (mmag)."""
    truth = data["truth"]
    _s, ab_true = fwd.pred(params_to_theta(truth), data)
    z_true = data["zp"] + data["grey"] + ab_true
    p_fit = theta_to_params(fit["u"] if fit["u"].size else PRIOR_MEAN)
    ct_true, ct_fit = colour_terms(truth, data["X"], fwd.m), colour_terms(p_fit, data["X"], fwd.m)
    ct13_true, ct13_fit = colour_terms(truth, 1.3, fwd.m), colour_terms(p_fit, 1.3, fwd.m)
    out = {
        "dlog_tau": float(np.log(p_fit.tau_a500 / truth.tau_a500)),
        "dalpha": float(p_fit.alpha - truth.alpha),
        "dlog_pwv": float(np.log(p_fit.pwv_mm / truth.pwv_mm)),
        "dozone": float(p_fit.ozone_du - truth.ozone_du),
        "chi2_per_dof": fit["chi2"] / fit["n_data"],
    }
    for i, b in enumerate(BANDS):
        sel = data["band"] == i
        dz = 1e3 * (fit["Z_ab"] - z_true)[sel]
        out[f"zp_mean_{b}"] = float(dz.mean())
        out[f"zp_rms_{b}"] = float(np.sqrt(np.mean((dz - dz.mean()) ** 2)))  # camera-to-camera, common offset removed
        dct = 1e3 * (ct_fit[b] - ct_true[b])[sel]
        out[f"ct_rms_{b}"] = float(np.sqrt(np.mean(dct**2)))
        out[f"ct13_{b}"] = float(1e3 * (ct13_fit[b] - ct13_true[b])[0])
        out[f"ct13_true_{b}"] = float(1e3 * ct13_true[b][0])
    return out


def summarise(rows: list[dict]) -> dict:
    """Mean and standard deviation over realisations of every metric."""
    keys = rows[0].keys()
    return {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))) for k in keys}


def run(n_real=20, n_cam=200, n_star=100, geometry="layout", seed=1, theta_prior_scale=1.0, verbose=True) -> dict:
    """Fit ``n_real`` synthetic ratchets with the chromatic, chromatic-flat-zp and grey-only models; summary dict."""
    import jax

    jax.config.update("jax_enable_x64", True)
    fwd = Forward()
    rng = np.random.default_rng(seed)
    res = {"chromatic": [], "chromatic_flat_zp": [], "grey_only": []}
    post_sd, corr = [], []
    t0 = time.time()
    for k in range(n_real):
        data = make_ratchet(rng, n_cam, n_star, geometry=geometry, night=k, model=fwd.m)
        fits = {
            "chromatic": fit_ratchet(fwd, data, True, theta_prior_scale=theta_prior_scale),
            "chromatic_flat_zp": fit_ratchet(fwd, data, True, zp_prior=10.0, theta_prior_scale=theta_prior_scale),
            "grey_only": fit_ratchet(fwd, data, False),
        }
        for name, f in fits.items():
            res[name].append(evaluate(fwd, data, f))
        cov = fits["chromatic"]["cov"]
        sd = np.sqrt(np.diag(cov))
        post_sd.append(sd / (PRIOR_SD * theta_prior_scale))
        corr.append(cov / np.outer(sd, sd))
        if verbose:
            e = res["chromatic"][-1]
            print(
                f"[{k + 1}/{n_real}] {time.time() - t0:6.1f}s truth tau={data['truth'].tau_a500:.4f} "
                f"alpha={data['truth'].alpha:.2f} pwv={data['truth'].pwv_mm:.1f}  fit dlnTau={e['dlog_tau']:+.3f} "
                f"dAlpha={e['dalpha']:+.2f} dlnPWV={e['dlog_pwv']:+.2f}  chi2/N={e['chi2_per_dof']:.2f}",
                flush=True,
            )
    out = {name: summarise(rows) for name, rows in res.items()}
    out["posterior_sd_over_prior_sd"] = dict(zip(THETA_NAMES, np.mean(post_sd, axis=0).round(3).tolist()))
    out["mean_posterior_corr"] = np.mean(corr, axis=0).round(2).tolist()
    out["config"] = dict(
        n_real=n_real,
        n_cam=n_cam,
        n_star=n_star,
        geometry=geometry,
        seed=seed,
        theta_prior_scale=theta_prior_scale,
        runtime_s=round(time.time() - t0, 1),
    )
    return out


def _print_summary(out: dict) -> None:
    def ms(v, fmt="{:+.3f}"):
        return f"{fmt.format(v[0])} +- {fmt.format(v[1]).lstrip('+')}"

    print("\nbias +- scatter over realisations (fit minus truth)")
    for name in ("chromatic", "chromatic_flat_zp", "grey_only"):
        s = out[name]
        print(f"\n  {name}")
        print(
            f"    ln tau_a500 {ms(s['dlog_tau'])}   alpha {ms(s['dalpha'], '{:+.2f}')}   "
            f"ln PWV {ms(s['dlog_pwv'], '{:+.2f}')}   ozone {ms(s['dozone'], '{:+.1f}')} DU"
        )
        for b in BANDS:
            print(
                f"    {b:4s}: AB zp rms (per camera) {s[f'zp_rms_{b}'][0]:5.2f} mmag, common offset "
                f"{ms(s[f'zp_mean_{b}'], '{:+.2f}')} mmag; colour term (10000-3500 K) rms {s[f'ct_rms_{b}'][0]:5.2f} "
                f"mmag at camera X, at X=1.3 {ms(s[f'ct13_{b}'], '{:+.2f}')} mmag (true {s[f'ct13_true_{b}'][0]:.1f})"
            )
    print("\n  chromatic fit: posterior sd / prior sd", out["posterior_sd_over_prior_sd"])
    print("  mean posterior correlation (ln tau, alpha, ln PWV, O3):")
    for row in out["mean_posterior_corr"]:
        print("   ", " ".join(f"{v:+.2f}" for v in row))
    print(f"\n  runtime {out['config']['runtime_s']} s")


def main(argv=None):
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-real", type=int, default=20)
    ap.add_argument("--n-cam", type=int, default=200)
    ap.add_argument("--n-star", type=int, default=100)
    ap.add_argument("--geometry", choices=("layout", "uniform"), default="layout")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--theta-prior-scale", type=float, default=1.0, help="multiply the climatology prior widths")
    ap.add_argument("--json", help="write the summary to this file")
    a = ap.parse_args(argv)
    out = run(a.n_real, a.n_cam, a.n_star, a.geometry, a.seed, a.theta_prior_scale)
    _print_summary(out)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
