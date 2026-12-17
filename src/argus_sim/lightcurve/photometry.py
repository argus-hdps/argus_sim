"""The light-curve photometric model.

These are pure functions of a visit table and the band zero points. For a source of AB magnitude m in band b, one
frame of exposure t, throughput T and background noise sigma_bkg:

    S   = zp_b 10^(-0.4 m) QE_b t T           electrons
    var = sigma_bkg^2 + S                      (the source term can be switched off)
    snr = S / sqrt(var),   sigma_mag = sqrt((2.5 / ln 10 / snr)^2 + floor^2)

A slot is one 60-s exposure, or in bright time the stack of sixty 1-s frames. ``per="slot"`` (the default) gives
the numbers for the slot: signal n S and variance n var for its n_frames frames. ``per="frame"`` gives them for
one frame. The two differ only for fast slots.
"""

from __future__ import annotations

import inspect

import astropy.table as tbl
import numpy as np

MAG_PER_FRAC = 2.5 / np.log(10.0)
CADENCES = ("slot", "native")
PER = ("slot", "frame")
AB_MAG_1_UJY = 23.9


def _band_constants(band, zeropoints: dict) -> tuple[np.ndarray, np.ndarray]:
    band = np.asarray(band).astype(str)
    zp, qe = np.empty(len(band)), np.empty(len(band))
    for b in np.unique(band):
        if b not in zeropoints:
            raise KeyError(f"no zero point for band {b!r}; the zero points cover {sorted(zeropoints)}")
        sel = band == b
        zp[sel] = zeropoints[b]["zp_photons_per_sec"]
        qe[sel] = zeropoints[b]["band_qe"]
    return zp, qe


def _f(vis, name: str) -> np.ndarray:
    return np.asarray(vis[name], dtype=np.float64)


def _electrons_per_mag0(vis, zeropoints: dict) -> np.ndarray:
    """Electrons per frame from a source of magnitude 0: zp QE t T."""
    zp, qe = _band_constants(vis["band"], zeropoints)
    return zp * qe * _f(vis, "exptime_s") * _f(vis, "throughput")


def _n(vis, per: str) -> np.ndarray | float:
    if per not in PER:
        raise ValueError(f"per must be one of {PER}, not {per!r}")
    return _f(vis, "n_frames") if per == "slot" else 1.0


def source_electrons(vis, mag, zeropoints: dict) -> np.ndarray:
    """Source electrons in one frame of each row."""
    return _electrons_per_mag0(vis, zeropoints) * 10.0 ** (-0.4 * np.asarray(mag, dtype=np.float64))


def snr(vis, mag, zeropoints: dict, *, source_poisson: bool = True, per: str = "slot") -> np.ndarray:
    """Return the SNR of a source of magnitude ``mag`` (scalar or one per row) in each row's slot or frame."""
    n = _n(vis, per)
    s = source_electrons(vis, mag, zeropoints)
    var = _f(vis, "sigma_bkg_e") ** 2 + (s if source_poisson else 0.0)
    return s / np.sqrt(var) * np.sqrt(n)


def sigma_mag(
    vis, mag, zeropoints: dict, *, floor: float = 0.005, source_poisson: bool = True, per: str = "slot"
) -> np.ndarray:
    """Return the magnitude error per row: the SNR term and the systematic floor added in quadrature."""
    return np.hypot(MAG_PER_FRAC / snr(vis, mag, zeropoints, source_poisson=source_poisson, per=per), floor)


def limit_mag(
    vis, zeropoints: dict, *, nsigma: float = 5.0, source_poisson: bool = True, per: str = "slot"
) -> np.ndarray:
    """Return the magnitude at which each row's slot or frame reaches SNR ``nsigma``.

    Solves n S^2 = k^2 (sigma^2 + S) for the signal S per frame, with n frames (1 for ``per="frame"``).
    """
    k2 = float(nsigma) ** 2
    n = _n(vis, per)
    var_b = _f(vis, "sigma_bkg_e") ** 2
    if source_poisson:
        s = (k2 + np.sqrt(k2 * k2 + 4.0 * n * k2 * var_b)) / (2.0 * n)
    else:
        s = np.sqrt(k2 * var_b / n)
    return -2.5 * np.log10(s / _electrons_per_mag0(vis, zeropoints))


def _frames(vis) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slot index, frame index within the slot and frame start mjd, for every frame of every slot."""
    n = np.asarray(vis["n_frames"], dtype=np.int64)
    slot_of = np.repeat(np.arange(len(vis)), n)
    k = np.arange(len(slot_of)) - np.repeat(np.cumsum(n) - n, n)
    mjd = _f(vis, "mjd")[slot_of] + k * _f(vis, "exptime_s")[slot_of] / 86400.0
    return slot_of, k, mjd


def _frame_table(vis, slot_of, k, mjd) -> tbl.Table:
    out = tbl.Table(vis[slot_of], copy=False)
    out["mjd"] = mjd
    out["n_frames"] = np.ones(len(out), dtype=np.asarray(vis["n_frames"]).dtype)
    out["frame"] = k
    return out


def _wants_vis(model) -> bool:
    try:
        return "vis" in inspect.signature(model).parameters
    except (TypeError, ValueError):
        return False


def _evaluate(model, mjd, band, rows) -> np.ndarray:
    if _wants_vis(model):
        m = model(mjd, band, vis=rows() if callable(rows) else rows)
    else:
        m = model(mjd, band)
    return np.asarray(m, dtype=np.float64) * np.ones(len(mjd))


ATM_COLUMNS = ("atm_pressure_hpa", "atm_ozone_du", "atm_tau_a500", "atm_alpha", "atm_pwv_mm")


def _sed_fnu(sed):
    """Return ``sed`` as a callable f_nu(lambda_nm): a callable as it is, a number as a blackbody temperature (K)."""
    from ..atmosphere_model import blackbody_fnu

    if callable(sed):
        return sed
    if isinstance(sed, (bool, np.bool_)) or not np.isscalar(sed):
        raise TypeError(f"sed must be a callable f_nu(lambda_nm) or a blackbody temperature in K, not {sed!r}")
    return blackbody_fnu(float(sed))


def _check_sed(f) -> None:
    """Refuse an SED that is not finite and non-negative on the band model's grid, or is zero in a band."""
    from ..atmosphere_model import _default_band_model, _sed_on_grid

    m = _default_band_model()
    v = np.asarray(_sed_on_grid(f, m, np), np.float64) * np.ones(len(m.nu))
    if not np.all(np.isfinite(v)) or np.any(v < 0):
        raise ValueError("sed must be finite and non-negative from 300 to 1100 nm (the throughput grid)")
    for b, w in m.weights.items():
        if not np.any(v[w > 0] > 0):
            raise ValueError(f"sed is zero throughout band {b!r}")


def color_term(vis, sed) -> np.ndarray:
    """Return the atmospheric colour term (mag) of a source of SED ``sed`` in each visit row.

    The extinction of the source minus that of a flat-f_nu (AB) source at the row's atmospheric state, airmass and
    band (atmosphere_model.sed_color_term); the survey's throughput and zero points assume a flat-f_nu source, so a
    source gives 10^(-0.4 color_term) times the electrons its natural-system magnitude implies.  The state is the
    row's ``atm_*`` columns (a run with observatory.atm_variation) or, without them, the default state
    (:class:`argus_sim.atmosphere_model.AtmosphereParams`), the closed-form model of ``mcdonald_physical_atm.txt``.
    A store without the columns raised that profile to the airmass; the two give colour terms within 1.2 mmag at
    X <= 3 (rho, 3,500 K; beta < 0.001 mmag).  A store made with another atmosphere file differs more (``pachon``:
    1.2 mmag in rho).  ``sed`` is a callable f_nu(lambda_nm) (any normalisation) or a blackbody
    temperature (K).  Rows sharing a state, airmass and band are computed once.
    """
    from ..atmosphere_model import AtmosphereParams, sed_color_term
    from ..throughput import canonical_band

    if all(k in vis.colnames for k in ATM_COLUMNS):
        state = [_f(vis, k) for k in ATM_COLUMNS]
    else:
        state = [np.full(len(vis), float(v)) for v in AtmosphereParams()]
    f = _sed_fnu(sed)
    band = np.array([canonical_band(b) for b in np.asarray(vis["band"]).astype(str)])
    names, bidx = np.unique(band, return_inverse=True)
    key = np.column_stack([*state, _f(vis, "airmass"), bidx.ravel().astype(np.float64)])
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    ct = sed_color_term(AtmosphereParams(*uniq[:, :5].T), uniq[:, 5], f)
    out = np.empty(len(uniq))
    for i, b in enumerate(names):
        if b not in ct:
            raise KeyError(f"no atmospheric band model for band {b!r}; it has {sorted(ct)}")
        sel = uniq[:, 6] == i
        out[sel] = ct[b][sel]
    return out[inv]


def sed_colors(sed, sed_band: str) -> dict:
    """Natural-system colour m_b - m_sed_band of a source of SED ``sed`` above the atmosphere, per band (mag).

    From :func:`argus_sim.atmosphere_model.natural_mags` (filter x QE x optics, the response of the colour term).
    """
    from ..atmosphere_model import natural_mags
    from ..throughput import canonical_band

    f = _sed_fnu(sed)
    _check_sed(f)
    m = natural_mags(f)
    ref = canonical_band(sed_band)
    if ref not in m:
        raise KeyError(f"no band model for sed_band {sed_band!r}; it has {sorted(m)}")
    return {b: float(v - m[ref]) for b, v in m.items()}


def _sed_model(model, sed_band: str, colors: dict):
    """Return the model in each row's band: ``model`` evaluated in ``sed_band`` plus the SED's colour."""
    from ..throughput import canonical_band

    def offset(band):
        names, inv = np.unique(np.asarray(band).astype(str), return_inverse=True)
        c = np.empty(len(names))
        for i, b in enumerate(names):
            cb = canonical_band(b)
            if cb not in colors:
                raise KeyError(f"no band model for band {b!r}; the SED colours have {sorted(colors)}")
            c[i] = colors[cb]
        return c[inv.ravel()]

    if _wants_vis(model):

        def wrapped(mjd, band, vis):
            return _evaluate(model, mjd, np.full(len(mjd), sed_band), vis) + offset(band)

    else:

        def wrapped(mjd, band):
            return _evaluate(model, mjd, np.full(len(mjd), sed_band), None) + offset(band)

    return wrapped


def spectrum_mags(vis, spectrum, mjd=None) -> tuple[np.ndarray, np.ndarray]:
    """Return the natural-system magnitude and the colour term of a time-varying source in each visit row.

    ``spectrum(lam_nm, mjd)`` takes wavelengths (nm, shape (n_lam,)) and times (shape (n,)) and returns f_nu
    (erg s^-1 cm^-2 Hz^-1) of shape (n, n_lam); see :func:`sncosmo_spectrum`.  It is evaluated at ``mjd`` (default:
    each row's mean frame time, the slot start for a 60-s slot) and integrated through the band's filter x QE x
    optics curve, above the atmosphere (the magnitude) and through the row's atmosphere (``atm_*`` columns, or the
    default state, as :func:`color_term`): the colour term is the difference
    (atmosphere_model.source_mags).  A row where the source has no flux gets an infinite magnitude and colour term 0.
    """
    from ..atmosphere_model import AtmosphereParams, band_support, source_mags
    from ..throughput import canonical_band

    t = _f(vis, "mjd") + 0.5 * (_f(vis, "n_frames") - 1.0) * _f(vis, "exptime_s") / 86400.0 if mjd is None else mjd
    t = np.asarray(t, np.float64)
    if all(k in vis.colnames for k in ATM_COLUMNS):
        state = [_f(vis, k) for k in ATM_COLUMNS]
    else:
        state = [np.full(len(vis), float(v)) for v in AtmosphereParams()]
    band = np.array([canonical_band(b) for b in np.asarray(vis["band"]).astype(str)])
    m_nat, ct = np.empty(len(vis)), np.empty(len(vis))
    for b in np.unique(band):
        sel = np.flatnonzero(band == b)
        sup = band_support(b)
        f = np.asarray(spectrum(sup.lam_nm, t[sel]), np.float64)
        if f.shape != (len(sel), len(sup.lam_nm)):
            raise ValueError(f"spectrum returned shape {f.shape}, not (n_times, n_lam) = {(len(sel), len(sup.lam_nm))}")
        if not np.all(np.isfinite(f)) or np.any(f < 0):
            raise ValueError(
                f"spectrum must be finite and non-negative over band {b!r} ({sup.lam_nm.min():.0f}-"
                f"{sup.lam_nm.max():.0f} nm)"
            )
        with np.errstate(divide="ignore", invalid="ignore"):
            mn, ma = source_mags(AtmosphereParams(*(s[sel] for s in state)), _f(vis, "airmass")[sel], f, sup)
        dark = ~np.isfinite(mn)
        m_nat[sel] = np.where(dark, np.inf, mn)
        with np.errstate(invalid="ignore"):
            ct[sel] = np.where(dark, 0.0, ma - mn)
    return m_nat, ct


def sncosmo_spectrum(model):
    """Return a ``spectrum(lam_nm, mjd)`` for :func:`inject` from an sncosmo Model (times in MJD).

    sncosmo gives f_lambda (erg s^-1 cm^-2 A^-1) at observer-frame wavelengths (A); this converts to f_nu.  The
    model is 0 outside its phase range, which inject treats as no source flux.
    """

    def spectrum(lam_nm, mjd):
        lam_a = np.asarray(lam_nm, np.float64) * 10.0
        order = np.argsort(lam_a)  # sncosmo needs increasing wavelengths
        flam = np.empty((len(np.atleast_1d(mjd)), len(lam_a)))
        flam[:, order] = np.atleast_2d(model.flux(np.atleast_1d(np.asarray(mjd, np.float64)), lam_a[order]))
        return flam * lam_a**2 / 2.99792458e18

    return spectrum


INJECT_PASSTHROUGH = ("source", "tanseg_id", "subarray", "ratchet", "night", "slot", "frame", "n_frames")


def inject(
    vis,
    model,
    zeropoints: dict,
    *,
    rng: np.random.Generator,
    floor: float = 0.005,
    cadence: str = "slot",
    nsigma: float = 5.0,
    source_poisson: bool = True,
    sed=None,
    sed_band: str | None = None,
    spectrum=None,
) -> tbl.Table:
    """Simulate photometry of a model light curve at the visits.

    ``model(mjd, band)`` returns the AB magnitude for arrays of frame start times and band names. If the model has
    a parameter named ``vis``, it is called as ``model(mjd, band, vis=rows)``, where ``rows`` holds the visit row
    of each evaluation (fast slots already expanded into frames, so ``len(rows) == len(mjd)``). A model can then
    depend on the exposure, for example on the seeing:

        def blended(mjd, band, vis):
            # a neighbour 3 arcsec away leaks more light into the aperture in poor seeing
            seeing = vis["seeing_zenith"] * vis["airmass"] ** 0.6
            return -2.5 * np.log10(10 ** (-0.4 * 18.0) + 0.05 * seeing * 10 ** (-0.4 * 17.0))

    ``cadence="slot"`` (the default) gives one row per slot, in the input order. A fast slot is the mean of its
    sixty 1-s frames, with the model evaluated at every frame. ``cadence="native"`` gives one row per frame: each
    fast slot becomes sixty rows at the slot start + k s, drawn independently from the slot's parameters.

    Fluxes are drawn in electrons per frame: flux_obs = flux_true (1 + f g1) + sqrt(var) g2, with g1, g2 unit
    normal and f = floor / (2.5 / ln 10). ``flux_err_e`` = sqrt(var + (f flux_true)^2) is the total error, so the
    pulls (flux_obs - flux_true) / flux_err are unit normal. Each output row gets the floor once; a fast slot's
    floor does not average down over its frames. The ``_ujy`` columns give the same fluxes in microjansky
    (AB 23.9 = 1 uJy); they do not depend on exposure time or throughput, so rows can be averaged (with ``sed``
    they still carry the airmass-dependent colour term).  ``limit_mag`` is the row's nsigma limit for a flat-f_nu
    source, the same as ``limit_mag(vis)`` for slots, in the system of ``mag_obs``; in ``mag_true`` terms the
    source's limit is ``limit_mag - color_term``.

    ``model`` gives natural-system magnitudes above the atmosphere: AB magnitudes through each band's filter x QE x
    optics, which is what the zero points (for a flat-f_nu source) convert to electrons.  For a source of known
    spectrum, give it as ``sed`` (a callable f_nu(lambda_nm), any normalisation, or a blackbody temperature in K)
    with ``sed_band``: the model is then evaluated in ``sed_band`` only, as the normalisation, and each row's
    magnitude is that plus the SED's natural-system colour (:func:`sed_colors`), so the colours and the colour term
    use the same response as the zero points.  The source's atmospheric colour term (:func:`color_term`) is applied too, at the
    row's ``atm_*`` state (a run with observatory.atm_variation) or the default state: its electrons are scaled by
    10^(-0.4 color_term), so ``flux_true``, ``flux_obs`` and ``mag_obs`` are what a flat-f_nu calibration would
    report, while ``mag_true`` is the natural-system magnitude above the atmosphere.  The output then has a
    ``color_term`` column (mag).  The SED is fixed in time: a source whose spectrum changes needs a model per band
    (and no ``sed``).  A callable must cover the bands (300 to 1100 nm): one that interpolates a shorter table and
    holds its end values gives wrong colours without an error.

    ``spectrum`` (with ``model=None``) is a source whose spectrum changes in time, e.g. a supernova
    (:func:`sncosmo_spectrum`): ``spectrum(lam_nm, mjd)`` gives absolute f_nu, so it sets the magnitudes itself.  It is
    evaluated once per row, at the row's mean frame time (with ``cadence="native"`` every frame of a fast slot gets
    its slot's value), and integrated through each row's band and atmosphere (:func:`spectrum_mags`): ``mag_true``
    is the natural-system magnitude above the atmosphere and ``color_term`` the atmospheric colour term, as with
    ``sed``.

    Without ``sed`` every source is treated as flat in f_nu through the atmosphere: its colour term is dropped.  At
    the default state that is -40 mmag (beta) and -7 mmag (rho) at X = 1 for a 3,500 K star, -77 and -16 at X = 2,
    and +22 and +8 at X = 2 for a 30,000 K one.  A visit store made before the survey used the optics transmission
    curve carries a flat-source throughput residual, the same for every SED (atmosphere_model's docstring: -2 mmag
    at X = 1 and +11 mmag at X = 2 in beta, under 1.5 mmag in rho).
    """
    if cadence not in CADENCES:
        raise ValueError(f"cadence must be one of {CADENCES}, not {cadence!r}")
    frac_floor = float(floor) / MAG_PER_FRAC
    dm = None
    slot_of, k, frame_mjd = _frames(vis)
    if spectrum is not None:
        if model is not None or sed is not None or sed_band is not None:
            raise ValueError("inject: with spectrum, give no model, sed or sed_band (the spectrum sets the magnitudes)")
        m_nat, dm = spectrum_mags(vis, spectrum)
        model = None
    elif sed is not None:
        if sed_band is None:
            raise ValueError("inject: with sed, give sed_band, the band of the model's magnitude")
        model = _sed_model(model, sed_band, sed_colors(sed, sed_band))
        dm = color_term(vis, sed)
    elif sed_band is not None:
        raise ValueError("inject: sed_band is only used with sed")
    if spectrum is not None:
        mag_frame = m_nat[slot_of]
    else:
        frame_band = np.asarray(vis["band"]).astype(str)[slot_of]
        mag_frame = _evaluate(model, frame_mjd, frame_band, lambda: _frame_table(vis, slot_of, k, frame_mjd))
    if cadence == "native":
        rows = _frame_table(vis, slot_of, k, frame_mjd)
        per_mag0 = _electrons_per_mag0(rows, zeropoints)
        src_mag0 = per_mag0 if dm is None else per_mag0 * 10.0 ** (-0.4 * dm[slot_of])
        mag_true = mag_frame
        flux_true = src_mag0 * 10.0 ** (-0.4 * mag_true)
        var_stat = _f(rows, "sigma_bkg_e") ** 2 + (flux_true if source_poisson else 0.0)
        lim = limit_mag(rows, zeropoints, nsigma=nsigma, source_poisson=source_poisson, per="frame")
    else:
        rows = vis
        n = np.asarray(vis["n_frames"], dtype=np.int64)
        per_mag0 = _electrons_per_mag0(rows, zeropoints)
        src_mag0 = per_mag0 if dm is None else per_mag0 * 10.0 ** (-0.4 * dm)
        s_frame = src_mag0[slot_of] * 10.0 ** (-0.4 * mag_frame)
        s_sum = np.bincount(slot_of, s_frame, minlength=len(rows))
        flux_true = s_sum / n
        single = n == 1
        with np.errstate(divide="ignore"):
            mag_true = -2.5 * np.log10(flux_true / src_mag0)
        mag_true[single] = mag_frame[single[slot_of]]
        var_stat = (n * _f(rows, "sigma_bkg_e") ** 2 + (s_sum if source_poisson else 0.0)) / n**2
        lim = limit_mag(rows, zeropoints, nsigma=nsigma, source_poisson=source_poisson, per="slot")
    band = np.asarray(rows["band"]).astype(str)
    g = rng.standard_normal((2, len(rows)))
    flux_obs = flux_true * (1.0 + frac_floor * g[0]) + np.sqrt(var_stat) * g[1]
    flux_err = np.sqrt(var_stat + (frac_floor * flux_true) ** 2)
    pos = flux_obs > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        mag_obs = np.where(pos, -2.5 * np.log10(np.where(pos, flux_obs, 1.0) / per_mag0), np.nan)
        mag_err = np.where(pos, MAG_PER_FRAC * flux_err / np.where(pos, flux_obs, 1.0), np.nan)
    snr_obs = flux_obs / flux_err
    e_per_ujy = per_mag0 * 10.0 ** (-0.4 * AB_MAG_1_UJY)
    out = tbl.Table(
        {
            "mjd": _f(rows, "mjd"),
            "band": band,
            "tel_id": np.asarray(rows["tel_id"]),
            "exptime_s": _f(rows, "exptime_s"),
            "mag_true": mag_true,
            "flux_true_e": flux_true,
            "flux_obs_e": flux_obs,
            "flux_err_e": flux_err,
            "flux_true_ujy": flux_true / e_per_ujy,
            "flux_obs_ujy": flux_obs / e_per_ujy,
            "flux_err_ujy": flux_err / e_per_ujy,
            "mag_obs": mag_obs,
            "mag_err": mag_err,
            "snr_obs": snr_obs,
            "detected": snr_obs >= nsigma,
            "limit_mag": lim,
        }
    )
    for name in INJECT_PASSTHROUGH:
        if name in rows.colnames:
            out[name] = rows[name]
    if dm is not None:
        out["color_term"] = dm[slot_of] if cadence == "native" else dm
    out.meta.update(cadence=cadence, floor=float(floor), nsigma=float(nsigma), source_poisson=bool(source_poisson))
    return out


BIN_BY = ("night", "ratchet")
BIN_SPLIT = ("source", "tanseg_id")  # columns whose values are never binned together


def bin_lightcurve(lc, by="night", *, nsigma: float = 5.0, floor: float = 0.0) -> tbl.Table:
    """Bin an ``inject`` light curve per band, as inverse-variance means of ``flux_obs_ujy``.

    ``by`` is ``"night"``, ``"ratchet"`` or a bin width in days (bins of ``floor((mjd - mjd.min()) / by)``). Every
    measurement in a bin is used, detected or not, and bands are never mixed, nor are the positions (``source``)
    and tiles (``tanseg_id``) of a ``visits_many`` or ``visits_cone`` light curve. The binned error is that of the
    inverse-variance mean. The per-measurement errors already include each measurement's floor, and averaging
    reduces that floor as if it were random noise; real systematics may not average down. ``floor`` (mag, default
    0) adds a systematic to each binned flux in quadrature for users who want a floor per bin.

    Columns: ``mjd`` (mean of the bin's measurements), ``band``, ``n``, ``flux_ujy``, ``flux_err_ujy``, ``mag``
    (NaN when the flux is not positive), ``mag_err``, ``snr``, ``detected`` (snr >= nsigma), ``limit_mag`` (the
    magnitude of nsigma times the binned error), ``night`` or ``ratchet`` for those bins, and ``source`` and
    ``tanseg_id`` when the light curve has them. Rows are sorted by source, tanseg_id, mjd and band.
    """
    mjd = _f(lc, "mjd")
    if isinstance(by, str):
        if by not in BIN_BY:
            raise ValueError(f"by must be one of {BIN_BY} or a bin width in days, not {by!r}")
        key = np.asarray(lc[by], dtype=np.int64)
    else:
        width = float(by)
        if not width > 0:
            raise ValueError(f"the bin width must be positive, not {by!r}")
        key = np.floor((mjd - mjd.min()) / width).astype(np.int64) if len(mjd) else np.zeros(0, np.int64)
    band = np.asarray(lc["band"]).astype(str)
    names, band_idx = np.unique(band, return_inverse=True)
    split = [c for c in BIN_SPLIT if c in lc.colnames]
    extra = [np.asarray(lc[c], dtype=np.int64) for c in split]
    groups, inv = np.unique(np.stack([band_idx.ravel(), key, *extra]), axis=1, return_inverse=True)
    inv = inv.ravel()
    ng = groups.shape[1]
    w = 1.0 / _f(lc, "flux_err_ujy") ** 2
    sw = np.bincount(inv, w, minlength=ng)
    flux = np.bincount(inv, w * _f(lc, "flux_obs_ujy"), minlength=ng) / sw
    err = np.sqrt(1.0 / sw + (float(floor) / MAG_PER_FRAC * flux) ** 2)
    n = np.bincount(inv, minlength=ng)
    pos = flux > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        mag = np.where(pos, AB_MAG_1_UJY - 2.5 * np.log10(np.where(pos, flux, 1.0)), np.nan)
        mag_err = np.where(pos, MAG_PER_FRAC * err / np.where(pos, flux, 1.0), np.nan)
    out = tbl.Table(
        {
            "mjd": np.bincount(inv, mjd, minlength=ng) / n,
            "band": names[groups[0]] if ng else np.zeros(0, str),
            "n": n,
            "flux_ujy": flux,
            "flux_err_ujy": err,
            "mag": mag,
            "mag_err": mag_err,
            "snr": flux / err,
            "detected": flux / err >= nsigma,
            "limit_mag": AB_MAG_1_UJY - 2.5 * np.log10(nsigma * err),
        }
    )
    if isinstance(by, str):
        out[by] = groups[1]
    for i, c in enumerate(split):
        out[c] = groups[2 + i]
    out = out[np.lexsort((out["band"], out["mjd"], *[out[c] for c in reversed(split)]))]
    out.meta.update(by=by, nsigma=float(nsigma), floor=float(floor))
    return out
