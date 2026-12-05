"""Wrap a MulensModel ``Model`` as an ``inject`` model."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

MJD_TO_JD = 2400000.5
PARALLAX_PARAMS = ("pi_E_N", "pi_E_E", "pi_E")
COORD_TOL_ARCSEC = 1.0


def _per_band(value) -> dict | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        return dict(value)
    return {"beta": value, "rho": value}


def _band_value(table: dict, band: str, name: str):
    try:
        return table[band]
    except KeyError:
        raise KeyError(f"{name} has no value for band {band!r}; give one for each band of the visits.") from None


def heliocentric_correction_days(jd_utc, coords) -> np.ndarray:
    """Return HJD - JD in days at the JD (UTC) times ``jd_utc`` for a source at ``coords`` (a SkyCoord).

    The light-travel time is computed for the geocentre on a one-day grid and interpolated; the observer's place on
    the Earth changes it by at most 21 ms, and the linear interpolation errs by less than 0.1 s.
    """
    import astropy.units as u
    from astropy.coordinates import EarthLocation
    from astropy.time import Time

    jd = np.atleast_1d(np.asarray(jd_utc, np.float64))
    if jd.size == 0:
        return np.zeros(0)
    grid = np.arange(np.floor(jd.min()) - 1.0, np.ceil(jd.max()) + 2.0)
    geocentre = EarthLocation.from_geocentric(0.0, 0.0, 0.0, unit=u.m)
    ltt = Time(grid, format="jd", scale="utc", location=geocentre).light_travel_time(coords, kind="heliocentric")
    return np.interp(jd, grid, np.asarray(ltt.to_value(u.day), np.float64))


def from_mulens(
    model,
    baseline,
    *,
    source_fraction=1.0,
    gamma=None,
    source_flux_ratio=None,
    coords=None,
    window=None,
    n_sub: int = 1,
    time_system: str = "hjd",
):
    """Return an ``inject`` model, ``f(mjd, band, vis=None) -> AB mag``, for a MulensModel ``Model``.

    MulensModel gives the magnification A(t); the unlensed flux sets the magnitudes. In each band the flux is
    F = F_base (f_s A + 1 - f_s), with F_base the flux of the AB magnitude ``baseline`` (the source and any blend
    together, unlensed) and f_s the ``source_fraction`` (the source's share of that flux; 1 means no blending).
    Each of ``baseline``, ``source_fraction``, ``gamma`` and ``source_flux_ratio`` is a mapping from band
    (``"beta"``, ``"rho"``) to a value, or one value for both bands.

    - ``gamma``: the linear limb-darkening coefficient of each band (MulensModel's Gamma convention), for models
      with a finite-source magnification method. Without it MulensModel uses a uniform source.
    - ``source_flux_ratio``: for models with two sources, the flux of source 2 over source 1 in each band.
    - ``coords``: the event's position, anything MulensModel accepts ("18:00:00 -29:00:00", a SkyCoord). If not
      given, it is taken from the model, or else from each visit table's ``meta`` (``ra`` and ``dec``, which
      ``SurveyRun.visits`` sets), so one wrapper serves many positions; the model's ``coords`` are then set to
      those of the latest visits. Parallax models need it, and so does the heliocentric time correction. If both
      the model and the visits give a position and they differ by more than 1 arcsec, a ``ValueError`` is raised.
    - ``time_system``: the time system of the model's ``t_0`` and other epochs: ``"hjd"`` (full HJD, UTC, the
      microlensing convention; needs a position) or ``"jd"`` (full JD, UTC). The survey's MJD (UTC) is converted.
    - ``window``: ``(mjd_min, mjd_max)``. Outside it the magnification is taken as 1, which saves time for binary
      lenses; choose it wide enough to hold every feature of the light curve.
    - ``n_sub``: when the model is called with the visit rows (as ``inject`` does), the flux is averaged over
      ``n_sub`` times spread evenly across each exposure, ``exptime_s`` from its row: with the default of 1 the
      model is evaluated at mid-exposure. Raise it for caustic crossings that last about as long as an exposure.
      Called without the rows, the model is evaluated at the times given.

    The returned function can be passed to ``SurveyRun.inject`` or called directly for a model curve.

    Cost: the model is evaluated at every frame, so a 1-s ratchet costs sixty evaluations per slot (a five-year
    position has about 2 million frames). Parallax spends most of its time on the Earth's position, 10-40 us a
    frame, and VBBL binary-lens magnification about 140 us a frame times ``n_sub``. Query only the event's span
    (``visits(..., mjd_min=, mjd_max=)``) or set ``window``.
    """
    if time_system not in ("hjd", "jd"):
        raise ValueError(f"time_system must be 'hjd' or 'jd', not {time_system!r}.")
    if n_sub < 1:
        raise ValueError("n_sub must be at least 1.")
    base: dict = _per_band(baseline) or {}
    fs: dict = _per_band(source_fraction) or {}
    gam = _per_band(gamma)
    qf = _per_band(source_flux_ratio)
    if model.n_sources > 1 and qf is None:
        raise ValueError("The model has two sources: give source_flux_ratio for each band.")
    if model.n_sources == 1 and qf is not None:
        raise ValueError("source_flux_ratio is for models with two sources; this model has one.")
    for b, frac in fs.items():
        if not 0.0 < float(frac) <= 1.0:
            raise ValueError(f"source_fraction must be in (0, 1]; band {b!r} has {frac}.")
    parallax = any(p in model.parameters.parameters for p in PARALLAX_PARAMS)
    if coords is not None:
        model.coords = coords
    fixed_coords = model.coords is not None

    def _resolve_coords(vis):
        meta = getattr(vis, "meta", None) or {}
        if "ra" not in meta or "dec" not in meta or np.ndim(meta["ra"]) != 0:
            return
        from astropy.coordinates import SkyCoord

        vis_coords = SkyCoord(float(meta["ra"]), float(meta["dec"]), unit="deg")
        if not fixed_coords:
            model.coords = vis_coords  # follows the visits, so one wrapper can serve many positions
            return
        sep = model.coords.separation(vis_coords).arcsec
        if sep > COORD_TOL_ARCSEC:
            raise ValueError(
                f"The model's coordinates are {sep:.1f} arcsec from the visits' position "
                f"(ra {float(meta['ra']):.6f}, dec {float(meta['dec']):.6f})."
            )

    def _model_time(mjd):
        jd = mjd + MJD_TO_JD
        if time_system == "jd":
            return jd
        if model.coords is None:
            raise ValueError(
                "time_system='hjd' needs the event's position: pass coords=, set the model's coords, "
                "or call with visits from SurveyRun.visits (whose meta has ra and dec)."
            )
        return jd + heliocentric_correction_days(jd, model.coords)

    def f(mjd, band, vis=None):
        mjd = np.asarray(mjd, np.float64)
        band = np.asarray(band).astype(str)
        if band.shape != mjd.shape:
            band = np.broadcast_to(band, mjd.shape)
        if vis is not None:
            _resolve_coords(vis)
        if parallax and model.coords is None:
            raise ValueError("The model has parallax and no coordinates: pass coords= or set the model's coords.")
        if vis is not None and "exptime_s" in vis.colnames:
            k = (np.arange(n_sub) + 0.5) / n_sub
            t = mjd[:, None] + np.asarray(vis["exptime_s"], np.float64)[:, None] / 86400.0 * k[None, :]
        else:
            t = mjd[:, None]
        mag = np.empty(mjd.shape)
        for b in np.unique(band):
            m_b = band == b
            f_s = float(_band_value(fs, b, "source_fraction"))
            m0 = float(_band_value(base, b, "baseline"))
            tb = t[m_b]
            amp = np.ones(tb.shape)
            inside = np.ones(tb.shape, bool) if window is None else (tb >= window[0]) & (tb <= window[1])
            if inside.any():
                kw = {}
                if gam is not None:
                    kw.update(gamma=float(_band_value(gam, b, "gamma")))
                if qf is not None:
                    kw.update(source_flux_ratio=float(_band_value(qf, b, "source_flux_ratio")))
                amp[inside] = np.asarray(model.get_magnification(_model_time(tb[inside]), **kw), np.float64)
            flux = (f_s * amp + (1.0 - f_s)).mean(axis=1)
            mag[m_b] = m0 - 2.5 * np.log10(flux)
        return mag

    f.model = model  # type: ignore[attr-defined]
    return f
