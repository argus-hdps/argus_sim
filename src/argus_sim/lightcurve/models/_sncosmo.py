"""Register the Argus bandpasses with sncosmo and wrap sncosmo models as ``inject`` models."""

from __future__ import annotations

import numpy as np

BANDPASS_NAMES = {"beta": "argus::beta", "rho": "argus::rho"}

# sncosmo's bandflux slows down sharply past about a thousand epochs per call (a SALT2 model takes 0.4 s for 67,000
# epochs in chunks of 1000 and 44 s in one call), so the wrapper evaluates in chunks; the fluxes are identical.
BANDFLUX_CHUNK = 1000


def register_bandpasses(force: bool = False) -> dict:
    """Register the Argus filters with sncosmo as ``argus::beta`` and ``argus::rho``; return band -> name.

    ArgusSim defines AB magnitudes through the filter transmission alone: the optics and atmosphere are in the
    per-visit throughput and the detector QE is a band-mean scalar. The bandpasses are therefore the bare filter
    curves ArgusSim uses, trimmed to where they transmit more than 1e-3 of their peak, so sncosmo AB magnitudes
    through them are ArgusSim AB magnitudes. Bandpasses already registered are kept unless ``force``.
    """
    import sncosmo

    missing = []
    for name in BANDPASS_NAMES.values():
        try:
            sncosmo.get_bandpass(name)
        except Exception:
            missing.append(name)
    if not missing and not force:
        return dict(BANDPASS_NAMES)

    from argus_sim.throughput import SystemThroughput

    tp = SystemThroughput()
    wave_aa = np.asarray(tp.wav.to_value("AA"), np.float64)
    for b, name in BANDPASS_NAMES.items():
        trans = np.asarray(tp.filt_wav[b], np.float64)
        nz = np.flatnonzero(trans > 1e-3 * trans.max())
        s = slice(max(nz[0] - 1, 0), nz[-1] + 2)
        sncosmo.register(sncosmo.Bandpass(wave_aa[s], trans[s], name=name), force=True)
    return dict(BANDPASS_NAMES)


def from_sncosmo(model):
    """Return an ``inject`` model, ``f(mjd, band) -> AB mag``, for an sncosmo ``Model``.

    The model's time axis is the survey's MJD (set ``t0`` in MJD). Outside the model's time range, and where its
    flux is not positive, the source has no flux (magnitude ``inf``). Any model with an sncosmo source works,
    including redback models made with ``output_format="sncosmo_source"``. Registers the Argus bandpasses on first
    use (``register_bandpasses``).
    """
    names = register_bandpasses()

    def f(mjd, band):
        mjd = np.asarray(mjd, np.float64)
        band = np.asarray(band).astype(str)
        if band.shape != mjd.shape:
            band = np.broadcast_to(band, mjd.shape)
        out = np.full(mjd.shape, np.inf)
        inside = (mjd > model.mintime()) & (mjd < model.maxtime())
        for b in np.unique(band):
            if b not in names:
                raise KeyError(f"No Argus bandpass for band {b!r}; the bands are {sorted(names)}.")
            m = inside & (band == b)
            if m.any():
                t = mjd[m]
                flux = np.concatenate(  # zp 0 AB: mag = -2.5 log10(flux)
                    [
                        np.atleast_1d(model.bandflux(names[b], t[k : k + BANDFLUX_CHUNK], zp=0.0, zpsys="ab"))
                        for k in range(0, t.size, BANDFLUX_CHUNK)
                    ]
                )
                with np.errstate(divide="ignore", invalid="ignore"):
                    out[m] = np.where(flux > 0, -2.5 * np.log10(flux), np.inf)
        return out

    f.model = model  # type: ignore[attr-defined]
    return f
