"""Image motion within one exposure: chromatic refraction, tracking drift against refraction, and mount jitter.

The array tracks by rotating rigidly about the true celestial pole at one rate ``omega`` (coverage_exact).  A star's
apparent position is its true position raised by refraction, which changes as the star rises or sets, so in the
array frame it drifts at a rate that depends on where it is on the sky.  No single rate cancels that drift
everywhere (an array cannot use a pointing model to trade one part of the sky against another), but the rate that
minimises the mean squared drift over the array's footprint is not sidereal; :func:`optimal_tracking_rate` finds
it.  The residual drift of each tile at that rate keeps its pattern on the sky.

Three terms blur one exposure, each a 2-D distribution of image offsets on the sky:

* chromatic refraction along the vertical: the photon-weighted spread of R(lambda) = (n(lambda) - 1) tan z
  through the band, for a source SED (default a 5772 K blackbody, a solar-type star);
* drift: a uniform line of length |v| t_exp along the residual drift velocity v;
* jitter: a Gaussian of RMS ``jitter_rms_arcsec`` per axis, on both axes or along the tracking (RA) axis only.

Each of the eight subarrays is its own mount and platform, with its own errors (:class:`MountErrors`), drawn once
from ``mount_seed`` and held for the survey:

* polar alignment: the mount turns about an axis tilted from the pole by up to ``polar_align_max_arcsec``
  (uniform over that disk), which adds +omega (eps x r) to the drift of every position r it tracks (the sign
  convention of eps; its direction is drawn uniformly);
* platform flexure: as the mount turns through a track, each telescope's pointing moves along RA by
  F u over the track, with u its east-west position on its own platform (-1 west edge to +1 east edge, from the
  layout's x_ft) and F the mount's edge amplitude, uniform within +/- ``flexure_edge_arcsec``.

The ``optimal`` tracking rate is fitted per mount, to that mount's OTA centres with its own errors.

The covariances of the three terms add.  :meth:`ImageMotion.sigmas` returns the major and minor axes (arcsec RMS) of
the sum, which the per-OTA sharpness tables are tabulated over (psf_assignment), averaged over the kernel's
orientation on the sensor: the build errors of each unit point in random directions, so the orientation of the blur
relative to the PSF's asymmetries is marginalised, while its size follows the sky position.  Each term is replaced by
a Gaussian of the same covariance, which is accurate while the blur is small next to the seeing-convolved PSF.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from . import get_logger
from .config import ConfigException

log = get_logger(__name__)

ARCSEC_PER_RAD = 206264.80624709636
SIDEREAL_DEG_PER_S = 360.98564736629 / 86400.0
PRESSURE_MB = 790.0  # McDonald, as coverage_exact.refraction_deg
TEMP_C = 10.0  # median night


def refractivity(lam_nm, pressure_mb: float = PRESSURE_MB, temp_c: float = TEMP_C) -> np.ndarray:
    """Return n - 1 of dry air (Edlen 1966 dispersion) scaled to pressure and temperature."""
    s2 = (1e3 / np.asarray(lam_nm, np.float64)) ** 2  # (1/um)^2
    n1 = (8342.13 + 2406030.0 / (130.0 - s2) + 15997.0 / (38.9 - s2)) * 1e-8
    return n1 * (pressure_mb / 1013.25) * (288.15 / (273.15 + temp_c))


def sed_flambda(spec: str, lam_nm) -> np.ndarray:
    """F_lambda of a source SED on ``lam_nm``.

    ``blackbody:T`` (T in K), ``flat_fnu``, ``flat_flambda``, or a path to a two-column text file (wavelength nm,
    F_lambda), interpolated and zero outside its range.
    """
    lam = np.asarray(lam_nm, np.float64)
    s = str(spec).strip()
    if s.startswith("blackbody:"):
        T = float(s.split(":", 1)[1])
        x = 1.4387768775e7 / (lam * T)  # hc / (lambda k T), lambda in nm
        return lam**-5 / np.expm1(x)
    if s == "flat_fnu":
        return lam**-2
    if s == "flat_flambda":
        return np.ones_like(lam)
    try:
        d = np.loadtxt(s, delimiter=None if not s.endswith(".csv") else ",", comments="#", ndmin=2)
    except (OSError, ValueError) as e:
        raise ConfigException(f"dcr_sed {spec!r}: not blackbody:T, flat_fnu, flat_flambda or a readable file") from e
    o = np.argsort(d[:, 0])
    return np.interp(lam, d[o, 0], d[o, 1], left=0.0, right=0.0)


def dcr_coefficients(bands, sed: str, pressure_mb: float = PRESSURE_MB, temp_c: float = TEMP_C) -> dict[str, float]:
    """RMS chromatic refraction per unit tan z (arcsec) of each band for a source SED.

    Photon-weighted over filter x optics transmission curve x QE x atmosphere (airmass 1) x F_lambda lambda.
    """
    from .throughput import SystemThroughput

    tp = SystemThroughput()
    lam = np.asarray(getattr(tp.wav, "value", tp.wav), np.float64)
    base = (
        sed_flambda(sed, lam)
        * lam
        * np.asarray(tp.optics_wav, float)
        * np.asarray(tp.qe_wav, float)
        * np.asarray(tp.filt_wav["atmosphere"], float)
    )
    r = refractivity(lam, pressure_mb, temp_c) * ARCSEC_PER_RAD
    out = {}
    for b in bands:
        w = base * np.asarray(tp.filt_wav[b], float)
        w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
        if w.sum() <= 0:
            raise ConfigException(f"dcr_sed {sed!r} has no photons in band {b}")
        m = np.average(r, weights=w)
        out[str(b)] = float(np.sqrt(np.average((r - m) ** 2, weights=w)))
    return out


def _altaz_to_hadec(alt_deg, az_deg, lat_deg):
    a, z, p = np.radians(alt_deg), np.radians(az_deg), np.radians(lat_deg)
    sd = np.sin(p) * np.sin(a) + np.cos(p) * np.cos(a) * np.cos(z)
    dec = np.arcsin(np.clip(sd, -1.0, 1.0))
    ha = np.arctan2(-np.cos(a) * np.sin(z), np.sin(a) * np.cos(p) - np.cos(a) * np.sin(p) * np.cos(z))
    return np.degrees(ha), np.degrees(dec)


def _apparent_hadec(ha_deg, dec_deg, lat_deg, pressure_mb, temp_c):
    from .coverage_exact import _hadec_to_altaz, refraction_deg

    alt, az = _hadec_to_altaz(np.asarray(ha_deg, float), np.asarray(dec_deg, float), lat_deg, np)
    return _altaz_to_hadec(alt + refraction_deg(alt, pressure_mb, temp_c), az, lat_deg)


def _wrap(d):
    return (np.asarray(d) + 180.0) % 360.0 - 180.0


def drift_field(alt_deg, az_deg, lat_deg, pressure_mb=PRESSURE_MB, temp_c=TEMP_C, dt_s: float = 30.0):
    """Return the apparent hour-angle (deg/s) and dec (arcsec/s) rates of true (alt, az) positions.

    Also returns cos dec and the unit vertical in the local (HA cos dec, dec) frame.

    The true position moves at the sidereal rate in hour angle; refraction is applied at t +/- dt_s.
    """
    ha, dec = _altaz_to_hadec(alt_deg, az_deg, lat_deg)
    dh = SIDEREAL_DEG_PER_S * dt_s
    h1, d1 = _apparent_hadec(ha - dh, dec, lat_deg, pressure_mb, temp_c)
    h2, d2 = _apparent_hadec(ha + dh, dec, lat_deg, pressure_mb, temp_c)
    rate_ha = _wrap(h2 - h1) / (2 * dt_s)
    rate_dec = (d2 - d1) * 3600.0 / (2 * dt_s)
    ha0, dec0 = _apparent_hadec(ha, dec, lat_deg, pressure_mb, temp_c)
    cosd = np.cos(np.radians(dec0))
    # the vertical: the apparent position's shift for a small rise in altitude
    from .coverage_exact import _hadec_to_altaz

    alt0, az0 = _hadec_to_altaz(ha0, dec0, lat_deg, np)
    hu, du = _altaz_to_hadec(alt0 + 1e-3, az0, lat_deg)
    up = np.stack([_wrap(hu - ha0) * cosd, du - dec0], axis=-1)
    up /= np.linalg.norm(up, axis=-1, keepdims=True)
    return rate_ha, rate_dec, cosd, up


def residual_velocity(rate_ha, rate_dec, cosd, omega_deg_per_s) -> np.ndarray:
    """Drift (arcsec/s) in the (HA cos dec, dec) frame of positions tracked at ``omega``."""
    return np.stack([(rate_ha - omega_deg_per_s) * 3600.0 * cosd, rate_dec], axis=-1)


def _polar_terms(alt_deg, az_deg, lat_deg, eps_xy):
    """Return -(eps x r) on (HA, dec), arcsec/s per deg/s of mount rate, for an axis tilt ``eps_xy`` (rad, per point).

    In the hour-angle frame (z the pole, x the meridian).  :func:`_mount_velocity` adds this to the mount-rate
    term B, so the drift A - omega B gains +omega (eps x r): ``eps_xy`` is the tilt under that sign convention
    (its direction is drawn uniformly, so the convention does not change the statistics).
    """
    ha, dec = _altaz_to_hadec(alt_deg, az_deg, lat_deg)
    h, d = np.radians(ha), np.radians(dec)
    r = np.stack([np.cos(d) * np.cos(h), np.cos(d) * np.sin(h), np.sin(d)], axis=-1)
    e = np.zeros_like(r)
    e[..., :2] = eps_xy
    w = np.cross(e, r)
    e_h = np.stack([-np.sin(h), np.cos(h), np.zeros_like(h)], axis=-1)
    e_d = np.stack([-np.sin(d) * np.cos(h), -np.sin(d) * np.sin(h), np.cos(d)], axis=-1)
    return -3600.0 * np.stack([np.sum(w * e_h, axis=-1), np.sum(w * e_d, axis=-1)], axis=-1)


@dataclasses.dataclass
class MountErrors:
    """Per-mount polar-axis tilt and platform flexure, and each OTA's mount and east-west platform position."""

    eps_xy: np.ndarray  # (n_mount, 2) axis tilt from the pole, radians, in the hour-angle frame
    flex_edge_arcsec: np.ndarray  # (n_mount,) pointing change along RA over one track at the east edge
    track_s: float
    ota_mount: np.ndarray  # (n_ota,) mount index of each layout row
    ota_u: np.ndarray  # (n_ota,) east-west platform position, -1..1

    @classmethod
    def draw(cls, layout, polar_max_arcsec, flex_max_arcsec, track_s, seed, layout_name=None) -> "MountErrors":
        """Draw each subarray's errors; u from the layout CSV's x_ft (east), scaled to each platform's half-width."""
        from .ring_layout import LAYOUTS, _LAYOUT_DIR

        mounts = np.unique(layout.subarray)
        idx = np.searchsorted(mounts, layout.subarray)
        rng = np.random.default_rng(seed)
        rad = np.radians(float(polar_max_arcsec) / 3600.0) * np.sqrt(rng.uniform(size=len(mounts)))
        phi = rng.uniform(0.0, 2 * np.pi, size=len(mounts))
        eps = np.stack([rad * np.cos(phi), rad * np.sin(phi)], axis=-1)
        flex = rng.uniform(-1.0, 1.0, size=len(mounts)) * float(flex_max_arcsec)
        name = layout_name or layout.name
        spec = LAYOUTS.get(name)
        src = _LAYOUT_DIR.joinpath(spec.filename) if spec is not None else name
        tab = np.genfromtxt(
            [ln for ln in open(src) if ln.strip() and not ln.startswith("#")], delimiter=",", names=True
        )
        x_of = dict(zip(tab["tel_id"].astype(int), tab["x_ft"].astype(float)))
        x = np.array([x_of[int(t)] for t in layout.tel_id])
        half = np.array([np.abs(x[idx == k]).max() for k in range(len(mounts))])
        return cls(eps, flex, float(track_s), idx, x / half[idx])

    def flex_rate(self, ota) -> np.ndarray:
        """Image drift along HA (arcsec/s) from each OTA's platform flexure."""
        return -self.flex_edge_arcsec[self.ota_mount[ota]] * self.ota_u[ota] / self.track_s

    def manifest(self) -> dict:
        """Per-mount polar tilt and flexure draws, for the run manifest."""
        return dict(
            polar_tilt_arcsec=(np.degrees(np.linalg.norm(self.eps_xy, axis=-1)) * 3600).round(3).tolist(),
            polar_tilt_pa_deg=np.degrees(np.arctan2(self.eps_xy[:, 1], self.eps_xy[:, 0])).round(2).tolist(),
            flexure_edge_arcsec_per_track=self.flex_edge_arcsec.round(3).tolist(),
            track_s=self.track_s,
        )


def _mount_velocity(alt_deg, az_deg, lat_deg, ota, errors, pressure_mb, temp_c):
    """Return (A, B): the drift is A - omega B (arcsec/s; omega in deg/s) at each position seen by OTA ``ota``."""
    rh, rd, cd, up = drift_field(alt_deg, az_deg, lat_deg, pressure_mb, temp_c)
    m = errors.ota_mount[ota]
    A = np.stack([rh * 3600.0 * cd + errors.flex_rate(ota), rd], axis=-1)
    B = np.stack([3600.0 * cd, np.zeros_like(cd)], axis=-1) + _polar_terms(alt_deg, az_deg, lat_deg, errors.eps_xy[m])
    return A, B, up


def optimal_tracking_rate(alt_deg, az_deg, lat_deg, pressure_mb=PRESSURE_MB, temp_c=TEMP_C) -> float:
    """Tracking rate (deg/s) minimising the mean squared drift over the footprint sample (alt, az), equal weights.

    Only the hour-angle drift depends on the rate, linearly, so the minimum is the cos^2 dec-weighted mean rate.
    """
    rate_ha, _, cosd, _ = drift_field(alt_deg, az_deg, lat_deg, pressure_mb, temp_c)
    w = cosd**2
    return float(np.sum(rate_ha * w) / np.sum(w))


@dataclasses.dataclass
class ImageMotion:
    """Per-exposure blur model for one site and tracking rate."""

    lat_deg: float
    omega_deg_per_s: float
    jitter_rms_arcsec: float
    jitter_axes: str  # "both" or "ra"
    dcr_k: dict  # band -> RMS chromatic refraction per unit tan z (arcsec)
    sed: str
    pressure_mb: float = PRESSURE_MB
    temp_c: float = TEMP_C
    mounts: MountErrors | None = None  # None: one ideal mount at omega_deg_per_s
    mount_omega: np.ndarray | None = None  # (n_mount,) tracking rate of each mount, deg/s

    @classmethod
    def from_config(cls, cfg, layout) -> "ImageMotion":
        """Build the configured model; ``tracking_rate`` "optimal" is fitted to the layout's OTA centres."""
        tel = cfg.telescope
        lat = float(cfg.observatory.latitude)
        if tel.jitter_axes not in ("both", "ra"):
            raise ConfigException(f"jitter_axes must be 'both' or 'ra', got {tel.jitter_axes!r}.")
        track_min = cfg.survey.ratchet_len - cfg.survey.reset_min
        errors = MountErrors.draw(
            layout,
            tel.polar_align_max_arcsec,
            tel.flexure_edge_arcsec,
            track_min * 60.0,
            tel.mount_seed,
            cfg.packing_strategy.layout_file,
        )
        ota = np.arange(len(layout.tel_id))
        if str(tel.tracking_rate) == "optimal":
            omega = optimal_tracking_rate(layout.alt_deg, layout.az_deg, lat)
            A, B, _ = _mount_velocity(layout.alt_deg, layout.az_deg, lat, ota, errors, PRESSURE_MB, TEMP_C)
            m_of = errors.ota_mount
            n = len(errors.flex_edge_arcsec)
            num = np.bincount(m_of, np.sum(A * B, axis=-1), n)
            den = np.bincount(m_of, np.sum(B * B, axis=-1), n)
            mount_omega = num / den
        else:
            omega = (
                SIDEREAL_DEG_PER_S
                if str(tel.tracking_rate) == "sidereal"
                else float(tel.tracking_rate) * SIDEREAL_DEG_PER_S
            )
            mount_omega = np.full(len(errors.flex_edge_arcsec), omega)
        bands = sorted(set(str(b) for b in layout.band))
        m = cls(
            lat,
            omega,
            float(tel.jitter_rms_arcsec),
            tel.jitter_axes,
            dcr_coefficients(bands, tel.dcr_sed),
            str(tel.dcr_sed),
            mounts=errors,
            mount_omega=mount_omega,
        )
        log.info(m.describe(layout, cfg.survey.base_cadence_s, track_min))
        return m

    def velocity(self, alt_deg, az_deg, ota=None):
        """Residual drift (arcsec/s, (HA cos dec, dec)) and the unit vertical at positions seen by OTA ``ota``."""
        alt = np.asarray(alt_deg, np.float64)
        if self.mounts is None or ota is None:
            rh, rd, cd, up = drift_field(alt, az_deg, self.lat_deg, self.pressure_mb, self.temp_c)
            return residual_velocity(rh, rd, cd, self.omega_deg_per_s), up
        ota = np.asarray(ota, int)
        A, B, up = _mount_velocity(alt, az_deg, self.lat_deg, ota, self.mounts, self.pressure_mb, self.temp_c)
        return A - self.mount_omega[self.mounts.ota_mount[ota]][:, None] * B, up

    def describe(self, layout, exptime_s: float, track_min: float) -> str:
        """One line: the rate, and the footprint's drift per exposure and per track at that rate and at sidereal."""
        rh, rd, cd, _ = drift_field(layout.alt_deg, layout.az_deg, self.lat_deg, self.pressure_mb, self.temp_c)
        out = []
        ota = np.arange(len(layout.tel_id))
        vel = {"sidereal": residual_velocity(rh, rd, cd, SIDEREAL_DEG_PER_S)}
        vel["tracked"] = self.velocity(layout.alt_deg, layout.az_deg, ota)[0]
        for name in ("tracked", "sidereal"):
            v = np.linalg.norm(vel[name], axis=-1)
            out.append(
                f'{name}: median drift {np.median(v) * exptime_s:.3f}"/exposure, '
                f'{np.median(v) * track_min * 60:.2f}"/track (p95 {np.percentile(v, 95) * track_min * 60:.2f}")'
            )
        k = ", ".join(f'{b} {v:.3f}"' for b, v in self.dcr_k.items())
        return (
            f"Image motion: rate {self.omega_deg_per_s / SIDEREAL_DEG_PER_S:.6f} x sidereal (ideal mount); "
            + (
                ""
                if self.mount_omega is None
                else "per mount "
                + " ".join(f"{w / SIDEREAL_DEG_PER_S:.6f}" for w in self.mount_omega)
                + f"; mounts {self.mounts.manifest()}; "
            )
            + "; ".join(out)
            + f'; DCR RMS per tan z ({self.sed}): {k}; jitter {self.jitter_rms_arcsec}" RMS per axis ({self.jitter_axes})'
        )

    def manifest(self) -> dict:
        """Model settings and mount draws, for the run manifest."""
        return dict(
            tracking_rate_deg_per_s=self.omega_deg_per_s,
            tracking_rate_over_sidereal=self.omega_deg_per_s / SIDEREAL_DEG_PER_S,
            jitter_rms_arcsec=self.jitter_rms_arcsec,
            jitter_axes=self.jitter_axes,
            dcr_sed=self.sed,
            dcr_rms_per_tanz_arcsec=self.dcr_k,
            pressure_mb=self.pressure_mb,
            temp_c=self.temp_c,
            mount_tracking_rate_over_sidereal=None
            if self.mount_omega is None
            else (self.mount_omega / SIDEREAL_DEG_PER_S).tolist(),
            mounts=None if self.mounts is None else self.mounts.manifest(),
        )

    def sigmas(self, band: str, alt_deg, az_deg, exptime_s: float, ota=None) -> tuple[np.ndarray, np.ndarray]:
        """Major and minor RMS (arcsec) of the summed blur at each true (alt, az) in one exposure of ``exptime_s``.

        ``ota`` (layout rows) selects each position's mount and platform position; None: one ideal mount.
        """
        alt = np.asarray(alt_deg, np.float64)
        vel, up = self.velocity(alt, az_deg, ota)
        v = vel * exptime_s  # line length, arcsec
        from .coverage_exact import refraction_deg

        z = np.radians(90.0 - (alt + refraction_deg(alt, self.pressure_mb, self.temp_c)))
        s_dcr = self.dcr_k[str(band)] * np.tan(np.clip(z, 0.0, np.radians(85.0)))
        S = (s_dcr**2)[:, None, None] * up[:, :, None] * up[:, None, :]
        S += v[:, :, None] * v[:, None, :] / 12.0
        j2 = self.jitter_rms_arcsec**2
        if self.jitter_axes == "both":
            S[:, 0, 0] += j2
            S[:, 1, 1] += j2
        else:
            S[:, 0, 0] += j2
        tr = S[:, 0, 0] + S[:, 1, 1]
        det = S[:, 0, 0] * S[:, 1, 1] - S[:, 0, 1] ** 2
        disc = np.sqrt(np.maximum(tr**2 / 4 - det, 0.0))
        return np.sqrt(np.maximum(tr / 2 + disc, 0.0)), np.sqrt(np.maximum(tr / 2 - disc, 0.0))
