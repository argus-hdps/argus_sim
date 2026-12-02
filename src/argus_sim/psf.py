"""Point spread function models for Argus telescopes."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import astropy.units as u
import numpy as np
from astropy.io import fits
from numba import jit
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve

from . import get_logger

# Kolmogorov long-exposure PSF shape parameter
# (Trujillo et al. 2001, MNRAS 328, 977)
MOFFAT_BETA_KOLMOGOROV = 4.765

if TYPE_CHECKING:
    from .config import Config


@jit(nopython=True)
def gaus2d(x: float, y: float, mx: float, my: float, sx: float, sy: float) -> float:
    """Normalised 2-D Gaussian with means (mx, my) and per-axis sigmas (sx, sy), evaluated at (x, y)."""
    return (
        1.0 / (2.0 * np.pi * sx * sy) * np.exp(-((x - mx) ** 2.0 / (2.0 * sx**2.0) + (y - my) ** 2.0 / (2.0 * sy**2.0)))
    )


def _moffat_kernel_2d(fwhm_px: float, beta: float = MOFFAT_BETA_KOLMOGOROV) -> np.ndarray:
    """Return a normalized 2D Moffat kernel for atmospheric seeing."""
    if fwhm_px < 0.01:
        return np.array([[1.0]])
    alpha = (fwhm_px / 2.0) / math.sqrt(2.0 ** (1.0 / beta) - 1.0)
    half = int(math.ceil(6 * alpha)) + 1
    size = 2 * half + 1
    yy, xx = np.mgrid[:size, :size]
    r2 = (xx - half) ** 2 + (yy - half) ** 2
    kernel = (1.0 + r2 / alpha**2) ** (-beta)
    kernel /= kernel.sum()
    return kernel


class GaussianPSF:
    """A class to generate and manipulate Gaussian PSFs.

    Methods
    -------
    with_seeing(seeing, mx=0, my=0, return_fwhm=True)
        Returns downscaled PSF at pixel scale.
    drifted_psf(seeing, rate, angle, exptime, tstep_streak)
        Generate a PSF that accounts for drift during the exposure time.

    """

    def __init__(
        self,
        stamp_size: Optional[int] = 28,  # arcseconds
        stamp_resolution: Optional[float] = 0.1,  # arcseconds
        plate_scale: Optional[float] = 1.007,  # arcseconds/pixel
        pixel_size: Optional[float] = 3.76,  # microns
        rms_spot_size: Optional[float] = 3.2,  # microns
        base_psf: Optional[str] = "gauss",
    ) -> None:
        """Initialize the GaussianPSF object.

        Parameters
        ----------
        stamp_size : Optional[int], optional
            Stamp width in arcsec (callers pass survey.stamp_size, in pixels; the two agree only at ~1"/px).
            Default 28.
        stamp_resolution : Optional[float], optional
            Target subsample size in arcsec, rounded so a whole number of subsamples fits one detector pixel.
            Default 0.1.
        plate_scale : Optional[float], optional
            The plate scale in arcseconds per pixel. Default is 1.007.
        pixel_size : Optional[float], optional
            The size of the pixels in microns. Default is 3.76.
        rms_spot_size : Optional[float], optional
            Per-axis Gaussian sigma of the optics in microns (a radial RMS spot size is sqrt(2) larger).
            Default 3.2.
        base_psf : Optional[str], optional
            The base PSF type. Default is "gauss".

        """
        self.log = get_logger(__name__)
        self.stamp_size = stamp_size
        self.stamp_resolution = stamp_resolution
        self.plate_scale = plate_scale
        self.pixel_size = pixel_size
        self.rms_spot_size = rms_spot_size

        # A whole number of subpixels per detector pixel, so the stamp bins exactly to plate_scale pixels with the
        # star where it was put; stamp_resolution is rounded to the nearest such subpixel.
        self._n_pix = max(1, int(round(stamp_size / plate_scale)))
        self._k = max(1, int(round(plate_scale / stamp_resolution)))
        self._sub = plate_scale / self._k
        n = self._n_pix * self._k
        x = (np.arange(n) - (n - 1) / 2) * self._sub

        self.x, self.y = np.meshgrid(x, x)

    def with_seeing(
        self, seeing: float, mx: float = 0, my: float = 0, return_fwhm: bool = True, **kwargs
    ) -> np.ndarray:
        """Return downscaled PSF in pixel space.

        Parameters
        ----------
        seeing : float
            Atmospheric seeing FWHM in arcsec (0 for none).
        mx : float, optional
            Centre offset in x, arcsec. Default 0.
        my : float, optional
            Centre offset in y, arcsec. Default 0.
        return_fwhm : bool, optional
            If True, also return the delivered half-flux diameter (arcsec). Default True.
        **kwargs
            Accepts ``band``, ``rng`` and ``return_optical_hfd`` for interface compatibility with
            DeliveredPSF.  ``band`` and ``rng`` are ignored; ``return_optical_hfd`` also returns the
            optical half-flux diameter.

        Returns
        -------
        np.ndarray
            The downscaled PSF.
        float, optional
            The half-flux diameter in arcsec, if return_fwhm is True.

        """
        return_optical_hfd = kwargs.get("return_optical_hfd", False)

        optical_stddev = self.plate_scale * (self.rms_spot_size / self.pixel_size)
        psf = gaus2d(self.x, self.y, mx=mx, my=my, sx=optical_stddev, sy=optical_stddev)

        if seeing > 0:
            fwhm_seeing_px = seeing / self._sub
            kernel = _moffat_kernel_2d(fwhm_seeing_px)
            psf = fftconvolve(psf, kernel, mode="same")
            psf = np.maximum(psf, 0.0)

        real_scale = self.plate_scale
        k, m = self._k, self._n_pix
        psf = psf.reshape(m, k, m, k).sum(3).sum(1)
        psf /= psf.sum()
        if return_fwhm:
            delivered_hfd = _half_flux_diameter(psf, real_scale)
            optical_hfd = optical_stddev * 2.355
            if return_optical_hfd:
                return psf, delivered_hfd, optical_hfd
            return psf, delivered_hfd
        return psf

    def drifted_psf(
        self,
        seeing: float,
        rate: u.Quantity[u.arcsec / u.second],
        angle: u.Quantity[u.deg],
        exptime: u.Quantity[u.second],
        tstep_streak: u.Quantity[u.second],
    ) -> np.ndarray:
        """Generate a PSF that accounts for drift during the exposure time.

        Parameters
        ----------
        seeing : float
            Atmospheric seeing FWHM, arcsec.
        rate : u.Quantity[u.arcsec / u.second]
            The drift rate in arcseconds per second.
        angle : u.Quantity[u.deg]
            The drift angle in degrees.
        exptime : u.Quantity[u.second]
            The exposure time in seconds.
        tstep_streak : u.Quantity[u.second]
            The time step for the streak in seconds.

        Returns
        -------
        np.ndarray
            The drifted PSF.

        """
        timesteps = np.arange(0, exptime.to(u.second).value, tstep_streak.to(u.second).value) * u.second
        distance = rate * timesteps
        y = np.sin(angle.to("radian")) * distance
        x = np.cos(angle.to("radian")) * distance
        if (np.abs(x).max() > self.stamp_size * u.arcsecond / 2) or (
            np.abs(y).max() > self.stamp_size * u.arcsecond / 2
        ):
            self.log.warning("Streak too long for stamp size.")

        self.log.debug(f"Streaked length: {np.sqrt((y[-1] - y[0]) ** 2 + (x[-1] - x[0]) ** 2)}")
        self.log.debug(f"Integrating streak over {len(timesteps)} timesteps")
        base_psf = self.with_seeing(seeing, return_fwhm=False)
        streaked_psf = np.zeros((base_psf.shape[0], base_psf.shape[1], len(timesteps)))
        streaked_psf[:, :, 0] = base_psf
        for i in range(1, len(timesteps)):
            streaked_psf[:, :, i] = self.with_seeing(seeing, mx=x[i], my=y[i], return_fwhm=False)
        psf = streaked_psf.sum(axis=-1)
        psf /= psf.sum()
        return psf


def _line_kernel(length_px: float, angle_deg: float) -> np.ndarray:
    """Create a normalized uniform line kernel.

    Parameters
    ----------
    length_px : float
        Trail length in pixels.
    angle_deg : float
        Position angle in degrees, measured counterclockwise from the
        x-axis (column direction).

    Returns
    -------
    np.ndarray
        Normalized 2D kernel with flux distributed uniformly along the line.

    """
    if length_px < 0.1:
        return np.array([[1.0]])

    half = int(math.ceil(length_px / 2)) + 1
    size = 2 * half + 1
    kernel = np.zeros((size, size))

    n_samples = max(int(math.ceil(length_px * 10)), 50)
    t = np.linspace(-length_px / 2, length_px / 2, n_samples)
    angle_rad = math.radians(angle_deg)
    dx = t * math.cos(angle_rad)
    dy = t * math.sin(angle_rad)

    for x, y in zip(dx, dy):
        ix = x + half
        iy = y + half
        x0 = int(math.floor(ix))
        y0 = int(math.floor(iy))
        fx = ix - x0
        fy = iy - y0
        if 0 <= x0 < size - 1 and 0 <= y0 < size - 1:
            kernel[y0, x0] += (1 - fx) * (1 - fy)
            kernel[y0, x0 + 1] += fx * (1 - fy)
            kernel[y0 + 1, x0] += (1 - fx) * fy
            kernel[y0 + 1, x0 + 1] += fx * fy

    kernel /= kernel.sum()
    return kernel


def elongate_psf(
    psf: np.ndarray,
    elongation_arcsec: float,
    angle_deg: float,
    plate_scale: float,
) -> np.ndarray:
    """Convolve a PSF stamp with a uniform line kernel.

    Models the PSF elongation from tracking drift (e.g. differential
    atmospheric refraction across a monolithic tracking mount).  The
    trail is a uniform line of the specified length at the given
    position angle, convolved into the existing PSF stamp.

    Parameters
    ----------
    psf : np.ndarray
        Normalized 2D PSF stamp (pixel scale).
    elongation_arcsec : float
        Total trail length in arcseconds.
    angle_deg : float
        Position angle of the trail in degrees, measured
        counterclockwise from the x-axis (column direction).
    plate_scale : float
        Arcseconds per pixel.

    Returns
    -------
    np.ndarray
        Elongated PSF stamp, same shape as input, normalized to sum=1.

    """
    length_px = elongation_arcsec / plate_scale
    if length_px < 0.1:
        return psf

    kernel = _line_kernel(length_px, angle_deg)
    convolved = fftconvolve(psf, kernel, mode="same")
    convolved /= convolved.sum()
    return convolved


def _half_flux_diameter(psf: np.ndarray, spacing: float) -> float:
    """Compute the half-flux diameter of a 2D PSF array.

    Parameters
    ----------
    psf : np.ndarray
        Normalized 2D PSF.
    spacing : float
        Pixel spacing in physical units (e.g. microns). The returned HFD
        is in the same units.

    Returns
    -------
    float
        Diameter encircling half the total flux, about the flux centroid (as a barycentre-based bench or
        pipeline measurement centres it; the peak pixel sits off the centroid of an aberrated image).

    """
    yy, xx = np.mgrid[: psf.shape[0], : psf.shape[1]]
    total = psf.sum()
    cy, cx = (psf * yy).sum() / total, (psf * xx).sum() / total
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) * spacing

    r_flat = r.ravel()
    flux_flat = psf.ravel()
    half_px = 0.5 * spacing
    r_eval = np.linspace(0, r_flat.max(), 200)
    ee = np.array([np.sum(flux_flat * np.clip((rt - r_flat + half_px) / spacing, 0, 1)) for rt in r_eval])
    r_half = np.interp(0.5 * total, ee, r_eval)
    return 2.0 * float(r_half)


def _match_ee50(
    psf: np.ndarray,
    spacing: float,
    target_hfd: float,
    tol: float = 0.01,
    max_iter: int = 20,
) -> np.ndarray:
    """Convolve *psf* with a Gaussian kernel sized to hit a target HFD.

    The naive closed-form kernel (assuming Gaussian HFD scaling) undersizes
    the kernel for non-Gaussian PSFs such as a diffraction pattern
    with side lobes.  Bisects on the kernel sigma until the measured
    half-flux diameter matches ``target_hfd`` within fractional tolerance
    ``tol``.

    Parameters
    ----------
    psf : np.ndarray
        Input PSF (normalized, fine-sampled).
    spacing : float
        Pixel spacing in physical units (microns).
    target_hfd : float
        Desired half-flux diameter in the same units as *spacing*.
    tol : float
        Fractional convergence tolerance on HFD.
    max_iter : int
        Maximum bisection iterations.

    Returns
    -------
    np.ndarray
        Convolved PSF with HFD matching ``target_hfd``.

    """
    base_hfd = _half_flux_diameter(psf, spacing)
    if target_hfd <= base_hfd:
        return psf

    # Gaussian initial guess: sigma = D * sqrt(mult² - 1) / 2.355
    mult = target_hfd / base_hfd
    sigma_guess = base_hfd * math.sqrt(mult**2 - 1) / 2.355 / spacing

    # Bracket: start from a small positive value to avoid zero,
    # and use 4× the guess as upper bound for non-Gaussian PSFs.
    lo, hi = sigma_guess * 0.1, sigma_guess * 4.0

    for _ in range(max_iter):
        mid = (lo + hi) / 2.0
        convolved = gaussian_filter(psf, sigma=mid)
        measured = _half_flux_diameter(convolved, spacing)
        if abs(measured - target_hfd) / target_hfd < tol:
            return convolved
        if measured < target_hfd:
            lo = mid
        else:
            hi = mid

    return gaussian_filter(psf, sigma=(lo + hi) / 2.0)


def load_ee50_profile(path: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Read an EE50 profile CSV with columns ``band, theta_deg, target_um``.

    ``band`` is a survey band name (``beta``, ``rho``).  ``target_um`` is the optics-only EE50 diameter in microns
    wanted at field angle ``theta_deg``.  Rows are sorted by field angle per band; ``DeliveredPSF.with_seeing``
    interpolates linearly in angle.
    """
    import csv

    rows: dict[str, list[tuple[float, float]]] = {}
    with open(path) as f:
        for rec in csv.DictReader(f):
            rows.setdefault(rec["band"], []).append((float(rec["theta_deg"]), float(rec["target_um"])))
    out = {}
    for band, pts in rows.items():
        pts.sort()
        out[band] = (np.array([p[0] for p in pts]), np.array([p[1] for p in pts]))
    return out


class DeliveredPSF:
    """Field-dependent PSF of the delivered telescope optics, tabulated at a set of field angles.

    Loads a FITS binary table of optics-only PSF images (no atmosphere), one per band and field angle, sampled
    ``OVERSAMP`` times finer than the detector pixel.  Each call convolves atmospheric seeing, bins to detector
    pixels at a chosen sub-pixel phase and cuts a stamp.

    The file has one binary-table extension with columns ``BAND`` (the survey band, ``beta`` or ``rho``), ``THETA``
    (field angle from the optical axis, degrees) and ``PSF`` (the ``NPIX x NPIX`` image, flattened), and header
    keywords ``OVERSAMP`` and ``NPIX``.  Optional columns ``X_MM`` and ``Y_MM`` give each row's sensor position
    (mm from the sensor centre along its long and short axes); per-OTA tables use them for a 2-D lookup
    (:mod:`argus_sim.psf_assignment`).

    Parameters
    ----------
    fits_path : str or Path
        Path to the PSF FITS file.
    plate_scale : float
        Arcseconds per pixel.
    pixel_size : float
        Detector pixel size in microns.
    n_pixels_x : int
        Detector long-axis pixel count.
    n_pixels_y : int
        Detector short-axis pixel count.
    stamp_size : int
        Output stamp size in pixels.
    ee50_profile : dict, optional
        Optics-only EE50 target per band: ``{band: (theta_deg, target_um)}``, see :func:`load_ee50_profile`.
        Where the target exceeds the tabulated PSF's EE50 diameter the PSF is broadened with a Gaussian to meet it;
        a smaller target leaves the PSF unchanged.
    randomize_pixel_phase : bool
        Whether to apply random subpixel phase shift during downsampling.

    """

    def __init__(
        self,
        fits_path: str | Path,
        plate_scale: float,
        pixel_size: float,
        n_pixels_x: int = 11648,
        n_pixels_y: int = 8742,
        stamp_size: int = 28,
        ee50_profile: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
        randomize_pixel_phase: bool = False,
    ) -> None:
        """Load the PSF table and build a per-band field angle index."""
        self.log = get_logger(__name__)
        self.plate_scale = plate_scale
        self.pixel_size = pixel_size
        self.n_pixels_x = n_pixels_x
        self.n_pixels_y = n_pixels_y
        self.stamp_size = stamp_size
        self.ee50_profile = ee50_profile
        self.randomize_pixel_phase = randomize_pixel_phase

        with fits.open(fits_path) as hdul:
            header = hdul[1].header
            table = hdul[1].data
            self._oversample = int(header["OVERSAMP"])
            npix = int(header["NPIX"])
            bands = np.array([b.strip() for b in table["BAND"]])
            field_angles = np.array(table["THETA"], dtype=np.float64)
            self._images = np.array(table["PSF"], dtype=np.float64).reshape(len(bands), npix, npix)
            names = table.columns.names
            xy = (
                np.stack([np.array(table["X_MM"], np.float64), np.array(table["Y_MM"], np.float64)], axis=1)
                if "X_MM" in names and "Y_MM" in names
                else None
            )
        self._images /= self._images.sum(axis=(1, 2), keepdims=True)
        self._spacing = pixel_size / self._oversample
        # A pixel phase drops up to OVERSAMP - 1 leading samples before binning; _bin_stamp checks each phase.
        if npix // self._oversample < stamp_size:
            raise ValueError(
                f"{fits_path}: a {npix}-sample PSF at OVERSAMP {self._oversample} bins to "
                f"{npix // self._oversample} pixels, smaller than stamp_size {stamp_size}"
            )

        self._band_index: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._band_xy: dict[str, np.ndarray | None] = {}
        for band_str in np.unique(bands):
            rows = np.where(bands == band_str)[0]
            order = np.argsort(field_angles[rows], kind="stable")
            self._band_index[band_str] = (field_angles[rows][order], rows[order])
            self._band_xy[band_str] = None if xy is None else xy[rows[order]]
        unknown = sorted(set(ee50_profile or {}) - set(self._band_index))
        if unknown:
            raise ValueError(f"EE50 profile bands {unknown} are not in the PSF file (bands {sorted(self._band_index)})")

    @property
    def bands(self) -> list[str]:
        """Bands in the file."""
        return sorted(self._band_index)

    def field_angles(self, band: str) -> np.ndarray:
        """Tabulated field angles (degrees, increasing) for ``band``."""
        return np.asarray(self._band_index[band][0], dtype=np.float64)

    def sensor_positions(self, band: str) -> np.ndarray | None:
        """``(n, 2)`` sensor positions (mm) of ``band``'s rows in :meth:`field_angles` order, or None without them."""
        return self._band_xy[band]

    def sharpness_grid(self, band: str, index: int, seeings, pixel_phases) -> np.ndarray:
        """Sharpness sum(stamp^2) of ``band``'s ``index``-th tabulated PSF at each seeing, averaged over the phases.

        The same stamps as :meth:`with_seeing` at that row's field angle, with the seeing convolution done once per
        seeing for all phases.
        """
        psf0 = self._optics(band, index)
        out = np.empty(len(seeings))
        for j, fwhm in enumerate(seeings):
            psf = self._with_seeing_kernel(psf0, float(fwhm))
            out[j] = np.mean([np.sum(self._bin_stamp(psf, self._phase_offsets(ph, None)) ** 2) for ph in pixel_phases])
        return out

    def sharpness_blur_grid(self, band: str, index: int, seeings, pixel_phases, sigmas, angles) -> np.ndarray:
        """Sharpness as :meth:`sharpness_grid`, also blurred by an elliptical Gaussian of RMS (major, minor).

        Returns (n_seeing, n_sigma, n_sigma), indexed [seeing, major, minor] over ``sigmas`` (arcsec, ascending,
        starting at 0) and symmetric in the last two.  An elongated blur is averaged over the major-axis
        ``angles`` (deg, on the sensor); a round one needs no average.  [:, 0, 0] is exactly :meth:`sharpness_grid`.
        The blur multiplies the seeing-convolved image's transform by the Gaussian's (a circular convolution; the
        stamp is many blur widths across).
        """
        sigmas = np.asarray(sigmas, np.float64)
        if sigmas[0] != 0:
            raise ValueError("sigmas must start at 0")
        to_px = (self.pixel_size / self.plate_scale) / self._spacing
        psf0 = self._optics(band, index)
        ny, nx = psf0.shape
        u = np.fft.rfftfreq(nx)[None, :]
        v = np.fft.fftfreq(ny)[:, None]
        offs = [self._phase_offsets(ph, None) for ph in pixel_phases]
        ns = len(sigmas)
        out = np.empty((len(seeings), ns, ns))

        def sharp(img):
            return np.mean([np.sum(self._bin_stamp(img, o) ** 2) for o in offs])

        for j, fwhm in enumerate(seeings):
            psf = self._with_seeing_kernel(psf0, float(fwhm))
            out[j, 0, 0] = sharp(psf)
            F = np.fft.rfft2(psf)
            for a in range(ns):
                for b in range(a + 1):
                    if a == 0:
                        continue
                    sM, sm = sigmas[a] * to_px, sigmas[b] * to_px
                    vals = []
                    for ang in angles if a != b else (0.0,):
                        t = np.radians(ang)
                        ct, st = np.cos(t), np.sin(t)
                        sxx = sM**2 * ct**2 + sm**2 * st**2
                        syy = sM**2 * st**2 + sm**2 * ct**2
                        sxy = (sM**2 - sm**2) * ct * st
                        otf = np.exp(-2 * np.pi**2 * (sxx * u**2 + 2 * sxy * u * v + syy * v**2))
                        img = np.maximum(np.fft.irfft2(F * otf, s=psf.shape), 0.0)
                        vals.append(sharp(img / img.sum()))
                    out[j, a, b] = out[j, b, a] = np.mean(vals)
        return out

    @classmethod
    def from_config(cls, cfg: Config, **overrides) -> DeliveredPSF:
        """Build a DeliveredPSF from a Config object.

        Parameters
        ----------
        cfg : Config
            Simulation configuration.
        **overrides
            Keyword arguments forwarded to the constructor, overriding
            the config-derived values.

        """
        if cfg.telescope.psf_fits_path is None:
            raise ValueError("psf_model='delivered' requires psf_fits_path")
        kwargs = dict(
            fits_path=cfg.telescope.psf_fits_path,
            plate_scale=cfg.telescope.plate_scale,
            pixel_size=cfg.telescope.pixel_size,
            n_pixels_x=cfg.telescope.n_pixels_x,
            n_pixels_y=cfg.telescope.n_pixels_y,
            stamp_size=cfg.survey.stamp_size,
            ee50_profile=load_ee50_profile(cfg.telescope.ee50_profile_path)
            if cfg.telescope.ee50_profile_path
            else None,
            randomize_pixel_phase=cfg.telescope.randomize_pixel_phase,
        )
        kwargs.update(overrides)
        return cls(**kwargs)

    def with_seeing(
        self,
        seeing: float,
        band: str = "beta",
        rng: np.random.Generator | None = None,
        pixel_phase: Optional[tuple[float, float]] = None,
        return_optical_hfd: bool = False,
        field_angle_deg: float | None = None,
        **kwargs,
    ) -> tuple[np.ndarray, float] | tuple[np.ndarray, float, float]:
        """Generate a PSF stamp with atmospheric seeing.

        Parameters
        ----------
        seeing : float
            Atmospheric seeing FWHM in arcseconds.
        band : str
            Survey band name (``beta`` or ``rho``).
        rng : np.random.Generator, optional
            Random generator for the field position and pixel phase draws; required whenever one is drawn
            (``field_angle_deg`` None, or ``pixel_phase`` None with ``randomize_pixel_phase``).
        pixel_phase : tuple[float, float], optional
            Subpixel phase offset ``(phase_y, phase_x)`` each in ``[0, 1)``,
            controlling where the detector pixel grid falls relative to the
            finely sampled optical PSF.  ``(0, 0)`` means the binning grid is
            aligned with the array origin; ``(0.5, 0.5)`` shifts by half a
            detector pixel in both axes.  When ``None`` (default) and
            ``randomize_pixel_phase`` is enabled, a uniform random phase is
            drawn; when ``None`` and randomization is disabled, ``(0, 0)`` is
            used.
        return_optical_hfd : bool
            If True, also return the optics-only HFD (before seeing
            convolution) in arcsec as a third element, as GaussianPSF does.
        field_angle_deg : float, optional
            Field angle (degrees from the OTA's optical axis) to evaluate at: the
            nearest tabulated angle is used.  When None (default) a random
            detector position is drawn from ``rng``.
        **kwargs
            Ignored; accepted for interface compatibility.

        Returns
        -------
        tuple[np.ndarray, float] or tuple[np.ndarray, float, float]
            ``(stamp, hfd)``: normalized PSF stamp and half-flux diameter
            in arcseconds.  When ``return_optical_hfd`` is True, returns
            ``(stamp, hfd, optical_hfd)`` where ``optical_hfd`` is the
            HFD in arcsec before atmospheric seeing convolution.

        """
        _rng = rng
        if band not in self._band_index:
            raise ValueError(f"Band '{band}' not in the PSF file (bands {sorted(self._band_index)})")
        if rng is None and (field_angle_deg is None or (pixel_phase is None and self.randomize_pixel_phase)):
            raise ValueError(
                "DeliveredPSF.with_seeing draws a field position or pixel phase here: pass a seeded rng, "
                "or both field_angle_deg and pixel_phase"
            )
        angles, rows = self._band_index[band]

        if field_angle_deg is None:
            # Draw a random field position and find the nearest tabulated angle
            x_pix = _rng.uniform(-self.n_pixels_x / 2, self.n_pixels_x / 2)
            y_pix = _rng.uniform(-self.n_pixels_y / 2, self.n_pixels_y / 2)
            theta_deg = math.sqrt(x_pix**2 + y_pix**2) * self.plate_scale / 3600.0
        else:
            theta_deg = float(field_angle_deg)
        nearest_idx = int(np.argmin(np.abs(angles - theta_deg)))
        psf = self._optics(band, nearest_idx)

        arcsec_per_sample = self._spacing * self.plate_scale / self.pixel_size
        optical_hfd = _half_flux_diameter(psf, arcsec_per_sample) if return_optical_hfd else None

        psf = self._with_seeing_kernel(psf, seeing)
        stamp = self._bin_stamp(psf, self._phase_offsets(pixel_phase, _rng))

        hfd = _half_flux_diameter(stamp, self.plate_scale)

        if return_optical_hfd:
            return stamp, hfd, optical_hfd
        return stamp, hfd

    def _optics(self, band: str, index: int) -> np.ndarray:
        """Optics-only image of ``band``'s ``index``-th tabulated row, broadened to the EE50 profile if one is set."""
        angles, rows = self._band_index[band]
        psf = self._images[rows[index]].copy()
        profile = self.ee50_profile.get(band) if self.ee50_profile else None
        if profile is not None:
            target_hfd = float(np.interp(float(angles[index]), profile[0], profile[1]))
            psf = _match_ee50(psf, self._spacing, target_hfd=target_hfd)
        return psf

    def _with_seeing_kernel(self, psf: np.ndarray, seeing: float) -> np.ndarray:
        """Convolve with Moffat seeing of FWHM ``seeing`` arcsec (none at 0) and renormalise."""
        if seeing > 0:
            fwhm_seeing_um = seeing * (self.pixel_size / self.plate_scale)
            fwhm_seeing_px = fwhm_seeing_um / self._spacing
            kernel = _moffat_kernel_2d(fwhm_seeing_px)
            psf = fftconvolve(psf, kernel, mode="same")
            psf = np.maximum(psf, 0.0)
            psf /= psf.sum()
        return psf

    def _phase_offsets(self, pixel_phase, rng) -> tuple[int, int]:
        """Sample offsets of the detector grid: from ``pixel_phase``, a random draw, or (0, 0)."""
        ds = self._oversample
        if pixel_phase is not None:
            return int(pixel_phase[0] * ds), int(pixel_phase[1] * ds)
        if self.randomize_pixel_phase:
            offset_y = int(rng.uniform(0, ds))
            offset_x = int(rng.uniform(0, ds))
            return offset_y, offset_x
        return 0, 0

    def _bin_stamp(self, psf: np.ndarray, offsets: tuple[int, int]) -> np.ndarray:
        """Bin to detector pixels at the sample offsets and cut a normalised stamp around the brightest pixel."""
        ds = self._oversample
        offset_y, offset_x = offsets
        psf = psf[offset_y:, offset_x:]
        ny = psf.shape[0] // ds
        nx = psf.shape[1] // ds
        psf = psf[: ny * ds, : nx * ds]
        psf = psf.reshape(ny, ds, nx, ds).sum(axis=(1, 3))
        if min(ny, nx) < self.stamp_size:
            raise ValueError(
                f"at sample offsets {offsets} the PSF bins to {ny} x {nx} pixels, smaller than stamp_size "
                f"{self.stamp_size}"
            )

        cy, cx = np.unravel_index(np.argmax(psf), psf.shape)
        half = self.stamp_size // 2
        y0 = max(0, cy - half)
        x0 = max(0, cx - half)
        y1 = min(psf.shape[0], y0 + self.stamp_size)
        x1 = min(psf.shape[1], x0 + self.stamp_size)
        y0 = y1 - self.stamp_size
        x0 = x1 - self.stamp_size
        stamp = psf[y0:y1, x0:x1]

        stamp /= stamp.sum()
        return stamp
