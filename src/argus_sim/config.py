"""Configuration dataclasses for telescope, camera, site, and survey parameters."""

from __future__ import annotations

import dataclasses
import math
from datetime import datetime
from pathlib import Path
from typing import List, Literal, Optional

import astropy.units as u
import tosholi
from dacite.exceptions import MissingValueError

from .throughput import SURVEY_BANDS

_RAD_TO_ARCSEC = 180 / math.pi * 3600

_PACKAGE_DATA = Path(__file__).resolve().parent / "data"
# Delivered optics PSF: optics-only images at 7 field angles for the two survey bands, beta and rho, sampled at half a
# detector pixel.  Their EE50 diameters, before seeing and after pixelisation, lie between 2.0 and 3.0 px across the
# field, with an area mean of 2.3 px over the sensor.
DEFAULT_PSF_FITS = str(_PACKAGE_DATA / "delivered_psf.fits")


def data_path(path: str) -> str:
    """Resolve a data file named in the configuration.

    The path as given when it is absolute or exists, else the same relative path inside the package's data directory
    (e.g. ``site/enclosure_seeing_20260401.csv``).
    """
    p = Path(path).expanduser()
    if p.is_absolute() or p.exists():
        return str(p)
    packaged = _PACKAGE_DATA / p
    return str(packaged) if packaged.exists() else str(p)


class ConfigException(Exception):
    """Raised for an invalid configuration."""

    pass


@dataclasses.dataclass
class Structure:
    """Instrument structure parameters."""

    cradle_diameter: Optional[float] = None  # meters or None; informational, not read by the simulation
    min_cradle_diameter: float = 2  # meters
    max_cradle_diameter: float = 10  # meters
    telescope_min_spacing: float = 0.24  # meters

    n_telescopes: int = 1200
    # baseline config gives up to 36-across at equator
    n_short_axis: Optional[int] = None
    n_long_axis: Optional[int] = None


@dataclasses.dataclass
class Observatory:
    """Observatory and site parameters."""

    min_alt: float = 32.84  # degrees
    # Site: a representative dark site in the southwestern US.
    latitude: float = 31.0  # degrees
    longitude: float = -104.0  # degrees
    altitude: float = 2000  # meters

    timezone: str = "America/Chicago"

    artificial_light_cd_m2: float = 1.94  # microcandela per square meter
    # Unused while seasonal_seeing is true (the default): the seeing then comes per epoch from
    # observatory.site_seeing.  They are the fallback single-season lognormal(ln seeing_mean, seeing_std).
    seeing_mean: float = 0.87  # arcseconds
    seeing_std: float = 0.15  # arcseconds
    # Seasonal seeing on by default: the DIMM seasons of Barker et al. (2003, 2003SPIE.4837..225B), winter apart from
    # the rest (see observatory.site_seeing).
    seasonal_seeing: bool = True
    # Zenith atmospheric transmission file in data/throughputs (or a path): the McDonald profile built from public
    # inputs (argus_sim.atmosphere_physical), or "pachon_modtran_atm_aerosols.txt", the Cerro Pachon MODTRAN
    # profile, or "mcdonald_adjusted_atm.txt", that profile perturbed to McDonald (argus_sim.atmosphere).
    atmosphere_file: str = "mcdonald_physical_atm.txt"
    # Seeing model with seasonal_seeing: "barker" (observatory.site_seeing, one lognormal draw per ratchet) or "het"
    # (observatory.het_site_seeing: monthly HET DIMM medians, a per-night offset and a within-night
    # Ornstein-Uhlenbeck drift with correlation time seeing_tau_min).
    seeing_model: str = "barker"
    seeing_tau_min: float = 60.0
    # Wavelength of the seeing values (nm): each band's FWHM is scaled by (lambda_eff / ref)^-0.2.  None: no scaling.
    seeing_ref_wavelength_nm: Optional[float] = None
    # Enclosure + window seeing (modelled at a 7 C enclosure setpoint): CSV with ``percentile`` and ``combined_arcsec``.  Drawn
    # per ratchet, capped at enclosure_seeing_clip_arcsec, and added to the zenith site seeing as a 5/3-power sum
    # (folded in at the zenith, so the airmass term scales it too: slightly conservative).  Needs seeing_model "het".
    # Packaged: "site/enclosure_seeing_20260401.csv" (the ArgusSim I table; see config.data_path).
    enclosure_seeing_path: Optional[str] = None
    enclosure_seeing_clip_arcsec: float = 0.35
    solar_activity: float = 0.8  # dimensionless, 0.8 (solar min) to 2.0 (solar max)
    # Photometric (cloud-free) grey transparency, 1.0.  Not what Survey or ForwardMC draw: their per-ratchet
    # transparency is the cloud/cirrus model in forward_mc.DEFAULT_RATCHET_PRIORS.
    transparency: float = 1.0
    # Chromatic atmosphere per ratchet (off by default: the survey then uses the fixed atmosphere_file profile times the
    # grey transparency, as before).  On: every ratchet gets an atmospheric state (aerosol tau at 500 nm and Angstrom
    # exponent, PWV, ozone; pressure fixed) from the climatology of atmosphere_model.climatology_by_ratchet, and its
    # flat-f_nu throughput is scaled per band by the extinction change from the default state
    # (atmosphere_model.dmag_table).  The states are recorded per ratchet (epoch records atm_*; visit store columns
    # atm_*), and SurveyRun.inject(..., sed=..., sed_band=...) applies a source's colour term at them.  Draws come from per-night
    # generators seeded by (seed, night) and the plan-wide ratchet seeds: shard-safe, and no other draw changes.
    # Turn it on in the TOML file with  [observatory]  atm_variation = true.
    atm_variation: bool = False
    atm_tau_a500_dex: float = 0.3  # per-night lognormal scatter of tau_a500 about the default profile's (dex)
    atm_tau_a500_jitter_dex: float = 0.05  # per-ratchet lognormal jitter of tau_a500 within a night (dex)
    atm_alpha_sd: float = 0.3  # per-night normal scatter of the Angstrom exponent about the default's
    atm_pwv_median_mm: float = 5.0  # median PWV (mm)
    atm_pwv_dex: float = 0.2  # per-night lognormal scatter of PWV (dex)
    atm_pwv_seasonal_dex: float = 0.0  # seasonal modulation amplitude of log10 PWV (dex), peaking on atm_pwv_peak_day
    atm_pwv_peak_day: float = 200.0  # day of year of the PWV peak
    atm_ozone_du: float = 300.0  # mean ozone column (DU)
    atm_ozone_sd_du: float = 20.0  # per-night normal scatter of the ozone column (DU)


@dataclasses.dataclass
class Uptime:
    """Estimates of uptime and weather parameters."""

    weather_model: Literal["random"] = "random"
    # Probability that a camera is working in a given ratchet.  Used only when camera_downtime is true: each camera
    # is then lost for each ratchet independently with probability 1 - engineering_uptime_prob (exact engine).
    engineering_uptime_prob: float = 0.98
    camera_downtime: bool = False
    slew_len: float = 0.75  # minutes; not read by the simulation (the reset is survey.reset_min)
    cam_fail_rate: float = 0.0  # not read by the simulation
    cam_dead_time: float = 0.01  # seconds; not read by the simulation


@dataclasses.dataclass
class TelescopeUnit:
    """Specifications of the telescope and camera unit."""

    aperture_diameter: float = 280  # mm
    # Effective collecting area of one telescope.
    collecting_area_cm2: float = 394.08138246630364  # cm^2

    # Per-axis Gaussian sigma (microns) used by GaussianPSF (psf_model = "gaussian"); 3.2 µm is a field-averaged
    # width consistent with the delivered image quality.
    spot_size: float = 3.2  # microns

    focal_length: float = 770.0  # mm
    pixel_size: float = 3.76  # microns

    n_pixels_x: int = 11648  # pixels (long axis)
    n_pixels_y: int = 8742  # pixels (short axis)

    readnoise: float = 1.2  # electrons
    dark_current: float = 0.0022  # electrons/s/pixel

    fullwell: int = 21657  # electrons

    # fractional camera-to-camera variation; not read by the simulation (ForwardMC's priors fix their own spread)
    readnoise_variability: float = 0.10
    dark_current_variability: float = 0.10

    throughput_loss: float = 1.0  # multiplicative degradation factor (0-1)
    # Optional CSV (band, theta_deg, rel_illum) of the relative illumination (flat field) against field angle, 1 on
    # axis.  The exact engine scales each covering pair's signal and sky by it at the pair's field angle (read noise
    # and dark current are untouched), on top of the uniform throughput_loss.  Packaged:
    # "optics/relative_illumination_nominal.csv" (the DR-280 design, used by ArgusSim I; see config.data_path).
    relative_illumination_path: Optional[str] = None

    psf_model: str = "delivered"  # "delivered" (tabulated delivered optics, the default) or "gaussian"
    psf_fits_path: Optional[str] = DEFAULT_PSF_FITS
    # Optional CSV (band, theta_deg, target_um) of optics-only EE50 diameters per field angle.  Where a target is
    # larger than the tabulated PSF's EE50, DeliveredPSF broadens the PSF to meet it; use it to ask how depth
    # changes with worse optics.
    ee50_profile_path: Optional[str] = None
    randomize_pixel_phase: bool = False
    # Optional CSV (tel_id, band, psf_path) giving every OTA of the layout its own delivered-PSF table (exact engine
    # only; see psf_assignment).  Each band must match the layout's band for that tel_id.  Unset: every OTA uses
    # psf_fits_path.
    psf_assignment_path: Optional[str] = None
    # Signs taking the OTA frame's (along-ring, radial) gnomonic offsets to the tables' (X_MM, Y_MM) sensor axes.
    psf_sensor_signs: List[int] = dataclasses.field(default_factory=lambda: [1, 1])
    # Per-OTA sharpness tables, built once per assignment and reused while it and its PSF files are unchanged.
    # Unset: <psf_assignment_path>.sharpness.npz.
    psf_sharpness_cache: Optional[str] = None
    # Image motion within one exposure (image_motion; exact engine with psf_assignment_path): chromatic refraction
    # for the dcr_sed source, drift against refraction at tracking_rate ("optimal", "sidereal", or a multiple of
    # sidereal), and mount jitter of RMS jitter_rms_arcsec per axis ("both" axes or "ra" only).  The per-OTA sharpness
    # tables then carry the blur's major and minor RMS as two more axes.  Off: no blur.
    image_motion: bool = False
    tracking_rate: str = "optimal"
    jitter_rms_arcsec: float = 0.3
    jitter_axes: str = "both"
    dcr_sed: str = "blackbody:5772"
    # Per-subarray mount errors under image_motion, drawn once from mount_seed: the polar axis tilted by up to
    # polar_align_max_arcsec (uniform over the disk), and platform flexure moving each telescope's pointing along
    # RA over a track by up to flexure_edge_arcsec at the platform's east or west edge, linearly across it.
    polar_align_max_arcsec: float = 15.0
    flexure_edge_arcsec: float = 5.0
    mount_seed: int = 0

    def __post_init__(self) -> None:
        """Check the PSF sensor signs on construction."""
        if len(self.psf_sensor_signs) != 2 or any(s not in (1, -1) for s in self.psf_sensor_signs):
            raise ConfigException(f"psf_sensor_signs must be two of +1/-1, got {self.psf_sensor_signs}.")

    @property
    def plate_scale(self) -> float:
        """Arcsec per pixel."""
        return (self.pixel_size / 1000) / self.focal_length * _RAD_TO_ARCSEC

    @property
    def long_axis_extent(self) -> float:
        """Degrees."""
        return self.n_pixels_x * self.plate_scale / 3600

    @property
    def short_axis_extent(self) -> float:
        """Degrees."""
        return self.n_pixels_y * self.plate_scale / 3600

    @property
    def collecting_area(self) -> u.Quantity:
        """Single-telescope collecting area in cm^2."""
        return self.collecting_area_cm2 * u.cm**2


@dataclasses.dataclass
class PackingStrategy:
    """Telescope packing strategy parameters."""

    tiling: str = "ring"

    # Grid tiling parameters
    short_axis_overlap: float = 0.257
    long_axis_overlap: float = 0.257

    # Ring tiling parameters
    layout_file: Optional[str] = None
    max_aoi: float = 53.2
    n_subarray_radial: int = 3
    n_subarray_azimuthal: int = 2


@dataclasses.dataclass
class FilterStrategy:
    """Filter strategy parameters."""

    # beta and rho at 1:1
    options: List = dataclasses.field(default_factory=lambda: ["beta", "rho", "beta", "rho"])
    band: str = "beta"
    cell_size: Optional[float] = None

    def __post_init__(self) -> None:
        """Check the bands on construction."""
        self.validate()

    def validate(self) -> None:
        """Raise ConfigException unless every band in ``options`` and ``band`` is a survey band."""
        unknown = sorted((set(self.options) | {self.band}) - set(SURVEY_BANDS))
        if unknown:
            raise ConfigException(f"Unknown filter bands {unknown}; the survey bands are {list(SURVEY_BANDS)}.")


@dataclasses.dataclass
class Output:
    """Simulation output parameters."""

    save_grid_tables: bool = True
    output_dir: str = "output"

    metadata: bool = True

    cadence_levels: List[str] = dataclasses.field(default_factory=lambda: ["hour", "night", "season"])


@dataclasses.dataclass
class Survey:
    """Survey parameters."""

    base_cadence_s: float = 60.0
    # minutes; the hardware ratchet: 15 exposures of base_cadence_s followed by a reset_min reset.
    # The sky step per block is 16 min of sidereal motion, 4.01 deg.
    ratchet_len: float = 16
    # Of each ratchet, the last reset_min minutes are the reset (no exposures); ratchets start on
    # ratchet_len boundaries of UTC (coverage_exact.Schedule).
    reset_min: float = 1.0
    # "exact": gnomonic OTA coverage accumulated on the HDPS tanseg/minipix grid (tanseg_coverage);
    # "moc": the HEALPix MOC / filter-map path, kept for comparison.
    coverage: str = "exact"
    # Cap on CuPy's memory pool as a fraction of device memory (exact engine).  At the cap the pool frees its
    # cached blocks and retries, leaving room for allocations outside the pool (thrust sorts, cuBLAS).
    gpu_pool_fraction: float = 0.7

    # HEALPix depth for the MOC footprint and simulation grid.
    # Both bands converge to <0.03 mag at sim_depth=9 (NSIDE=512,
    # ~47 arcmin² pixels).
    # Use sim_depth=5 for fast quick-look sims.
    sim_depth: int = 9

    # Stamp size for photometry calculations
    stamp_size: int = 28  # pixels
    # subpixel sampling for photometry calculations
    stamp_resolution: float = 0.01  # pixels

    detection_snr: float = 5.0

    # Observing limits
    min_sun_alt: float = -18  # deg
    min_moon_sep: float = 1.5  # deg
    # Solar activity per night: "epoch" = ForwardMC's 2028-2033 prior (the month's value inside 2028-2033, else one
    # draw per night from it); "fixed" = observatory.solar_activity.
    solar_activity_prior: str = "epoch"
    # Fast mode (1-s frames) from this lunar illumination up: ~3.6 nights per synodic month.
    highspeed_start_moonfrac: float = 0.96
    fast_cadence_s: float = 1.0
    skip_fast_cadence: bool = False

    start_date: datetime = datetime(2000, 1, 1)
    end_date: datetime = datetime(2001, 1, 1)
    # Reference magnitude for volume and distance calculations
    reference_magnitude: float = -15.7

    n_healpix: Optional[int] = None
    # The weather model gates usable nights by default: observatory.site_weather's clear fractions,
    # one Bernoulli draw per night.  `asim survey --no-weather` (or apply_weather = false) restores an every-night run.
    apply_weather: bool = True
    fraction_of_ratchets_to_run: float = 1.0


@dataclasses.dataclass
class Config:
    """Configuration of an Argus Array simulation run.

    Most defaults follow Galliher et al. (2022, https://arxiv.org/abs/2208.08794), updated for the current
    hardware.

    """

    sim_version: str
    run_name: str = "argussim"
    nproc: int = 4
    output: Output = dataclasses.field(default_factory=Output)
    structure: Structure = dataclasses.field(default_factory=Structure)
    observatory: Observatory = dataclasses.field(default_factory=Observatory)
    telescope: TelescopeUnit = dataclasses.field(default_factory=TelescopeUnit)
    packing_strategy: PackingStrategy = dataclasses.field(default_factory=PackingStrategy)
    filter_strategy: FilterStrategy = dataclasses.field(default_factory=FilterStrategy)
    survey: Survey = dataclasses.field(default_factory=Survey)
    uptime: Uptime = dataclasses.field(default_factory=Uptime)


def get_config(path: str | Path | None = None) -> Optional[Config]:
    """Load a Config from ``path``, or from the first TOML file in the working directory that parses as one.

    Parameters
    ----------
    path : str, Path, or None, optional
        The path to the TOML file. If None, every TOML file in the current working directory is tried.

    Returns
    -------
    Optional[Config]
        The loaded configuration object if a valid TOML file is found, otherwise None.

    """
    tomls = [path] if path is not None else list(Path.cwd().glob("*.toml"))

    conf_found = False
    for toml in tomls:
        with Path(toml).open("rb") as f:
            try:
                config = tosholi.load(Config, f)
            except MissingValueError:
                continue
            conf_found = True
            break
    if conf_found:
        return config
    return None


def write_config(config: Config) -> Path:
    """Write the configuration to a TOML file.

    Parameters
    ----------
    config : Config
        The configuration object to write.

    Returns
    -------
    Path
        The path to the written TOML file.

    """
    out_path = Path(f"{config.run_name.strip()}.toml")
    with out_path.open("wb") as f:
        tosholi.dump(config, f)
    return out_path
