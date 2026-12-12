"""System throughput: QE, filters, optics efficiency, zenith atmospheric transmission, relative illumination."""

from importlib.resources import files
from pathlib import Path
from typing import Optional, Dict

import astropy.constants as c
import astropy.io.ascii as asc
import astropy.units as u
import numpy as np
import scipy.interpolate as sint

from .utils import dotdict

# The two Argus survey bands.  The other entries of OPTICS_EFFICIENCY (V, SQM) are reference bands for the sky model.
SURVEY_BANDS = ("beta", "rho")
# Band names written by older versions into survey runs and visit stores; readers translate them with canonical_band.
LEGACY_BAND_NAMES = {"g": "beta"}


def canonical_band(name) -> str:
    """Return the current name of a band read from a survey run or visit store (``"g"`` becomes ``"beta"``)."""
    return LEGACY_BAND_NAMES.get(str(name), str(name))


# Efficiency of the telescope optics (the fraction of the light entering the aperture that the optics deliver to the
# sensor), one band average per filter.  Each value is the optics transmission averaged over the filter x QE x
# atmosphere photon-rate response of that filter at airmass 1.15, the typical survey airmass, with the weighting
# build_band_params uses for the signal.
# Scaled by throughput_loss.
OPTICS_EFFICIENCY: Dict[str, float] = {
    "beta": 0.785,
    "rho": 0.835,
    "V": 0.878,
    "sqm": 0.834,
}


class SystemThroughput:
    """Filter, optics, QE and zenith-atmosphere curves on a common 300-1000 nm grid (and its frequency mirror).

    Parameters
    ----------
    throughputs_dir : Optional[str], optional
        The directory containing throughput data files. Default is None.
    throughput_loss : float, optional
        Multiplicative degradation of the optics efficiency. Default is 1.0.
    atmosphere_file : str, optional
        Zenith transmission file (in ``throughputs_dir`` unless absolute).  Default: the configuration's
        ``observatory.atmosphere_file``.
    filters : Dict[str, bool], optional
        Dictionary specifying which filters to include. Keys are filter names,
        values are booleans. Default enables all filters.
        Available filters: 'beta' and 'rho' (the two Argus survey bands), and the reference bands 'V' and 'sqm'

    Attributes
    ----------
    wav : astropy.units.Quantity
        The wavelength array.
    optics : dotdict
        Band-averaged optics efficiency per active filter (``OPTICS_EFFICIENCY`` x ``throughput_loss``).
    qe_wav : numpy.ndarray
        The quantum efficiency as a function of wavelength.
    filt_wav : dotdict
        The filter responses as a function of wavelength.
    freq : astropy.units.Quantity
        The frequency array.
    qe_freq : astropy.units.Quantity
        The quantum efficiency (electron / photon) as a function of frequency.
    filt_freq : dotdict
        The filter responses as a function of frequency.

    """

    def __init__(
        self,
        throughputs_dir: Optional[str] = None,
        throughput_loss: float = 1.0,
        filters: Optional[Dict[str, bool]] = None,
        atmosphere_file: Optional[str] = None,
    ) -> None:
        """Initialize the SystemThroughput object."""
        if throughputs_dir is None:
            throughputs_dir = str(files("argus_sim").joinpath("data", "throughputs"))

        filter_files = {
            "beta": {"file": "argus_beta_ct446.csv", "x_col": "wav_nm", "y_col": "T", "x_scale": 1, "y_scale": 1},
            "rho": {"file": "argus_rho_ct699.csv", "x_col": "wav_nm", "y_col": "T", "x_scale": 1, "y_scale": 1},
            "V": {"file": "GCPD_Johnson.V.dat", "x_col": "col1", "y_col": "col2", "x_scale": 1 / 10, "y_scale": 1},
            "sqm": {"file": "Cameras_SQM.CM500.dat", "x_col": "col1", "y_col": "col2", "x_scale": 1 / 10, "y_scale": 1},
        }

        if filters is None:
            self.active_filters = {name: True for name in filter_files}
        else:
            unknown = sorted(set(filters) - set(filter_files))
            if unknown:
                raise ValueError(f"Unknown filters {unknown}; available: {sorted(filter_files)}")
            self.active_filters = {name: filters.get(name, False) for name in filter_files}

        # V filter is always needed for spectral sky V-band normalization
        self.active_filters["V"] = True

        tp_dir = Path(throughputs_dir)
        qe = asc.read(str(tp_dir / "imx455_qe.csv"))
        if atmosphere_file is None:  # the run's configuration (observatory.atmosphere_file)
            from . import c as run_config  # not astropy.constants (``c`` in this module)

            atmosphere_file = getattr(getattr(run_config, "observatory", None), "atmosphere_file", None)
        atm_path = Path(atmosphere_file or "mcdonald_physical_atm.txt")
        if not atm_path.is_absolute():
            atm_path = tp_dir / atm_path
        self.atmosphere_file = str(atm_path)
        modtran = asc.read(str(atm_path))

        qe.sort("col1")
        modtran.sort("Wavelength(nm)")

        qe_interp = sint.CubicSpline(qe["col1"], qe["col2"])
        # linear: a spline overshoots T = 1 next to the resolved molecular bands
        atm_x = np.asarray(modtran["Wavelength(nm)"], float)
        atm_y = np.asarray(modtran["Throughput(0-1)"], float)

        def modtran_interp(x):
            return np.interp(np.asarray(x, float), atm_x, atm_y)


        # 300-1000 nm grid; the frequency grid runs the other way
        wavs = np.linspace(300, 1000, 10000) * u.nm
        freq = np.flip((c.c / wavs).to(u.Hertz))

        filter_responses = {}
        filter_freqs = {}

        for filt_name, spec in filter_files.items():
            if not self.active_filters.get(filt_name):
                continue

            data = asc.read(str(tp_dir / spec["file"]))
            data.sort(spec["x_col"])

            x = data[spec["x_col"]] * spec["x_scale"]
            y = data[spec["y_col"]] * spec["y_scale"]

            interp = sint.PchipInterpolator(x, y, extrapolate=False)
            response = np.nan_to_num(interp(wavs), nan=0.0)
            response[(wavs.value < x.min()) | (wavs.value > x.max())] = 0

            filter_responses[filt_name] = response

            # the frequency grid is the wavelength grid reversed
            freq_response = np.flip(response)
            filter_freqs[filt_name] = freq_response

        self.wav = wavs
        self.optics = dotdict({name: OPTICS_EFFICIENCY[name] * throughput_loss for name in filter_responses})
        self.qe_wav = qe_interp(wavs)

        self.filt_wav = dotdict({"atmosphere": modtran_interp(wavs), **filter_responses})

        self.freq = freq
        self.qe_freq = np.flip(self.qe_wav) * (u.electron / u.photon)

        self.filt_freq = dotdict(
            {
                "atmosphere": np.flip(modtran_interp(wavs)),
                "qe": self.qe_freq,
                **filter_freqs,
            }
        )

    @staticmethod
    def as_callable(x, y):
        """Create a cubic spline interpolation of the throughput function."""
        return sint.CubicSpline(x, y, extrapolate=False)


def load_relative_illumination(path: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Read a relative-illumination CSV (``band, theta_deg, rel_illum``): per band, field angles and values, sorted.

    ``path`` may name a packaged table relative to ``argus_sim/data`` (:func:`argus_sim.config.data_path`).
    """
    import csv

    from .config import data_path

    rows: dict[str, list[tuple[float, float]]] = {}
    with open(data_path(path)) as f:
        for rec in csv.DictReader(f):
            v = float(rec["rel_illum"])
            if not 0.0 < v <= 1.5:
                raise ValueError(f"{path}: rel_illum {v} out of range")
            rows.setdefault(rec["band"].strip(), []).append((float(rec["theta_deg"]), v))
    return {b: (np.array([p[0] for p in sorted(r)]), np.array([p[1] for p in sorted(r)])) for b, r in rows.items()}


def relative_illumination_at(table: dict[str, tuple[np.ndarray, np.ndarray]], band: str, theta_deg) -> np.ndarray:
    """Relative illumination of ``band`` at field angles ``theta_deg``: linear in angle, held flat beyond the ends."""
    if band not in table:
        raise ValueError(f"relative illumination has no band {band!r}")
    th, v = table[band]
    return np.interp(np.asarray(theta_deg, np.float64), th, v)


def illuminate(bkg_var, signal_tp, rel_illum, floor_var):
    """Background variance and signal throughput of a pair at relative illumination ``rel_illum``.

    The sky part of the per-pixel variance (``bkg_var - floor_var``; the floor is read noise squared plus dark) and
    the signal scale with the illumination; the floor does not.
    """
    v = np.asarray(rel_illum, np.float64)
    return floor_var + v * (np.asarray(bkg_var, np.float64) - floor_var), v * np.asarray(signal_tp, np.float64)
