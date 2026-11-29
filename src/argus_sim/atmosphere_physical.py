r"""McDonald Observatory zenith transmission built from public inputs (no MODTRAN).

The zenith optical depth above the site (2,070 m) is a sum of components, with T = exp(-tau):

    tau(lam) = tau_R(lam; P_site)                      Rayleigh, Hansen & Travis (1974) at the site pressure
             + sigma_O3(lam; 223 K) N_O3                ozone, Serdyuchenko et al. (2014) cross-sections
             + tau_O2(lam) + tau_O2O2(lam)              O2 lines (HITRAN) and O2-O2 collision-induced absorption
             + tau_H2O(lam; PWV)                        H2O lines (HITRAN), scaled to the precipitable water
             + D (lam / 550 nm)^-N                      aerosol, fitted to the McDonald u, b, v means

The line components come from a line-by-line calculation (Voigt profiles, per-layer pressure, temperature and
self/air broadening) through the AFGL U.S. Standard Atmosphere (Anderson et al. 1986) above the site, on a
0.004 cm^-1 grid.  Each 0.1 nm output bin carries the bin mean of the transmission, not of tau: O2 is stored as
-ln <exp(-tau_O2)>; H2O as a k-distribution (19 g-intervals of the sorted line-by-line tau within each bin, each
an effective tau at the reference PWV), so that

    <T_H2O>(PWV) = sum_j w_j exp(-tau_j PWV / PWV_ref)

rescales with PWV without the saturation error of scaling a bin-averaged tau.  O2 and H2O are multiplied bin by
bin (their overlap inside a bin is neglected; the error is <= 1.4e-3 in T, see PROVENANCE.md).  Wavelengths are
vacuum.  The aerosol (D, N) is fitted, as in :mod:`argus_sim.atmosphere`, so the total reproduces the 1960-1980
McDonald mean extinction of Angione & de Vaucouleurs (1986, Table II) at u 365, b 435, v 548 nm, weighted by the
nightly s.d.

    python -m argus_sim.atmosphere_physical              # writes data/throughputs/mcdonald_physical_atm.txt
    python -m argus_sim.atmosphere_physical prepare \
        --ozone serdyuchenkogorshelev5digits.dat --hitran-dir DIR --cia O2-O2_2024.cia [--hapi-path DIR]
                                                         # regenerates the cached component files (needs HAPI)

The ``prepare`` step needs the raw downloads (see PROVENANCE.md) and HITRAN's HAPI (``hitran-api``) for the
partition sums and isotopologue masses; building the transmission needs only the cached component files.
"""

from __future__ import annotations

import argparse
import json
from importlib.resources import files
from pathlib import Path

import numpy as np

from .atmosphere import ANGIONE_1986, MAG_PER_TAU, MCDONALD_ALT_M, isa_pressure_mb, rayleigh_tau

# ---------------------------------------------------------------------------------------------------------------
# Defaults and file names
# ---------------------------------------------------------------------------------------------------------------
# Precipitable water vapour at the zenith (mm).  Assumption: the median line-of-sight PWV of the Mayall z-band
# Legacy Survey exposures at Kitt Peak (2,096 m, 32 N; GPS, 2016-2018) is ~4.8 mm (Wood-Vasey et al. 2022, AJ 163,
# 283); Kitt Peak monthly means run 4-27 mm (Wallace & Livingston 1984, PASP 96, 182).  No McDonald series is used.
DEFAULT_PWV_MM = 5.0
# Total ozone column (Dobson units).  The TOMS 1978-1982 time-mean map puts the 300 DU contour at ~30 N over
# west Texas (Bowman & Krueger 1985, JGR 90, 7967, Fig. 3).
DEFAULT_OZONE_DU = 300.0
OZONE_TEMPERATURE_K = 223  # Serdyuchenko et al. column used (stratospheric)
DU_PER_CM2 = 2.6867e16  # molecules cm^-2 per Dobson unit

OUTPUT_FILE = "mcdonald_physical_atm.txt"
OZONE_FILE = "atm_o3_xsec_serdyuchenko_223K.txt"
O2_FILE = "atm_o2_tau_mcdonald.txt"
H2O_FILE = "atm_h2o_kdist_mcdonald.txt"

# Output grid: the existing profiles' grid, 300.0-1150.0 nm in 0.1 nm steps (vacuum)
GRID_NM = np.round(np.arange(3000, 11501) / 10.0, 1)
BIN_NM = 0.1

# k-distribution g-interval edges (cumulative fraction of a bin's sorted tau)
G_EDGES = np.array(
    [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 0.999, 1.0]
)

# AFGL U.S. Standard Atmosphere 1976 (Anderson et al. 1986, AFGL-TR-86-0110): z (km), p (mb), T (K),
# air and H2O number densities (cm^-3), 0-120 km.
AFGL_US76 = np.array(
    [
        [0.0, 1013.0, 288.2, 2.545818e19, 1.973426e17],
        [1.0, 898.8, 281.7, 2.310936e19, 1.404222e17],
        [2.0, 795.0, 275.2, 2.092331e19, 9.697315e16],
        [3.0, 701.2, 268.7, 1.890105e19, 6.017162e16],
        [4.0, 616.6, 262.2, 1.703267e19, 3.677232e16],
        [5.0, 540.5, 255.7, 1.531006e19, 2.140204e16],
        [6.0, 472.2, 249.2, 1.372429e19, 1.270574e16],
        [7.0, 411.1, 242.7, 1.226845e19, 7.024160e15],
        [8.0, 356.5, 236.2, 1.093179e19, 4.011698e15],
        [9.0, 308.0, 229.7, 9.711841e18, 1.538518e15],
        [10.0, 265.0, 223.3, 8.595457e18, 6.017959e14],
        [11.0, 227.0, 216.8, 7.583652e18, 2.741906e14],
        [12.0, 194.0, 216.7, 6.484174e18, 1.236803e14],
        [13.0, 165.8, 216.7, 5.541629e18, 6.017410e13],
        [14.0, 141.7, 216.7, 4.736121e18, 2.808805e13],
        [15.0, 121.1, 216.7, 4.047595e18, 2.025000e13],
        [16.0, 103.5, 216.7, 3.459340e18, 1.367490e13],
        [17.0, 88.5, 216.7, 2.957987e18, 1.139600e13],
        [18.0, 75.65, 216.7, 2.528494e18, 9.677249e12],
        [19.0, 64.67, 216.7, 2.161503e18, 8.327550e12],
        [20.0, 55.29, 216.7, 1.847990e18, 7.211100e12],
        [21.0, 47.29, 217.6, 1.574064e18, 6.260625e12],
        [22.0, 40.47, 218.6, 1.340895e18, 5.455230e12],
        [23.0, 34.67, 219.6, 1.143492e18, 4.804800e12],
        [24.0, 29.72, 220.6, 9.757872e17, 4.198950e12],
        [25.0, 25.49, 221.6, 8.331283e17, 3.689123e12],
        [27.5, 17.43, 224.0, 5.635873e17, 2.580300e12],
        [30.0, 11.97, 226.5, 3.827699e17, 1.809675e12],
        [32.5, 8.25725, 229.588, 2.605019e17, 1.217830e12],
        [35.0, 5.746, 236.5, 1.759731e17, 8.628900e11],
        [37.5, 4.04116, 243.435, 1.202393e17, 6.128100e11],
        [40.0, 2.871, 250.4, 8.304447e16, 4.175775e11],
        [42.5, 2.06, 257.3, 5.798815e16, 2.988545e11],
        [45.0, 1.491, 264.2, 4.087489e16, 2.137025e11],
        [47.5, 1.09, 270.6, 2.917498e16, 1.533000e11],
        [50.0, 0.7978, 270.7, 2.134605e16, 1.116060e11],
        [55.0, 0.425, 260.8, 1.180302e16, 6.023100e10],
        [60.0, 0.219, 247.0, 6.421832e15, 3.052350e10],
        [65.0, 0.109, 233.3, 3.383947e15, 1.422120e10],
        [70.0, 0.0522, 219.6, 1.721670e15, 6.030500e09],
        [75.0, 0.024, 208.4, 8.341139e14, 2.358028e09],
        [80.0, 0.0105, 198.6, 3.829322e14, 7.855600e08],
        [85.0, 0.00446, 188.9, 1.710073e14, 2.275630e08],
        [90.0, 0.00184, 186.9, 7.130506e13, 6.065600e07],
        [95.0, 0.00076, 188.4, 2.921760e13, 1.578960e07],
        [100.0, 0.00032, 195.1, 1.187967e13, 4.756001e06],
        [105.0, 0.00014, 208.8, 5.029784e12, 1.711220e06],
        [110.0, 0.00007, 240.0, 2.142688e12, 6.003200e05],
        [115.0, 0.00004, 300.0, 9.681328e11, 2.325120e05],
        [120.0, 0.00003, 360.0, 5.110260e11, 1.022800e05],
    ]
)
O2_VMR = 0.20946
# Layer boundaries above the site (km) for the line-by-line calculation; H2O is computed up to 20 km.
LAYER_TOPS_KM = (
    2.5,
    3.0,
    3.5,
    4.0,
    5.0,
    6.0,
    7.0,
    8.0,
    9.0,
    10.0,
    11.0,
    12.0,
    14.0,
    16.0,
    18.0,
    20.0,
    25.0,
    30.0,
    40.0,
    50.0,
    70.0,
    120.0,
)
H2O_TOP_KM = 20.0
PWV_MM_PER_CM2 = 18.01528 / 6.02214076e23 * 10.0  # mm of liquid water (1 g cm^-3) per molecule cm^-2


def _throughputs_dir() -> Path:
    return Path(str(files("argus_sim").joinpath("data", "throughputs")))


# ---------------------------------------------------------------------------------------------------------------
# Building the curve from the cached components
# ---------------------------------------------------------------------------------------------------------------
def load_components(directory: str | Path | None = None) -> dict:
    """Read the cached component files: ozone cross-section, O2 line/CIA optical depths and the H2O k-distribution."""
    d = Path(directory) if directory else _throughputs_dir()
    o3 = np.loadtxt(d / OZONE_FILE)
    o2 = np.loadtxt(d / O2_FILE)
    h2o = np.loadtxt(d / H2O_FILE)
    meta = {}
    with open(d / H2O_FILE) as f:
        for line in f:
            if line.startswith("# pwv_ref_mm"):
                meta["pwv_ref_mm"] = float(line.split("=")[1])
            elif line.startswith("# g_weights"):
                meta["g_weights"] = np.array([float(x) for x in line.split("=")[1].split()])
    for a in (o3, o2, h2o):
        if a.shape[0] != GRID_NM.size or np.max(np.abs(a[:, 0] - GRID_NM)) > 1e-6:
            raise ValueError("component file is not on the 300.0-1150.0 nm, 0.1 nm grid")
    return {
        "lam_nm": GRID_NM.copy(),
        "o3_xsec": o3[:, 1],
        "o2_lines": o2[:, 1],
        "o2_cia": o2[:, 2],
        "h2o_tau_g": h2o[:, 1:],
        **meta,
    }


def h2o_tau(comp: dict, pwv_mm: float) -> np.ndarray:
    """Bin-effective H2O optical depth, -ln sum_j w_j exp(-tau_j PWV / PWV_ref)."""
    s = float(pwv_mm) / comp["pwv_ref_mm"]
    t = np.exp(-comp["h2o_tau_g"] * s) @ comp["g_weights"]
    return -np.log(np.clip(t, 1e-300, 1.0))


def molecular_taus(
    comp: dict, pwv_mm: float = DEFAULT_PWV_MM, ozone_du: float = DEFAULT_OZONE_DU, alt_m: float = MCDONALD_ALT_M
) -> dict:
    """Zenith optical depths of every non-aerosol component on the grid."""
    lam = comp["lam_nm"]
    return {
        "rayleigh": rayleigh_tau(lam, isa_pressure_mb(alt_m)),
        "ozone": comp["o3_xsec"] * ozone_du * DU_PER_CM2,
        "o2": comp["o2_lines"] + comp["o2_cia"],
        "h2o": h2o_tau(comp, pwv_mm),
    }


def build_transmission(
    pwv_mm: float = DEFAULT_PWV_MM,
    ozone_du: float = DEFAULT_OZONE_DU,
    anchors=ANGIONE_1986,
    components: dict | None = None,
):
    """Zenith transmission on the grid and the fit: (lam_nm, T, {"D", "N", "residuals", "taus", ...}).

    The aerosol (D, N) is always fitted with the molecular components at the default PWV and ozone column (the
    climatological state the Angione means describe); ``pwv_mm`` and ``ozone_du`` then change only their own
    components, so a PWV change moves only the H2O bands.  ``residuals`` are those of the fit.
    """
    from scipy.optimize import curve_fit

    comp = components if components is not None else load_components()
    lam = comp["lam_nm"]
    taus = molecular_taus(comp, pwv_mm, ozone_du)
    tau_mol = sum(taus.values())
    tau_fit = sum(molecular_taus(comp, DEFAULT_PWV_MM, DEFAULT_OZONE_DU).values())
    lam_a = np.array([a["lam_nm"] for a in anchors.values()])
    k_a = np.array([a["k"] for a in anchors.values()])
    sd_a = np.array([a["sd"] for a in anchors.values()])
    k_mol = MAG_PER_TAU * np.interp(lam_a, lam, tau_fit)

    def model(x, D, N):
        return k_mol + MAG_PER_TAU * D * (x / 550.0) ** -N

    (D, N), _ = curve_fit(model, lam_a, k_a, p0=(0.05, 1.0), sigma=sd_a)
    taus["aerosol"] = D * (lam / 550.0) ** -N
    tau = tau_mol + taus["aerosol"]
    resid = {f: float(k - m) for f, k, m in zip(anchors, k_a, model(lam_a, D, N))}
    return (
        lam,
        np.exp(-tau),
        {
            "D": float(D),
            "N": float(N),
            "residuals": resid,
            "taus": taus,
            "pwv_mm": float(pwv_mm),
            "ozone_du": float(ozone_du),
            "pressure_mb": isa_pressure_mb(MCDONALD_ALT_M),
        },
    )


def write_profile(path: str | Path, lam_nm, transmission) -> None:
    """Write a zenith profile in the ``Wavelength(nm)  Throughput(0-1)`` format of the bundled files."""
    with open(path, "w") as f:
        f.write("Wavelength(nm)  Throughput(0-1)\n")
        for lam, t in zip(lam_nm, transmission):
            f.write(f"{lam:.1f} {t:.11f}\n")


def main(out: str | None = None, pwv_mm: float = DEFAULT_PWV_MM, ozone_du: float = DEFAULT_OZONE_DU) -> dict:
    """Write the physical McDonald profile from the cached components and return the aerosol fit."""
    lam, T, fit = build_transmission(pwv_mm, ozone_du)
    write_profile(Path(out) if out else _throughputs_dir() / OUTPUT_FILE, lam, T)
    return {k: v for k, v in fit.items() if k != "taus"}


# ---------------------------------------------------------------------------------------------------------------
# Preparing the cached components from the raw downloads (one-time; needs HAPI for partition sums)
# ---------------------------------------------------------------------------------------------------------------
def _bin_edges_nm(lam=GRID_NM):
    return lam - BIN_NM / 2, lam + BIN_NM / 2


def ozone_xsec_on_grid(path: str | Path, temperature_k: int = OZONE_TEMPERATURE_K) -> np.ndarray:
    """Bin-mean Serdyuchenko/Gorshelev cross-section (cm^2) at ``temperature_k`` on the grid; zero above 1100 nm."""
    temps = [293, 283, 273, 263, 253, 243, 233, 223, 213, 203, 193]
    data = np.loadtxt(path, skiprows=45)
    lam, sig = data[:, 0], data[:, 1 + temps.index(temperature_k)]
    lo, hi = _bin_edges_nm()
    c = np.concatenate([[0.0], np.cumsum(sig)])
    i0, i1 = np.searchsorted(lam, lo), np.searchsorted(lam, hi)
    n = i1 - i0
    out = np.where(n > 0, (c[i1] - c[i0]) / np.maximum(n, 1), 0.0)
    out[(hi > lam.max() + 0.01) | (lo < lam.min())] = 0.0
    return np.clip(out, 0.0, None)


def afgl_profile(z_km):
    """Pressure (mb), temperature (K), air and H2O densities (cm^-3) at ``z_km`` from the AFGL table (log-linear)."""
    z, p, t, n, w = AFGL_US76.T
    return (
        np.exp(np.interp(z_km, z, np.log(p))),
        np.interp(z_km, z, t),
        np.exp(np.interp(z_km, z, np.log(n))),
        np.exp(np.interp(z_km, z, np.log(w))),
    )


def layers(alt_m: float = MCDONALD_ALT_M, tops_km=LAYER_TOPS_KM, dz_km: float = 0.005):
    """Absorber-weighted (Curtis-Godson) layers above the site.

    Returns a list of dicts with the O2 and H2O columns (cm^-2), their weighted mean pressure (atm) and temperature,
    the H2O volume mixing ratio, and the integral of n_O2^2 dz (cm^-5) for the collision-induced absorption.
    """
    tops_km = tuple(t for t in tops_km if t > alt_m / 1e3 + dz_km)  # layers wholly below the site drop out
    bottoms = (alt_m / 1e3,) + tuple(tops_km[:-1])
    out = []
    for z0, z1 in zip(bottoms, tops_km):
        z = np.arange(z0, z1 + dz_km / 2, dz_km)
        p, t, n, w = afgl_profile(z)
        dz_cm = np.gradient(z) * 1e5
        n_o2 = O2_VMR * n
        lay = {"z_km": (z0, z1)}
        for name, dens in (("o2", n_o2), ("h2o", w)):
            col = np.sum(dens * dz_cm)
            lay[name] = {
                "column": col,
                "p_atm": np.sum(dens * p * dz_cm) / col / 1013.25,
                "T": np.sum(dens * t * dz_cm) / col,
                "vmr": np.sum(dens * dz_cm * w / n) / col,
            }
        lay["o2o2_n2dz"] = np.sum(n_o2**2 * dz_cm)
        lay["h2o"]["include"] = z0 < H2O_TOP_KM
        out.append(lay)
    return out


def read_par(path: str | Path, s_min: float = 0.0) -> dict:
    """Parse a HITRAN 160-character .par file (HAPI's ``.data``): the fields a Voigt calculation needs."""
    rows = [ln for ln in open(path).read().splitlines() if len(ln) >= 160]
    if any(not r[2].isdigit() for r in rows):
        raise ValueError("isotopologue ids above 10 are not handled")
    iso = np.array([int(r[2]) if r[2] != "0" else 10 for r in rows])

    def col(a, b):
        return np.array([float(r[a:b]) for r in rows])

    d = {
        "mol": np.array([int(r[0:2]) for r in rows]),
        "iso": iso,
        "nu": col(3, 15),
        "S": col(15, 25),
        "g_air": col(35, 40),
        "g_self": col(40, 45),
        "E": col(45, 55),
        "n_air": col(55, 59),
        "d_air": col(59, 67),
    }
    keep = d["S"] >= s_min
    return {k: v[keep] for k, v in d.items()}


def lbl_tau(
    lines: dict,
    lay: list,
    gas: str,
    nu_grid: np.ndarray,
    column_scale: float = 1.0,
    eps: float = 1e-7,
    wing_max: float = 25.0,
    wing_min: float = 1.0,
    hapi=None,
) -> np.ndarray:
    """Line-by-line zenith optical depth on ``nu_grid`` (uniform, cm^-1): Voigt lines summed over the layers.

    Line intensities are scaled to each layer's temperature with HAPI's TIPS partition sums; Lorentz widths
    (air and self) and air shifts scale with pressure, widths with (296/T)^n_air; Doppler widths use each
    isotopologue's mass.  Each line is evaluated within a window set by its wing optical depth (``eps``), between
    ``wing_min`` and ``wing_max`` cm^-1.
    """
    from scipy.special import wofz

    c2, t_ref = 1.4387769, 296.0
    k_b, amu, c_light = 1.380649e-23, 1.66053907e-27, 2.99792458e8
    step = nu_grid[1] - nu_grid[0]
    tau = np.zeros_like(nu_grid)
    pairs = sorted(set(zip(lines["mol"], lines["iso"])))
    for L in lay:
        g = L[gas]
        if gas == "h2o" and not g["include"]:
            continue
        T, p, x_self, N = g["T"], g["p_atm"], g["vmr"] if gas == "h2o" else O2_VMR, g["column"] * column_scale
        q_ratio = np.ones_like(lines["nu"])
        mass = np.ones_like(lines["nu"])
        for m, i in pairs:
            s = (lines["mol"] == m) & (lines["iso"] == i)
            q_ratio[s] = hapi.partitionSum(int(m), int(i), t_ref) / hapi.partitionSum(int(m), int(i), T)
            mass[s] = hapi.molecularMass(int(m), int(i))
        nu0 = lines["nu"] + lines["d_air"] * p
        S = (
            lines["S"]
            * q_ratio
            * np.exp(-c2 * lines["E"] / T)
            / np.exp(-c2 * lines["E"] / t_ref)
            * (1 - np.exp(-c2 * lines["nu"] / T))
            / (1 - np.exp(-c2 * lines["nu"] / t_ref))
        )
        g_l = (t_ref / T) ** lines["n_air"] * (lines["g_air"] * p * (1 - x_self) + lines["g_self"] * p * x_self)
        g_d = nu0 / c_light * np.sqrt(2 * k_b * T * np.log(2) / (mass * amu))  # HWHM
        sigma = g_d / np.sqrt(2 * np.log(2))
        A = S * N  # integrated optical depth of each line (cm^-1)
        half = np.clip(np.sqrt(A * np.maximum(g_l, 1e-6) / (np.pi * eps)), wing_min, wing_max)
        half = np.maximum(half, 30 * np.maximum(g_d, g_l))
        half = np.minimum(half, wing_max)
        k_half = np.ceil(half / step).astype(int)
        # bucket lines by window size (powers of two) and evaluate each bucket as one array
        bucket = 2 ** np.ceil(np.log2(np.maximum(k_half, 1))).astype(int)
        i_center = np.rint((nu0 - nu_grid[0]) / step).astype(int)
        for K in np.unique(bucket):
            sel = np.nonzero(bucket == K)[0]
            chunk = max(1, int(4e6 // (2 * K + 1)))
            off = np.arange(-K, K + 1)
            for c0 in range(0, sel.size, chunk):
                s = sel[c0 : c0 + chunk]
                idx = i_center[s, None] + off[None, :]
                ok = (idx >= 0) & (idx < nu_grid.size)
                x = nu_grid[np.clip(idx, 0, nu_grid.size - 1)] - nu0[s, None]
                z = (x + 1j * g_l[s, None]) / (sigma[s, None] * np.sqrt(2))
                prof = wofz(z).real / (sigma[s, None] * np.sqrt(2 * np.pi))
                tau += np.bincount(idx[ok], weights=(A[s, None] * prof)[ok], minlength=nu_grid.size)
    return tau


def _bin_slices(nu_grid: np.ndarray, lam=GRID_NM):
    lo, hi = _bin_edges_nm(lam)
    a = np.searchsorted(nu_grid, 1e7 / hi)  # bin edges in wavenumber
    b = np.searchsorted(nu_grid, 1e7 / lo)
    return a, b


def bin_mean_transmission(tau: np.ndarray, nu_grid: np.ndarray, lam=GRID_NM) -> np.ndarray:
    """Mean of exp(-tau) over each 0.1 nm bin (uniform in wavenumber within the bin)."""
    a, b = _bin_slices(nu_grid, lam)
    c = np.concatenate([[0.0], np.cumsum(np.exp(-tau))])
    return (c[b] - c[a]) / (b - a)


def k_distribution(tau: np.ndarray, nu_grid: np.ndarray, lam=GRID_NM, g_edges=G_EDGES) -> np.ndarray:
    """Per bin, the effective tau of each g-interval of the sorted tau: exp(-tau_j) = <exp(-tau)> over the interval."""
    a, b = _bin_slices(nu_grid, lam)
    out = np.zeros((lam.size, g_edges.size - 1))
    for i, (i0, i1) in enumerate(zip(a, b)):
        t = np.sort(tau[i0:i1])
        if t[-1] <= 0:
            continue
        # each sorted sample covers 1/n in g; integrate exp(-tau) over g exactly and average within each interval
        n = t.size
        cum = np.interp(g_edges, np.arange(n + 1) / n, np.concatenate([[0.0], np.cumsum(np.exp(-t))]) / n)
        out[i] = -np.log(np.diff(cum) / np.diff(g_edges))
    return out


def read_cia(path: str | Path) -> list[dict]:
    """Parse a HITRAN CIA file into its temperature sets (header fields and the (nu, k) table)."""
    sets, lines = [], open(path).read().splitlines()
    i = 0
    while i < len(lines):
        h = lines[i]
        npts = int(h[40:47])
        tab = np.array([[float(x) for x in ln.split()[:2]] for ln in lines[i + 1 : i + 1 + npts]])
        sets.append(
            {
                "numin": float(h[20:30]),
                "numax": float(h[30:40]),
                "T": float(h[47:54]),
                "comment": h[75:].strip(),
                "ref": int(h[97:100]) if h[97:100].strip() else -1,
                "nu": tab[:, 0],
                "k": tab[:, 1],
            }
        )
        i += 1 + npts
    return sets


# O2-O2 CIA sets used (HITRAN reference number, wavenumber range in cm^-1); the temperature nearest 250 K is taken.
CIA_SELECTION = (
    (27, 9091.0, 9596.0),  # a1Delta(v=1) <- X (Karman et al. 2018), 1.06 um
    (29, 10512.0, 11228.0),  # a1Delta(v=2) <- X (Spiering & van der Zande 2012)
    (4, 12600.0, 13840.0),  # A band (Tran et al. 2006)
    (30, 14206.0, 14898.0),  # B band (Spiering et al. 2011)
    (32, 15290.0, 20000.0),  # 340-630 nm double transitions (Thalman & Volkamer 2013), below 20000 cm^-1
    (54, 20000.0, 33670.0),  # 297-500 nm (Finkenzeller & Volkamer 2022)
)


def o2o2_cia_k(path: str | Path, nu_grid: np.ndarray, t_target: float = 250.0) -> np.ndarray:
    """O2-O2 binary absorption coefficient (cm^5 molecule^-2) on ``nu_grid`` from the selected CIA sets."""
    sets = read_cia(path)
    k = np.zeros_like(nu_grid)
    for ref, lo, hi in CIA_SELECTION:
        cand = [s for s in sets if s["ref"] == ref and s["numax"] > lo and s["numin"] < hi]
        if not cand:
            raise ValueError(f"CIA reference {ref} not found")
        for rng in sorted({(s["numin"], s["numax"]) for s in cand}):
            group = [s for s in cand if (s["numin"], s["numax"]) == rng]
            s = min(group, key=lambda q: abs(q["T"] - t_target))
            m = (nu_grid >= max(lo, s["nu"].min())) & (nu_grid < min(hi, s["nu"].max()))
            k[m] = np.interp(nu_grid[m], s["nu"], s["k"])
    return np.clip(k, 0.0, None)


def prepare(
    ozone_path,
    hitran_dir,
    cia_path,
    out_dir=None,
    pwv_ref_mm: float = DEFAULT_PWV_MM,
    step_cm: float = 0.004,
    s_min: float = 1e-29,
    hapi_path: str | None = None,
    diagnostics=None,
) -> dict:
    """Regenerate the cached component files from the raw downloads; return diagnostics."""
    import sys

    if hapi_path:
        sys.path.insert(0, str(hapi_path))
    import hapi

    d = Path(out_dir) if out_dir else _throughputs_dir()
    lam = GRID_NM
    hdr_grid = "300.0-1150.0 nm, 0.1 nm steps, vacuum; bin means over +-0.05 nm"

    # ozone
    o3 = ozone_xsec_on_grid(ozone_path)
    np.savetxt(
        d / OZONE_FILE,
        np.column_stack([lam, o3]),
        fmt=["%.1f", "%.5e"],
        header=f"O3 absorption cross-section (cm^2 molecule^-1) at {OZONE_TEMPERATURE_K} K, Serdyuchenko et "
        f"al. 2014 / Gorshelev et al. 2014 (IUP Bremen, serdyuchenkogorshelev5digits.dat)\n"
        f"grid: {hdr_grid}; negative values clipped to 0; 0 above 1100 nm\n"
        "lam_nm sigma_cm2",
    )

    # line-by-line O2 and H2O
    nu_lo, nu_hi = 1e7 / (lam[-1] + 0.05) - 30.0, 1e7 / (lam[0] - 0.05) + 30.0
    nu = np.arange(nu_lo, nu_hi, step_cm)
    lay = layers()
    h2o_col = sum(L["h2o"]["column"] for L in lay)
    scale = pwv_ref_mm / (h2o_col * PWV_MM_PER_CM2)
    o2_lines = read_par(Path(hitran_dir) / "O2.data", s_min=0.0)
    h2o_lines = read_par(Path(hitran_dir) / "H2O.data", s_min=s_min)
    tau_o2 = lbl_tau(o2_lines, lay, "o2", nu, hapi=hapi)
    tau_h2o = lbl_tau(h2o_lines, lay, "h2o", nu, column_scale=scale, hapi=hapi)
    t_o2 = bin_mean_transmission(tau_o2, nu)
    kd = k_distribution(tau_h2o, nu)
    w = np.diff(G_EDGES)
    # CIA (smooth): bin-mean optical depth
    k_cia = o2o2_cia_k(cia_path, nu)
    n2dz = sum(L["o2o2_n2dz"] for L in lay)
    a, b = _bin_slices(nu)
    c = np.concatenate([[0.0], np.cumsum(k_cia * n2dz)])
    tau_cia = (c[b] - c[a]) / (b - a)
    np.savetxt(
        d / O2_FILE,
        np.column_stack([lam, -np.log(t_o2), tau_cia]),
        fmt=["%.1f", "%.6e", "%.6e"],
        header="O2 zenith optical depths above McDonald (2,070 m), AFGL U.S. Standard Atmosphere\n"
        "tau_lines: -ln of the bin-mean line-by-line transmission (HITRAN2024 O2 lines, Voigt)\n"
        "tau_cia: bin-mean O2-O2 collision-induced optical depth (HITRAN CIA O2-O2_2024.cia)\n"
        f"grid: {hdr_grid}\nlam_nm tau_lines tau_cia",
    )
    with open(d / H2O_FILE, "w") as f:
        f.write(
            "# H2O zenith k-distribution above McDonald (2,070 m): HITRAN2024 H2O lines (S >= "
            f"{s_min:g} cm/molecule), Voigt, AFGL U.S. Standard H2O profile scaled to the reference PWV\n"
        )
        f.write(f"# grid: {hdr_grid}\n")
        f.write("# <T>(PWV) = sum_j g_weights_j exp(-tau_j PWV / pwv_ref_mm)\n")
        f.write(f"# pwv_ref_mm = {pwv_ref_mm:g}\n")
        f.write("# g_edges = " + " ".join(f"{x:g}" for x in G_EDGES) + "\n")
        f.write("# g_weights = " + " ".join(f"{x:g}" for x in w) + "\n")
        f.write("# lam_nm tau_1 ... tau_19\n")
        for li, row in zip(lam, kd):
            f.write(f"{li:.1f} " + " ".join("0" if v == 0 else f"{v:.4e}" for v in row) + "\n")

    diag = {
        "n_o2_lines": int(o2_lines["nu"].size),
        "n_h2o_lines": int(h2o_lines["nu"].size),
        "h2o_column_afgl_mm": float(h2o_col * PWV_MM_PER_CM2),
        "o2_column_cm2": float(sum(L["o2"]["column"] for L in lay)),
        "n_fine": int(nu.size),
    }
    # accuracy checks: overlap of O2 and H2O in a bin, and the k-distribution at other PWV
    joint = bin_mean_transmission(tau_o2 + tau_h2o, nu)
    t_h2o_kd = np.exp(-kd) @ w
    diag["overlap_max_abs_dT"] = float(np.max(np.abs(joint - t_o2 * t_h2o_kd)))
    for f_ in (1.0, 0.4, 2.0, 4.0):
        exact = bin_mean_transmission(tau_h2o * f_, nu)
        approx = np.exp(-kd * f_) @ w
        diag[f"kdist_max_abs_dT_pwv_x{f_:g}"] = float(np.max(np.abs(exact - approx)))
    dropped = read_par(Path(hitran_dir) / "H2O.data")
    weak = dropped["S"] < s_min
    diag["dropped_h2o_lines"] = int(weak.sum())
    lam_weak = 1e7 / dropped["nu"][weak]
    cts = np.histogram(
        lam_weak, bins=np.append(lam - 0.05, lam[-1] + 0.05), weights=dropped["S"][weak] * h2o_col * scale
    )[0]
    width_cm = 1e7 / (lam - 0.05) - 1e7 / (lam + 0.05)
    diag["dropped_h2o_max_bin_tau"] = float(np.max(cts / width_cm))
    if diagnostics:
        np.savez_compressed(diagnostics, nu=nu[::5], tau_o2=tau_o2[::5], tau_h2o=tau_h2o[::5])
    return diag


def _cli(argv=None):
    ap = argparse.ArgumentParser(prog="python -m argus_sim.atmosphere_physical", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    b = sub.add_parser("build", help="write the transmission from the cached components (default)")
    b.add_argument("--out")
    b.add_argument("--pwv", type=float, default=DEFAULT_PWV_MM)
    b.add_argument("--ozone-du", type=float, default=DEFAULT_OZONE_DU)
    p = sub.add_parser("prepare", help="regenerate the cached components from the raw downloads")
    p.add_argument("--ozone", required=True)
    p.add_argument("--hitran-dir", required=True)
    p.add_argument("--cia", required=True)
    p.add_argument("--out-dir")
    p.add_argument("--hapi-path")
    p.add_argument("--diagnostics")
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        res = prepare(a.ozone, a.hitran_dir, a.cia, out_dir=a.out_dir, hapi_path=a.hapi_path, diagnostics=a.diagnostics)
    else:
        res = main(getattr(a, "out", None), getattr(a, "pwv", DEFAULT_PWV_MM), getattr(a, "ozone_du", DEFAULT_OZONE_DU))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    _cli()
