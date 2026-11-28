"""McDonald Observatory zenith transmission: the Cerro Pachon MODTRAN profile adjusted to McDonald.

The bundled MODTRAN zenith transmission is computed for Cerro Pachon (2,715 m).  McDonald (2,070 m) has a higher
surface pressure and its own aerosol load.  The adjusted optical depth is

    tau_McD(lam) = tau_Pachon(lam)
                   + tau_R(lam) (P_McD - P_Pachon) / P0          Rayleigh, scaled by surface pressure
                   + tau_O2(lam) (P_McD / P_Pachon - 1)           O2 B and A bands, column scaled by pressure
                   + D (lam / 550 nm)^-N                          aerosol correction

with tau_R the Hansen & Travis (1974) sea-level Rayleigh optical depth, P from the ISA at each site's altitude,
tau_O2 the line part of the Pachon profile in the O2 B (686-695 nm) and A (757-772 nm) windows above a linear
continuum, and (D, N) fitted so the profile reproduces the 20-yr (1960-1980) McDonald mean extinction of Angione &
de Vaucouleurs (1986, Table II) at the data's isophotal wavelengths (u 365, b 435, v 548 nm), weighted by the
nightly scatter.  Ozone and water vapour keep the Pachon profile's shape and column.

    python -m argus_sim.atmosphere            # writes data/throughputs/mcdonald_adjusted_atm.txt
"""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path

import numpy as np

P0_MB = 1013.25
PACHON_ALT_M = 2715.0
MCDONALD_ALT_M = 2070.0
# Angione & de Vaucouleurs (1986, PASP 98, 1201), Table II (1960-1980, all data): mean k and nightly s.d.
# (mag/airmass), at the isophotal wavelengths of their section 2.
ANGIONE_1986 = {
    "u": {"lam_nm": 365.0, "k": 0.568, "sd": 0.049},
    "b": {"lam_nm": 435.0, "k": 0.291, "sd": 0.037},
    "v": {"lam_nm": 548.0, "k": 0.172, "sd": 0.031},
}
O2_WINDOWS_NM = ((686.0, 695.0), (757.0, 772.0))
MAG_PER_TAU = 2.5 / np.log(10.0)


def rayleigh_tau(lam_nm, pressure_mb: float = P0_MB):
    """Rayleigh optical depth at ``pressure_mb`` (Hansen & Travis 1974, eq. 2.29, scaled by pressure)."""
    lu = np.asarray(lam_nm, np.float64) / 1e3
    return 0.008569 * lu**-4 * (1 + 0.0113 * lu**-2 + 0.00013 * lu**-4) * pressure_mb / P0_MB


def isa_pressure_mb(alt_m: float) -> float:
    """International Standard Atmosphere surface pressure at ``alt_m``."""
    return P0_MB * (1 - 2.25577e-5 * alt_m) ** 5.25588


def o2_line_tau(lam_nm, tau, windows=O2_WINDOWS_NM):
    """Line part of ``tau`` in the O2 windows: tau minus a straight continuum between each window's edges."""
    lam = np.asarray(lam_nm, np.float64)
    out = np.zeros_like(tau)
    for lo, hi in windows:
        s = (lam >= lo) & (lam <= hi)
        t_lo, t_hi = np.interp(lo, lam, tau), np.interp(hi, lam, tau)
        cont = t_lo + (t_hi - t_lo) * (lam[s] - lo) / (hi - lo)
        out[s] = np.maximum(tau[s] - cont, 0.0)
    return out


def adjust_to_mcdonald(lam_nm, transmission, alt_m: float = MCDONALD_ALT_M, ref_alt_m: float = PACHON_ALT_M,
                       anchors=ANGIONE_1986):
    """Return the adjusted zenith transmission and the fit: (T_McD, {"D", "N", "residuals", "pressure_mb"}).

    ``lam_nm``, ``transmission``: the reference (Pachon) zenith profile.  See the module docstring.
    """
    from scipy.optimize import curve_fit

    lam = np.asarray(lam_nm, np.float64)
    T = np.clip(np.asarray(transmission, np.float64), 1e-12, 1.0)
    tau = -np.log(T)
    p_ref, p_site = isa_pressure_mb(ref_alt_m), isa_pressure_mb(alt_m)
    tau1 = tau + rayleigh_tau(lam, p_site - p_ref) + o2_line_tau(lam, tau) * (p_site / p_ref - 1.0)
    lam_a = np.array([a["lam_nm"] for a in anchors.values()])
    k_a = np.array([a["k"] for a in anchors.values()])
    sd_a = np.array([a["sd"] for a in anchors.values()])
    k1 = MAG_PER_TAU * np.interp(lam_a, lam, tau1)

    def model(x, D, N):
        return k1 + MAG_PER_TAU * D * (x / 550.0) ** -N

    (D, N), _ = curve_fit(model, lam_a, k_a, p0=(-0.02, 1.0), sigma=sd_a)
    tau_site = tau1 + D * (lam / 550.0) ** -N
    if np.any(tau_site < rayleigh_tau(lam, p_site) - 1e-9):
        raise ValueError("adjusted optical depth falls below the site's Rayleigh optical depth")
    resid = {f: float(k - m) for f, k, m in zip(anchors, k_a, model(lam_a, D, N))}
    return np.exp(-tau_site), {"D": float(D), "N": float(N), "residuals": resid,
                               "pressure_mb": {"reference": p_ref, "site": p_site}}


def main(out: str | None = None) -> dict:
    """Write the McDonald-adjusted profile next to the Pachon one and return the fit."""
    d = Path(str(files("argus_sim").joinpath("data", "throughputs")))
    ref = np.loadtxt(d / "pachon_modtran_atm_aerosols.txt", skiprows=1)
    T, fit = adjust_to_mcdonald(ref[:, 0], ref[:, 1])
    path = Path(out) if out else d / "mcdonald_adjusted_atm.txt"
    with open(path, "w") as f:
        f.write("Wavelength(nm)  Throughput(0-1)\n")
        for lam, t in zip(ref[:, 0], T):
            f.write(f"{lam:.1f} {t:.11f}\n")
    return fit


if __name__ == "__main__":
    import json

    print(json.dumps(main(), indent=1))
