# Throughput Data Provenance

All wavelengths are in nm unless noted. Files with wavelengths in Angstrom
are converted to nm at load time in `throughput.py` or `spectral_sky.py`.

## Detector

| File | Description | Units | Source |
|------|-------------|-------|--------|
| `imx455_qe.csv` | Sony IMX455 quantum efficiency | nm, fraction 0–1 | Digitized from Sony IMX455 datasheet |

## Optics

| File | Description | Units | Source |
|------|-------------|-------|--------|
| `optics_throughput.csv` | Total transmission of the PlaneWave DR-280 optics: corrector, sensor window and both mirror reflections | nm, fraction 0–1 | Combined from manufacturer glass transmission data and PlaneWave mirror reflectivity |

The survey integrates this curve in the signal efficiency and the sky (`spectral_sky.build_band_params`,
`SpectralSky`). Its band averages (`throughput.OPTICS_EFFICIENCY`, weighted by the filter x QE x atmosphere photon
rate at airmass 1.15) are kept as summaries.

## Atmosphere

| File | Description | Units | Source |
|------|-------------|-------|--------|
| `pachon_modtran_atm_aerosols.txt` | Atmospheric transmission at AM=1.0 | nm, fraction 0–1 | Gemini Observatory MODTRAN model for Cerro Pachon (zenith) |
| `mcdonald_adjusted_atm.txt` | Atmospheric transmission at AM=1.0, McDonald | nm, fraction 0–1 | The Pachon profile adjusted to McDonald by `python -m argus_sim.atmosphere`: Rayleigh (Hansen & Travis 1974) and O2 bands scaled to the ISA surface pressure at 2,070 m, plus an aerosol correction D (lambda/550 nm)^-N fitted to the 1960–1980 McDonald u, b, v means of Angione & de Vaucouleurs (1986, Table II) |

| `mcdonald_physical_atm.txt` | Atmospheric transmission at AM=1.0, McDonald, no MODTRAN | nm (vacuum), fraction 0–1 | Built by `python -m argus_sim.atmosphere_physical` from the three component files below: Rayleigh (Hansen & Travis 1974) at the ISA pressure at 2,070 m (788.1 mb) + ozone + O2 + H2O + an aerosol D (lambda/550 nm)^-N fitted to the Angione & de Vaucouleurs (1986, Table II) McDonald u, b, v means (D = 0.0508, N = 1.81; residuals +0.007, −0.009, +0.004 mag) |
| `atm_o3_xsec_serdyuchenko_223K.txt` | O3 cross-section, 0.1 nm bin means | nm, cm² molecule⁻¹ | Serdyuchenko et al. 2014 / Gorshelev et al. 2014 (AMT 7, 625 and 609), 223 K column |
| `atm_o2_tau_mcdonald.txt` | O2 line and O2–O2 CIA zenith optical depths above 2,070 m | nm, tau | Line-by-line from HITRAN2024 O2 lines; CIA from HITRAN `O2-O2_2024.cia` |
| `atm_h2o_kdist_mcdonald.txt` | H2O zenith k-distribution (19 g-intervals per 0.1 nm bin) at PWV_ref = 5 mm | nm, tau | Line-by-line from HITRAN2024 H2O lines |

`observatory.atmosphere_file` selects the profile (default: Pachon).

### Physical McDonald profile (`atmosphere_physical.py`)

Model: tau = tau_Rayleigh + sigma_O3 N_O3 + tau_O2 + tau_O2O2 + tau_H2O(PWV) + D (lambda/550 nm)^-N, T = exp(−tau),
vacuum wavelengths on the 300.0–1150.0 nm, 0.1 nm grid of the other profiles. The aerosol is fitted at the default
PWV and ozone column; changing either at build time (`build --pwv`, `--ozone-du`) changes only that component.

Line-by-line method: Voigt profiles (`scipy.special.wofz`) on a 0.004 cm⁻¹ grid over 8,665–33,370 cm⁻¹; 22
Curtis–Godson layers from 2.07 to 120 km of the AFGL U.S. Standard Atmosphere (Anderson et al. 1986,
AFGL-TR-86-0110; H2O up to 20 km); line strengths scaled to layer temperature with TIPS-2025 partition sums (HAPI
1.3.0.0); air and self broadening with (296/T)^n_air, air pressure shifts; per-line wing cut set by a wing optical
depth of 1e-7, between 1 and 25 cm⁻¹. H2O lines with S < 1e-29 cm molecule⁻¹ (96,015 of 248,121) are dropped
(their summed optical depth is < 1e-6 in every bin); all 1,290 O2 lines are kept. Each 0.1 nm bin stores the mean
of the transmission, not of tau. Checks from the build: the O2 x H2O product differs from the joint bin mean by
≤ 1.4e-3 in T; the H2O k-distribution is exact at the reference PWV and within 4e-3 (0.4x), 2e-3 (2x) and 3e-3
(4x) in T of a direct line-by-line bin mean. Not included: H2O continuum (MT_CKD), O2–N2 CIA, NO2, line mixing.

Assumptions:
- PWV = 5 mm at the zenith (a parameter). There is no published McDonald series to hand. The median
  line-of-sight PWV of the Mayall z-band Legacy Survey exposures at Kitt Peak (2,096 m, 32° N; GPS, 2016–2018) is
  4.8 mm (Wood-Vasey et al. 2022, AJ 163, 283). Kitt Peak monthly means span 4–27 mm (Wallace & Livingston 1984,
  PASP 96, 182). The AFGL U.S. Standard H2O column above 2,070 m is 5.5 mm.
- Ozone = 300 DU, from the TOMS 1978–1982 time-mean map, where the 300 DU contour runs near 30° N over west Texas
  (Bowman & Krueger 1985, JGR 90, 7967, Fig. 3). The cross-section is the 223 K column.
- P, T and the H2O profile shape are from the AFGL U.S. Standard Atmosphere, with O2 at a volume mixing ratio of
  0.20946.

Raw inputs (not shipped; `prepare` regenerates the component files from them):

| Input | URL / version | Terms |
|-------|---------------|-------|
| O3 cross-sections, `serdyuchenkogorshelev5digits.dat` (file dated 05.03.2012; sha256 `4dfbf021…7092`) | https://www.iup.uni-bremen.de/gruppen/molspec/downloads/serdyuchenkogorshelev5digits.dat (IUP Bremen MolSpec, Serdyuchenko, Gorshelev, Weber, Chehade & Burrows) | Publicly downloadable. The page states no licence; it asks users to cite Serdyuchenko et al. 2014 and Gorshelev et al. 2014 (AMT 7, 625; 7, 609). |
| H2O (isotopologues 1–7) and O2 (1–3) lines, 8,600–33,400 cm⁻¹ | HITRANonline via HAPI `fetch_by_ids` (`hitran-api` 1.3.0.0), retrieved 2026-11-28; the server holds the HITRAN2024 edition | HITRAN is free of charge (hitran.org FAQ). Citation: Gordon et al. 2026, JQSRT 353, 109807 (HITRAN2024); the HITRAN2020 paper is Gordon et al. 2022, JQSRT 277, 107949. HAPI: MIT licence (Kochanov et al. 2016, JQSRT 177, 15). |
| O2–O2 CIA, `O2-O2_2024.cia` (sha256 `0146acfe…4961`) | https://hitran.org/data/CIA/main/O2-O2_2024.cia. The temperature set nearest 250 K is used from each of: Karman et al. 2018, Spiering & van der Zande 2012, Tran et al. 2006 (A band), Spiering et al. 2011 (B band), Thalman & Volkamer 2013 (< 20,000 cm⁻¹) and Finkenzeller & Volkamer 2022 (≥ 20,000 cm⁻¹) | Same HITRAN terms. Cite Terragni et al. 2025, JQSRT 347, 109631. |
| AFGL U.S. Standard profile | Anderson et al. 1986, AFGL-TR-86-0110 (a U.S. Government report). Values were transcribed into `AFGL_US76` from libRadtran 2.0.6 `data/atmmod/afglus.dat` | The tabulated values are a U.S. Government work. No libRadtran (GPL) code is used. |

Licence caveat: no explicit licence was found for the Bremen ozone set. Redistributing the 0.1 nm resampled
cross-section with attribution matches common practice, but it is not an explicit grant.

## Optics

The band-averaged optics efficiency per filter, `OPTICS_EFFICIENCY` in `throughput.py` (no file), summarises the
curve; runs made before the survey integrated the curve itself used it in its place. Each value is the optics transmission averaged over that filter's photon-rate response (filter x
detector QE x atmosphere at airmass 1.15, the typical survey airmass), which is the weighting
`spectral_sky.build_band_params` uses for the signal. The beta and rho values (0.785, 0.835) were recomputed for the
beam-averaged curves below with the same optics transmission curve as before.

## Filters

The two Argus survey bands, Chroma Technology bandpass filters. Both start from the vendor's theoretical (design)
curve at normal incidence. Each is then averaged over the converging telescope beam: per-angle edge shifts from the
vendor's coating tables, averaged over the angles of incidence at the filter and over the sensor, unpolarised. Filter
only: optics, QE and atmosphere are applied separately.

| File | Band | Filter | Units | Source |
|------|------|--------|-------|--------|
| `argus_beta_ct446.csv` | `beta` | Chroma CT446-162bp | nm, fraction 0–1 | Vendor theoretical curve, averaged over the beam |
| `argus_rho_ct699.csv` | `rho` | Chroma CT699-259bp | nm, fraction 0–1 | Vendor theoretical curve, averaged over the beam |

Older versions called beta `g` (the collimated CT446-162 curve, `argus_g.csv`) and modelled rho as an idealised
560–825 nm box; they also carried the unused `A`, `r`, `i`, `r+i`, `i+z` and `r+i+z` filters. Those bands and files
are removed. Survey runs and visit stores written by older versions still say `g`; readers translate it to `beta`
(`throughput.canonical_band`).

## Reference Filters

| File | Description | Units | Source |
|------|-------------|-------|--------|
| `GCPD_Johnson.V.dat` | Johnson V bandpass | Angstroms (÷10 at load), fraction 0–1 | General Catalogue of Photometric Data |
| `Cameras_SQM.CM500.dat` | Sky Quality Meter spectral response | Angstroms (÷10 at load), fraction 0–1 | Unihedron SQM CM500 photocell response |

## Sky Templates

### Per-Component Sky Templates (ESO SkyCalc)

Generated 2026-02-25 with the
`skycalc_ipy` Python interface to the ESO SkyCalc service (Noll+ 2012,
A&A 543, A92; Jones+ 2013, A&A 560, A91).

Common query parameters: wavelength range 300–1100 nm (output in
Angstroms 3000–11000), fixed step 0.1 nm, vacuum wavelengths, airmass 1.2,
no thermal emission.

Only the spectral shape of each template matters. `SpectralSky` normalises
each template in the V band to give e⁻/s/arcsec² per S_10 unit, so the
absolute flux level cancels.

| File | Description | Units | Component flags | Extra parameters |
|------|-------------|-------|-----------------|------------------|
| `airglow_spectrum.csv` | Airglow emission (lower atmosphere + upper atmosphere + airglow continuum) | Angstroms, ph/s/um/arcsec²/m² | `incl_loweratm=Y`, `incl_upperatm=Y`, `incl_airglow=Y` | |
| `zodiacal_spectrum.csv` | Zodiacal light at ecliptic pole | Angstroms, ph/s/um/arcsec²/m² | `incl_zodiacal=Y` | `ecl_lon=135`, `ecl_lat=90` |
| `starlight_spectrum.csv` | Integrated unresolved starlight | Angstroms, ph/s/um/arcsec²/m² | `incl_starlight=Y` | |
| `moonlight_spectrum.csv` | Scattered moonlight (Rayleigh + Mie) | Angstroms, ph/s/um/arcsec²/m² | `incl_moon=Y` | `moon_sun_sep=90`, `moon_target_sep=45`, `moon_alt=45`, `moon_earth_dist=1.0` |

The moonlight template uses a reference geometry (quarter moon, 45° separation).
Its spectral shape depends only weakly on the geometry: the Rayleigh/Mie ratio
shifts slightly, a second-order colour change. The brightness comes from the
S_10 value of `Observatory.sky_components_at`.
