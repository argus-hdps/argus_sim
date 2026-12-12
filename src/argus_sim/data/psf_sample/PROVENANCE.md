# Packaged sample of per-telescope PSF tables

Six per-telescope PSF tables, enough to run the per-OTA PSF path without downloading anything
(`telescope.psf_assignment_path = "sample"`, or `asim psf-tables make LAYOUT sample OUT.csv`) and for the tests.

## Source

Tolerancing Monte Carlo of the PlaneWave DR-280 optics, "as delivered" scenario (no realignment after assembly),
representative subset: the 1,259 simulated units whose EE50 distribution matches the vendor's acceptance
measurements. Each table is one unit's optics-only PSF at 28 sensor positions per band (drawn per unit, seed-fixed;
`THETA`, `X_MM`, `Y_MM`), for `beta` and `rho`: focus at one field-average setting per band with the sensor
tilt-aligned, weighted over wavelength by filter x QE x atmosphere at airmass 1.15 for a flat-f_nu source,
including the mirror ripple as a smooth scattered-light component. Not included: seeing, image motion, chromatic
refraction, pixel response and the vendor test rig's blur. `ee50_trialNNNNN.csv` gives each row's EE50 diameter
(`target_um`).

## Selection

The units nearest the 1/12, 3/12, ..., 11/12 quantiles of the per-unit mean EE50 over all 56 rows (median of the
set 7.10 um; 5-95%: 6.15-8.67 um):

| trial | mean EE50 (um) | quantile |
|-------|----------------|----------|
| 1067  | 6.29           | 1/12     |
| 1419  | 6.67           | 3/12     |
| 957   | 6.96           | 5/12     |
| 193   | 7.28           | 7/12     |
| 273   | 7.64           | 9/12     |
| 1339  | 8.35           | 11/12    |

## Reduction

The originals sample the PSF 8 times per 3.76 um pixel on 320 x 320 samples (23 MB each). The packaged copies are
binned 2 x 2 (OVERSAMP 4) and cropped to the central 120 x 120 samples (30 pixels), 3.2 MB each:

    asim psf-tables bin psf_trialNNNNN.fits ... --out data/psf_sample --factor 2 --npix 120

Binning sums whole blocks and the crop removes whole pixels from each side, so pixel phases are unchanged. Against the
originals, the survey's sharpness (seeing 0.4-4.0 arcsec, the four pixel phases, all 336 band x position rows) differs
by at most 0.0033 mag in sky-limited depth (median 0.0008), and by at most 0.0003 mag at 0.8-1.6 arcsec seeing;
with the image-motion blur grid, by at most 0.0023 mag. Binning to OVERSAMP 2 instead would cost up to 0.055 mag at
0.4 arcsec seeing.
