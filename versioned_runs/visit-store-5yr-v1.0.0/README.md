# ArgusSim visit store v1.0.0: the five-year as-delivered survey run

This record holds the visit store of the five-year baseline survey simulation of the Argus Array presented in
*ArgusSim: A Survey Simulator and Baseline Forecast for the Argus Array* (Corbett et al., in prep.; "ArgusSim I").
The store lists every exposure of the simulated survey, 2028-01-01 to 2033-01-01, that covered any position on the
sky, with its time, band, camera, airmass, throughput, field angle, seeing and background noise. From these,
[ArgusSim](https://github.com/argus-hdps/argus_sim) returns the visits to a position and the depth reached, and
draws simulated photometry for any light-curve model.

- Code: ArgusSim v1.0.0, [doi:10.5281/zenodo.24694958](https://doi.org/10.5281/zenodo.24694958). The run was made
  with argus_sim commit `a347e2f` and this store built from it with commit `df3b3af`.
- Store format: version 3, 6.68 GB, 176 files (`manifest.json` lists each with its size and SHA-256;
  `schema.json` describes every file and column).
- Run: `delivered-5yr-2028-mcd-r3`; 1,827 planned nights, of which 1,248 were observed after weather; 43,224
  ratchets (16-minute pointing blocks): 37,925 of 60 s exposures and 5,299 of 1 s exposures.

## Getting it

With ArgusSim installed (`pip install argus_sim`):

    asim data fetch visit-store-5yr-v1.0.0  # download, unpack and verify against manifest.json
    asim data path visit-store-5yr-v1.0.0   # where it was installed ($ARGUS_SIM_DATA, default ~/.cache/argus_sim)

The tool downloads the four `visit-store-5yr-v1.0.0_partNN.tar` files of this record, checks them against the record's
checksums, unpacks them into one directory and verifies every file against `manifest.json`. To do the same by hand,
download all files of the record, extract every part into one directory (`tar -xf PART -C visit-store-5yr-v1.0.0`) and
copy `manifest.json` and this README into it.

## Using it

```python
import numpy as np
from argus_sim.lightcurve import SurveyRun, bin_lightcurve

run = SurveyRun("/path/to/visit-store-5yr-v1.0.0")
vis = run.visits(150.0, 2.2, band="beta")             # every 60 s slot and camera that covered RA, Dec (deg)
lim = run.limit_mag(vis)                              # 5-sigma limiting magnitude of each slot
lc = run.inject(vis, model, rng=np.random.default_rng(1))   # model(mjd, band) -> AB mag
nightly = bin_lightcurve(lc, by="night")
depth = run.depth_map("beta", "all")                  # per-tile 5-sigma depth, whole survey or per half-year
log = run.night_log(150.0, 2.2)                       # why a night has no data there: weather, Moon or footprint
```

`run.visits_many(ra, dec)` reads many positions at once, and `run.visits_cone(...)` every position in a cone. The
tutorial notebook `notebooks/tutorial_survey_data.ipynb` in the ArgusSim repository works through these.

## Contents

| File | Size | Contents |
|------|------|----------|
| `pairs/shard_NNNN.parquet` (166) | 6.59 GB | one row per pair (below), 2.47 billion rows |
| `depth.parquet` | 70.7 MB | 5-sigma depth per tile, band and period (each half-year and the whole run) |
| `ratchets.parquet` | 10.8 MB | per-ratchet times, rotations and conditions |
| `tiles.parquet` | 2.0 MB | each tile's centre and where its rows are in `pairs/` (116,695 tiles) |
| `nights.parquet` | 0.31 MB | night summaries per band and for the two-band combination |
| `layout.parquet` | 0.05 MB | the 1,200 cameras: axes, fields and bands |
| `index.json` | 0.09 MB | metadata, zero points, provenance and build checks |
| `schema.json` | 0.03 MB | every file, column (type, unit, UCD, description) and `index.json` key; conventions; the tile system |
| `config/argussim.toml`, `config/run.sh` | | the run's configuration and the commands that made it and this store |
| `manifest.json` | | size and SHA-256 of every file above |

The unit of record is the *pair*: one tile of the sky (1,800 arcsec on a side) and one camera in one ratchet.
Within a ratchet the mounts track the sky, so all of a camera's exposures of a tile in that ratchet share the
band, airmass, throughput, field angle, seeing and background noise, evaluated at mid-ratchet. A query expands
each pair into its 60 s *slots*: one exposure each, or in 1 s ratchets sixty 1 s *frames*.

Every table is Parquet. `schema.json` lists each column's type, unit, IVOA UCD and meaning, and each Parquet file
carries the same unit and description per column, so `astropy.table.Table.read(path)` returns the columns with
their units. Reading the store needs no ArgusSim code: `tiles.parquet` locates a tile's rows in `pairs/`, and the
background noise is decoded from its 16-bit code with the constants in `index.json` (`schema.json` gives the
formula). Appendix A of ArgusSim I describes the same format.

## Conventions

- Bands: `beta` (360-526 nm) and `rho` (567-825 nm). Each camera carries one band.
- Times are MJD (UTC). A night is the integer MJD of the local noon that starts it.
- Sky tiles follow the HDPS tessellation: declination bands 0.4921875 deg apart, each cut into right-ascension
  slots of 0.4921875 deg / cos(dec), with `tanseg_id = 1440 x dec_band + ra_slot`; a tile is a 0.5 deg TAN
  projection about its centre. `schema.json` gives the full definition, enough to map any RA, Dec to its tile.
- Magnitudes are AB. The zero point of a band (`index.json`) is the photon rate through the aperture from a
  flat-f_nu source of magnitude 0 in the filter-only bandpass. The in-band QE is applied as one band-mean factor,
  and the per-visit throughput holds the optics, the atmosphere at the visit's airmass, the cloud transparency and
  the relative illumination at the source's field angle. A source with a spectrum that is not flat in f_nu
  therefore needs a colour term.
- The background noise of a visit is that of the optimal PSF-weighted flux of a point source in one exposure, and
  includes sky, read noise, dark current, seeing, image motion and the camera's PSF. Queries add the source's
  Poisson noise and, by default, a 5 mmag systematic floor in quadrature.

## The simulated survey

The Argus Array at McDonald Observatory: 1,200 telescopes of 0.28 m aperture (PlaneWave DR-280 optics) with 102
Mpix CMOS cameras (Sony IMX461), observing in 16-minute ratchets with 60 s exposures (1 s in bright time), in the band layout
`A170r_1200_bands_alt5_2026-11-06`.

- PSFs drawn from a representative distribution: a tolerancing Monte Carlo of the optics in the "as delivered"
  scenario (no realignment after assembly). Each camera is given one simulated unit; these are not linked to the
  actual telescopes. Image motion from chromatic refraction, tracking, jitter, polar misalignment and flexure is
  added.
- Seeing from the HET DIMM record (2004-2026) with per-night and within-night variation, plus enclosure and window
  seeing; clear-night fractions from 19 years of archival McDonald weather records, and gray cloud extinction per
  ratchet; solar activity for the airglow; 2% random
  per-ratchet camera downtime.
- The sky: scattered moonlight, zodiacal light, airglow, integrated starlight and artificial light, and the
  McDonald atmosphere, from public inputs.

ArgusSim I describes each of these.

## Reproducing the run

`config/argussim.toml` is the run's configuration and `config/run.sh` the commands that made the run and this
store; the same files are in the ArgusSim repository under `versioned_runs/visit-store-5yr-v1.0.0/`. The relative
illumination and enclosure-seeing tables the configuration names ship with ArgusSim. The PSF tables drawn for the
run are not distributed, so its exact values cannot be repeated from public inputs; `psf_assignment_path =
"sample"` runs the same survey with six representative PSF tables shipped with ArgusSim instead.

## License and citing

The data are released under the Creative Commons Attribution 4.0 International license (CC BY 4.0); ArgusSim is
MIT-licensed. Please cite ArgusSim I (Corbett et al., in prep.) and this record (doi:10.5281/zenodo.24738336).
