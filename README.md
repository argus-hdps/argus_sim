# ArgusSim

ArgusSim simulates the planned survey of the Argus Array, including telescope pointings, error budgets, accumulated sky coverage, and window functions. It models the sky background
from the atmosphere, Moon, airglow, zodiacal light and blended starlight, the throughput of the survey bands, the delivered
PSF with seeing, and the pointing pattern and sky coverage of the Array its planned 5-year survey.

The package has two parts:

- Survey simulation (`argus_sim.Survey`, `argus_sim.survey_driver`) runs the Array over a span of nights with
  weather and the Moon, and records every (sky tile, telescope) pair each exposure covered, with its background noise,
  time span, seeing and transparency.
- The visit store is a compact, query-ordered copy of a survey run that can be read from a local directory or an S3
  bucket and used for survey forecast analysis and light curve simulation. `argus_sim.lightcurve` builds and reads it:
  it returns every visit of a sky position, per-tile depth maps and nightly summaries, and can draw simulated
  photometry for any light-curve model.

Most science users will only need the second part and the most recent published visit store of an ArgusSim five-year run
(`visit-store-5yr-v1.0.0`, [doi:10.5281/zenodo.24738336](https://doi.org/10.5281/zenodo.24738336); see *Data products*).

## Installation

ArgusSim needs Python 3.10 or later. From a clone of this repository:

```
pip install .
```

or, for development or with a reproducible lock file, with [uv](https://docs.astral.sh/uv/):

```
uv sync
```

The base install does not include CuPy or require a local GPU. Reading a visit store and light curve simulation runs on
the CPU, and so does the survey simulator, which uses NumPy when CuPy or a CUDA device is missing (though this will be extremely slow for reasonable length survey spans). Full survey
simulations are much faster on an NVIDIA GPU: install the optional CuPy dependency with `pip install ".[gpu]"` or
`uv sync --extra gpu` if you are generating a custom survey run.

## Quick start

Light curves from the five-year ArgusSim I run (fetch it first with `asim data fetch visit-store-5yr-v1.0.0`):

```python
import numpy as np
from argus_sim.datasets import dataset_path
from argus_sim.lightcurve import SurveyRun, bin_lightcurve

run = SurveyRun(dataset_path("visit-store-5yr-v1.0.0"))
vis = run.visits(150.0, 2.2, band="beta") # every 60-s slot and telescope that covered the position RA, Dec in decimal deg
print(len(vis), "visits")


def rr_lyrae(mjd, band, P=0.5672, mean=16.5, amp=0.8):
    ph = (mjd / P) % 1.0
    shape = np.where(ph < 0.15, ph / 0.15, 1.0 - (ph - 0.15) / 0.85)
    return mean + amp / 2 - amp * shape


lc = run.inject(vis, rr_lyrae, rng=np.random.default_rng(1))   # one simulated measurement per slot
nightly = bin_lightcurve(lc, by="night")
```

A model can be any function of `mjd` and `band` that returns expected AB magnitudes. `run.depth_map(band, period)` gives the depth
of every sky tile for the whole survey or each half-year, and `run.night_log(ra, dec)` says why a night has no data at
a position (weather, Moon, or outside the footprint). A store can also be read from S3: to pass credentials or an endpoint, use
`SurveyRun(uri, storage_options={...})` with the keyword arguments of `pyarrow.fs.S3FileSystem`.

`argus_sim.lightcurve.models` wraps models from other packages as `inject` models:

```python
from argus_sim.lightcurve.models import from_mulens, from_sncosmo

lc = run.inject(vis, from_sncosmo(sncosmo.Model("salt2")), rng=rng)      # sncosmo (and redback) through the Argus bandpasses
event = MulensModel.Model({"t_0": 2462700.0, "u_0": 0.05, "t_E": 25.0, "pi_E_N": 0.1, "pi_E_E": -0.05})
lc = run.inject(vis, from_mulens(event, baseline={"beta": 17.8, "rho": 17.1}, source_fraction=0.8), rng=rng)
```

`from_mulens` turns MulensModel's magnification into magnitudes from the unlensed baseline and the source's share of
it in each band, reads epochs as full HJD (taking the position from the visits), and averages the flux over each
exposure. It needs `pip install ".[mulens]"`.

A run made with `atm_variation = true` in the `[observatory]` section of the configuration (off by default) draws the
aerosol, water vapour and ozone of every ratchet from a simple climatology (`argus_sim.atmosphere_model`), scales the
throughput by it, and records it in the visit store as `atm_*` columns.

For a source of known spectrum, `run.inject(vis, model, rng=rng, sed=4000.0, sed_band="beta")` (a blackbody
temperature, or a callable f_nu(wavelength_nm)) evaluates the model only in `sed_band` and gives the other bands the
spectrum's colours through the full system response (filter, detector QE and the optics curve). It also applies the
source's atmospheric colour term per visit: the difference between its extinction and that of the flat-f_nu source the
zero points assume, at the visit's `atm_*` state, or at the default state for a store without them. Without `sed`, the
model gives the magnitude in every band, in the natural system (AB through filter x QE x optics), and the source is
treated as flat in f_nu through the atmosphere: for a 3,500 K star that drops a colour term of -40 mmag in beta at
airmass 1 and -77 mmag at airmass 2.


## Tutorials

The notebooks in `notebooks/` are written as tutorials:

- `tutorial_survey_data.ipynb`: reading the visit store, depth over time and across the sky, the exposure history of a
  position, and injecting variable-star, supernova and kilonova models (sncosmo, and redback, which is installed
  separately).
- `tutorial_depth_calculation.ipynb`: the 5-sigma depth of one exposure from throughput, sky, PSF and noise, checked
  against the five-year run.

## Command line

`asim defaults` writes the default settings to `argussim.toml` in the current directory. On import, ArgusSim reads
the first TOML file in the working directory that parses as a configuration, so editing that file changes the
instrument, site or survey parameters. `asim survey` runs the survey simulator over a span of nights, and
`asim survey --help` lists its options. To build a visit store from a survey run directory:

```
python -m argus_sim.lightcurve build RUN_DIR --out STORE
```

## Data products

The visit store of the ArgusSim I survey run is on Zenodo, not in the package. `asim data` downloads, unpacks
and verifies it (against the product's sha256 manifest) into `$ARGUS_SIM_DATA`, by default
`~/.cache/argus_sim`:

```
asim data list                          # registered products and whether they are installed
asim data fetch visit-store-5yr-v1.0.0  # visit store v1.0.0 of the five-year run (6.7 GB)
asim data path visit-store-5yr-v1.0.0   # where it is installed
```

A fetched store opens with `argus_sim.lightcurve.SurveyRun(path)`. For per-telescope PSFs,
`telescope.psf_assignment_path = "sample"` draws the OTAs' tables from six representative ones shipped with the
package (`src/argus_sim/data/psf_sample/PROVENANCE.md`).

`versioned_runs/` holds the configuration and commands of each published run: `versioned_runs/visit-store-5yr-v1.0.0/`
made the v1.0.0 store, which carries the same files under `config/`. The run's relative illumination and enclosure
seeing ship in `argus_sim/data` (`optics/`, `site/`). The PSFs for the versioned runs are drawn from a representative distribution of tolerancing Monte Carlo units, rather than specific physical telescopes.

The store is built with Parquet throughout; `schema.json` in each store lists every file and column with its type, unit, IVOA
UCD and meaning, the `index.json` keys, the conventions and the sky-tile definition, so it can be read without
ArgusSim. The data are CC BY 4.0. `CITATION.cff` says how to cite the code and the data.

## License

MIT; see `LICENSE`. Copyright (c) 2026 The University of North Carolina at Chapel Hill.
