"""The visit store's file and column definitions, the single source of its Parquet metadata and ``schema.json``.

Every Parquet file of a store carries, per column, the field metadata ``unit`` (VOUnit; empty when dimensionless),
``ucd`` (IVOA UCD 1+; empty when none fits) and ``description``, and, per file, the ``table_meta_yaml`` key that
astropy's Parquet reader uses, so ``astropy.table.Table.read(path)`` returns columns with units and descriptions.
``schema.json`` in the store root holds the same definitions with the conventions, the tile system and the
``index.json`` keys, so the store can be read without this package.
"""

from __future__ import annotations

import dataclasses
import json
import os

import numpy as np
import pyarrow as pa

from .. import skymap_shim as sh

SCHEMA_FILE = "schema.json"


@dataclasses.dataclass(frozen=True)
class Column:
    """One column: name, Arrow type, unit (VOUnit), UCD and description."""

    name: str
    type: pa.DataType
    unit: str = ""
    ucd: str = ""
    description: str = ""


def _rot_columns(prefix: str, when: str) -> list[Column]:
    return [
        Column(
            f"{prefix}_{i}{j}",
            pa.float64(),
            "",
            "",
            f"element [{i}, {j}] (row {i}, column {j}) of the 3x3 rotation taking an ICRS unit vector (x, y, z) to "
            f"the array frame (north, east, up) {when}: v_array = R @ v_icrs",
        )
        for i in range(3)
        for j in range(3)
    ]


def _xyz(prefix: str, what: str) -> list[Column]:
    return [
        Column(f"{prefix}_{a}", pa.float64(), "", "", f"{a}-component of {what}, in the array frame (north, east, up)")
        for a in ("north", "east", "up")
    ]


PAIRS = [
    Column("ratchet", pa.int32(), "", "meta.id", "ratchet number; key into ratchets.parquet"),
    Column("tel_id", pa.int16(), "", "meta.id;instr", "camera (OTA) id; key into layout.parquet"),
    Column(
        "partial",
        pa.bool_(),
        "",
        "meta.code",
        "true when the camera's field covers only part of the tile; the covered minipixes are recomputed from the "
        "ratchet rotation and the camera's field (layout.parquet)",
    ),
    Column(
        "sigma_bkg_q",
        pa.uint16(),
        "",
        "meta.code",
        "16-bit log code c of sigma_bkg_e, the per-exposure noise (electrons) of an optimal PSF-weighted point-source "
        "flux from background, read noise and dark current: sigma_bkg_e = exp(ln_min + c * ln_step), constants in "
        "index.json quantisation.sigma_bkg_e",
    ),
]

DEPTH = [
    Column("band", pa.string(), "", "instr.bandpass", "band name"),
    Column("period", pa.string(), "", "time.interval", 'half-year label ("2028H1": January to June) or "all"'),
    Column("tanseg_id", pa.int32(), "", "meta.id", "tile id (schema.json tile_system); key into tiles.parquet"),
    Column("ra", pa.float64(), "deg", "pos.eq.ra;meta.main", "right ascension (ICRS) of the tile centre"),
    Column("dec", pa.float64(), "deg", "pos.eq.dec;meta.main", "declination (ICRS) of the tile centre"),
    Column(
        "limmag",
        pa.float32(),
        "mag",
        "phot.mag;stat.max",
        "point-source detection limit (AB, nsigma of index.json depth) of the stack of every exposure in the band "
        "and period, median over the tile's owned minipixes that were covered; NaN when none was",
    ),
    Column(
        "covered_fraction",
        pa.float32(),
        "",
        "obs.coverage",
        "fraction of the tile's owned minipixes covered in the band and period",
    ),
    Column("n_nights", pa.int32(), "", "meta.number", "nights with at least one pair of the tile"),
    Column(
        "n_slots_60",
        pa.int64(),
        "",
        "meta.number",
        "60-s slots of 60 s exposures, summed over the tile's (camera, ratchet) pairs",
    ),
    Column(
        "n_slots_1",
        pa.int64(),
        "",
        "meta.number",
        "60-s slots of 1 s frames (fast cadence), summed over the tile's (camera, ratchet) pairs",
    ),
    Column("n_frames", pa.int64(), "", "meta.number", "exposures (60 s or 1 s), summed over the tile's pairs"),
]

_N_OBS = "exposures (60 s exposures plus 1 s frames) covering the minipix in the night"
NIGHTS = [
    Column("night", pa.int64(), "d", "time.epoch", "night label: the integer MJD of the local noon that starts it"),
    Column("mjd_min", pa.float64(), "d", "time.start", "MJD (UTC) of the first exposure of the night's first ratchet"),
    Column("mjd_max", pa.float64(), "d", "time.end", "MJD (UTC) of the first exposure of the night's last ratchet"),
    Column(
        "band",
        pa.string(),
        "",
        "instr.bandpass",
        'band name, or "comb" for the matched two-band stack of a flat-f_nu (AB colour 0) source',
    ),
    Column("n_minipix", pa.int64(), "", "meta.number", "owned minipixes covered in the night"),
    Column("area_deg2", pa.float64(), "deg2", "phys.angArea", "sky area of the owned minipixes covered"),
    Column("median_limmag", pa.float64(), "mag", "phot.mag;stat.median", "median nightly-stack limit (AB) per minipix"),
    Column("p16_limmag", pa.float64(), "mag", "phot.mag", "16th percentile of the nightly-stack limit (AB)"),
    Column("p84_limmag", pa.float64(), "mag", "phot.mag", "84th percentile of the nightly-stack limit (AB)"),
    Column("median_n_obs", pa.float64(), "", "meta.number;stat.median", f"median {_N_OBS}"),
    Column("mean_n_obs", pa.float64(), "", "meta.number;stat.mean", f"mean {_N_OBS}"),
    Column(
        "median_n_obs_base", pa.float64(), "", "meta.number;stat.median", "median 60 s exposures covering the minipix"
    ),
    Column(
        "median_n_obs_fast",
        pa.float64(),
        "",
        "meta.number;stat.median",
        "median 1 s frames covering the minipix, in units of the run's fast_unit",
    ),
    Column("n_ratchets", pa.int64(), "", "meta.number", "ratchets observed in the night"),
    Column("moon_frac_min", pa.float64(), "", "", "smallest illuminated fraction of the Moon at a ratchet"),
    Column("moon_frac_median", pa.float64(), "", "", "median illuminated fraction of the Moon over the ratchets"),
    Column("moon_frac_max", pa.float64(), "", "", "largest illuminated fraction of the Moon at a ratchet"),
    Column("n_fast_ratchets", pa.int64(), "", "meta.number", "ratchets at the 1 s (bright-time) cadence"),
    Column(
        "swap",
        pa.float64(),
        "",
        "",
        "on a sample of tiles, fraction of minipix ratchet-to-ratchet transitions (covered in both) whose band set "
        "changed from beta only to rho only or back",
    ),
    Column(
        "swap_single_band",
        pa.float64(),
        "",
        "",
        "as swap, over the transitions where each ratchet covered the minipix in one band only",
    ),
    Column(
        "seam_pointings",
        pa.float64(),
        "",
        "",
        "on a sample of tiles, fraction of covered (ratchet, minipix) pointings seen in both bands in the ratchet",
    ),
    Column(
        "both_bands_in_night",
        pa.float64(),
        "",
        "",
        "fraction of the minipixes covered in the night that were seen in both bands",
    ),
    Column(
        "same_band_looks_ge2",
        pa.float64(),
        "",
        "",
        "on a sample of tiles, fraction of covered (ratchet, minipix) pointings seen by two or more cameras of one band",
    ),
    Column(
        "southern_edge_cirs_min",
        pa.float64(),
        "deg",
        "pos.eq.dec;stat.min",
        "southernmost covered minipix declination, of date (CIRS), over the night's ratchets: smallest",
    ),
    Column(
        "southern_edge_cirs_max",
        pa.float64(),
        "deg",
        "pos.eq.dec;stat.max",
        "southernmost covered minipix declination, of date (CIRS), over the night's ratchets: largest",
    ),
]

TILES = [
    Column("tanseg_id", pa.int32(), "", "meta.id;meta.main", "tile id (schema.json tile_system)"),
    Column("ra_center", pa.float64(), "deg", "pos.eq.ra", "right ascension (ICRS) of the tile centre"),
    Column("dec_center", pa.float64(), "deg", "pos.eq.dec", "declination (ICRS) of the tile centre"),
    Column("shard", pa.int32(), "", "meta.id", "pairs/shard_NNNN.parquet holding the tile's rows"),
    Column("row_group", pa.int32(), "", "meta.id", "row group of the shard holding the tile's rows"),
    Column("offset", pa.int32(), "", "", "first row of the tile within the row group"),
    Column("n_rows", pa.int64(), "", "meta.number", "pair rows of the tile (rows offset .. offset + n_rows - 1)"),
]

RATCHETS = [
    Column("ratchet", pa.int64(), "", "meta.id;meta.main", "ratchet number"),
    Column(
        "mjd_first",
        pa.float64(),
        "d",
        "time.epoch",
        "MJD (UTC) mid-time of the ratchet's first dark 60-s base-cadence window (also for 1 s ratchets)",
    ),
    Column("mjd_mid", pa.float64(), "d", "time.epoch", "MJD (UTC) of mid-ratchet"),
    Column("n_epochs", pa.int64(), "", "meta.number", "exposures per camera in the ratchet"),
    Column("exptime_s", pa.float64(), "s", "time.duration;obs.exposure", "exposure time: 60 or 1"),
    Column("night", pa.int64(), "d", "time.epoch", "night label: the integer MJD of the local noon that starts it"),
    Column("theta_deg", pa.float64(), "deg", "", "mount tracking angle (hour angle offset) of the ratchet"),
    Column(
        "seeing_zenith",
        pa.float64(),
        "arcsec",
        "instr.obsty.seeing",
        "site plus enclosure seeing FWHM at the zenith at 500 nm, before the band wavelength scaling and X^0.6",
    ),
    Column("transparency", pa.float64(), "", "", "grey cloud transmission factor (1 = clear)"),
    Column(
        "solar_activity",
        pa.float64(),
        "",
        "",
        "solar-activity factor scaling the airglow (0.8 solar minimum to 2.0 solar maximum)",
    ),
    Column("period", pa.int16(), "", "meta.id", "half-year: index into index.json periods"),
    *_rot_columns("rotation", "at mjd_first, with the ratchet's tracking angle"),
    *_rot_columns("rotation_mid", "at mjd_mid, with tracking angle 0 (for airmass)"),
    *_xyz("moon", "the Moon's topocentric unit vector at mid-ratchet"),
]
# Optional ratchet columns, present only in stores of runs made with observatory.atm_variation (the per-ratchet
# chromatic atmosphere; argus_sim.atmosphere_model).  Stores of other runs have none of them.
ATM_OPTIONAL = "optional, only in stores of runs with observatory.atm_variation: "
ATM_RATCHETS = [
    Column("atm_pressure_hpa", pa.float64(), "hPa", "phys.pressure", ATM_OPTIONAL + "surface pressure of the ratchet"),
    Column("atm_ozone_du", pa.float64(), "", "", ATM_OPTIONAL + "ozone column of the ratchet, in Dobson units"),
    Column(
        "atm_tau_a500",
        pa.float64(),
        "",
        "phys.absorption.opticalDepth",
        ATM_OPTIONAL + "aerosol optical depth at 500 nm",
    ),
    Column("atm_alpha", pa.float64(), "", "", ATM_OPTIONAL + "aerosol Angstrom exponent"),
    Column("atm_pwv_mm", pa.float64(), "mm", "", ATM_OPTIONAL + "precipitable water vapour"),
]
ATM_DMAG_PREFIX = "atm_dmag_"
_ATM_DMAG_DOC = (
    ATM_OPTIONAL + "one column per band (atm_dmag_<band>, index.json bands order): extinction of a flat-f_nu source "
    "at the ratchet's atmosphere minus that at index.json atmosphere_variation default_state, in mag, on the "
    "airmass grid index.json throughput_table atm_airmass; the band's throughput is scaled by 10^(-0.4 dmag(X)), "
    "dmag interpolated linearly in airmass"
)


def atm_dmag_columns(bands: list[str] | None = None, n_airmass: int | None = None) -> list[Column]:
    """Return the atm_dmag_<band> column definitions for a store with ``bands`` and ``n_airmass`` grid points.

    Without ``bands`` it returns the one placeholder column atm_dmag_<band>, for schema.json of a store without them.
    """
    t = pa.list_(pa.float64(), n_airmass or 1)
    return [Column(ATM_DMAG_PREFIX + b, t, "mag", "", _ATM_DMAG_DOC) for b in (bands or ["<band>"])]


_OTA_RECORDED_DOC = (
    "one flag per layout.parquet row, in row order: the camera has at least one pair row in the ratchet (false for "
    "a camera down, or with nothing to record)"
)

LAYOUT = [
    Column("tel_id", pa.int16(), "", "meta.id;instr;meta.main", "camera (OTA) id"),
    Column("subarray", pa.int16(), "", "meta.id", "mount (subarray) of the camera"),
    Column("band", pa.string(), "", "instr.bandpass", "the camera's band; null for a camera with no records"),
    *_xyz("axis", "the camera's optical axis C"),
    *_xyz("e_long", "the camera field's long axis e_t (along the ring: up x C, normalised)"),
    *_xyz("e_short", "the camera field's short axis e_r (radial: C x e_t)"),
    Column(
        "tan_half_long",
        pa.float64(),
        "",
        "",
        "tangent of the half field along e_long; same for every camera",
    ),
    Column(
        "tan_half_short",
        pa.float64(),
        "",
        "",
        "tangent of the half field along e_short; same for every camera",
    ),
]
LAYOUT_NOTE = (
    "A point with array-frame unit vector P = R @ v_icrs (R from ratchets.parquet rotation_*) is inside a camera's "
    "field when d = P.C > 0, |P.e_long| / d < tan_half_long and |P.e_short| / d < tan_half_short."
)

FILES: dict[str, list[Column]] = {
    "pairs": PAIRS,
    "depth": DEPTH,
    "nights": NIGHTS,
    "tiles": TILES,
    "ratchets": RATCHETS,
    "layout": LAYOUT,
}
PATHS = {
    "pairs": "pairs/shard_NNNN.parquet",
    "depth": "depth.parquet",
    "nights": "nights.parquet",
    "tiles": "tiles.parquet",
    "ratchets": "ratchets.parquet",
    "layout": "layout.parquet",
}
FILE_DOCS = {
    "pairs": (
        "One row per pair: one tile, one camera, one ratchet. Rows of a tile are contiguous and in ratchet order; "
        "tiles.parquet gives each tile's shard, row group, first row and row count. Band, airmass, throughput, "
        "field angle and covered minipixes are not stored; they follow from layout.parquet and ratchets.parquet "
        "(index.json recomputed)."
    ),
    "depth": (
        "Per-tile depth maps, one row group per (band, period), periods each half-year and 'all'; index.json "
        "depth.row_groups maps 'band/period' to the row group."
    ),
    "nights": "The run's per-night summary, one row per (night, band), with per-night record statistics joined.",
    "tiles": "One row per tile with pair rows, in tanseg_id order (the order of the pair rows).",
    "ratchets": "One row per ratchet: times, pointing, conditions and the per-camera recorded flags.",
    "layout": "One row per camera: its id, mount, band and field frame, fixed in the array frame. " + LAYOUT_NOTE,
}

INDEX_KEYS = {
    "format_version": "store format version (this schema)",
    "format": "one-line description of the pair-row layout",
    "created_utc": "build time (UTC, ISO 8601)",
    "source_run": "name of the survey run directory the store was built from",
    "source_run_git_hash": "argus_sim commit that made the run",
    "argus_sim_commit": "argus_sim commit that built the store",
    "argus_sim": "the building code's git state (hash, branch, dirty flag)",
    "run_identity": "sha256 digests of the run's manifest, provenance and ratchet files",
    "site": "observatory latitude, longitude (deg, east positive) and altitude (m)",
    "bands": "band names, in the order the band indices of the run use",
    "zeropoints": (
        "per band: zp_photons_per_sec, the photon rate through the aperture from a flat-f_nu source of AB magnitude "
        "0 in the filter-only bandpass, and band_qe, the band-mean detector QE"
    ),
    "plan": "the survey plan: start, end, planned and kept (observed after weather) nights",
    "periods": "half-year period labels; ratchets.parquet period indexes this list",
    "settings": "run settings: span, coverage engine, ratchet length, reset, band cycle, seed, weather, layout",
    "depth_convention": "what the depth includes (throughput, transparency, relative illumination, PSF, downtime)",
    "seeing": "the run's seeing model",
    "camera_downtime": "the run's per-ratchet camera downtime model",
    "atmosphere_variation": (
        "optional, for runs with observatory.atm_variation: the per-ratchet chromatic-atmosphere climatology, its "
        "default_state and the airmass grid of ratchets.parquet atm_dmag"
    ),
    "span": "per band and for 'comb': whole-run depth and exposure-count quantiles over the minipixes",
    "quantisation": "sigma_bkg_e log quantisation: value = exp(ln_min + code * ln_step)",
    "recomputed": (
        "how airmass, throughput, field angle and covered minipixes follow from the stored tables, the build's "
        "tolerances and the largest differences it found against the run"
    ),
    "throughput_table": (
        "signal throughput: per band, log throughput on an airmass grid (optics x QE x atmosphere^X under the "
        "filter), times transparency and the relative illumination at the field angle; for runs with "
        "observatory.atm_variation also times 10^(-0.4 dmag(X)) from ratchets.parquet atm_dmag on the grid atm_airmass"
    ),
    "layout": "ring layout name, file and sha256, and band table",
    "moon_mask": "Moon mask: minimum separation (deg) and where the Moon vectors are",
    "ota_recorded": "meaning of ratchets.parquet ota_recorded",
    "depth": "depth.parquet row groups, nsigma, ivar convention and column meanings",
    "n_ratchets": "ratchets in the store",
    "complete_run": "true unless the build was limited to some ratchets or tiles",
    "limit_ratchets": "ratchet limit of a trial build (null for a complete one)",
    "tanseg_range": "tile-id range of a trial build (null for a complete one)",
    "n_pair_rows": "pair rows in pairs/",
    "n_partial_rows": "pair rows with partial = true",
    "n_tiles": "tiles with pair rows",
    "n_shards": "files in pairs/",
    "pairs_bytes": "bytes in pairs/",
    "mask_check": "partial-coverage masks recomputed and compared bit by bit against the run's",
    "slot_convention": "how slot and frame times follow from mjd_first",
    "build_seconds": "build wall time",
    "build_workers": "build processes",
    "build_max_memory_gb": "memory bound of a sort pass",
    "build_sorted_from": "directory of pre-sorted rows the build used, if any",
}

CONVENTIONS = {
    "time": "MJD in UTC throughout.",
    "night": "A night is labelled by the integer MJD of the local noon that starts it.",
    "magnitudes": "AB magnitudes.",
    "coordinates": "ICRS right ascension and declination in degrees.",
    "array_frame": (
        "The array frame is the site's topocentric (north, east, up) frame. A ratchet's rotation takes ICRS unit "
        "vectors to it: rotation_* at mjd_first with the ratchet's tracking angle (coverage and field angle), "
        "rotation_mid_* at mjd_mid with tracking angle 0 (airmass, Pickering 2002, at the tile centre's altitude)."
    ),
    "slot": (
        "Slot k of a ratchet starts at mjd_first - 30 s + k * 60 s, k = 0 .. n_epochs * exptime_s / 60 - 1. A 60 s "
        "ratchet takes one exposure per slot; a 1 s ratchet takes sixty 1 s frames per slot, frame j starting at "
        "the slot start + j s."
    ),
    "sigma_bkg": (
        "sigma_bkg_e = exp(ln_min + sigma_bkg_q * ln_step) electrons, with ln_min and ln_step in index.json "
        "quantisation.sigma_bkg_e. The noise of a source with S electrons per exposure is sqrt(sigma_bkg_e^2 + S)."
    ),
    "signal": (
        "Signal electrons per exposure of a source of AB magnitude m in band b: zp_photons_per_sec(b) * band_qe(b) "
        "* exptime_s * throughput * 10^(-0.4 m), throughput as index.json throughput_table defines it."
    ),
    "band_of_pair": "A pair's band is the band of its camera (layout.parquet band by tel_id).",
}


def tile_system() -> dict:
    """Return a self-contained description of the tile (TAN segment) system, enough to map RA/Dec to a tile."""
    sp = sh.SPACING_DEG
    return {
        "name": "HDPS all-sky TAN segments (tanseg)",
        "tile_size_deg": sh.TILE_SIZE_DEG,
        "overlap_arcsec": sh.OVERLAP_ARCSEC,
        "spacing_deg": sp,
        "max_ra_slots": sh.MAX_RA_SLOTS,
        "max_dec_bands": sh.MAX_DEC_BANDS,
        "pole_cos": sh.POLE_COS,
        "segment_pixels": sh.SEGMENT_PIXEL_SIZE,
        "pixel_scale_arcsec": sh.PIXEL_SCALE_ARCSEC,
        "minipix_grid": sh.MINIPIX_GRID_SIZE,
        "minipix_pixels": sh.MINIPIX_PIXEL_SIZE,
        "description": [
            f"Tiles are 0.5 deg ({sh.TILE_SIZE_ARCSEC:g} arcsec) square TAN (gnomonic) projections centred on a "
            f"grid of spacing s = (1800 - 28.125) / 3600 = {sp} deg.",
            f"Declination band j = floor((dec + 90) / s), clipped to 0 .. {sh.MAX_DEC_BANDS - 1}; its centre is "
            "dec_c = -90 + (j + 0.5) s.",
            f"In band j the RA spacing is s_ra = s / cos(dec_c) (360 deg, one slot, where cos(dec_c) < "
            f"{sh.POLE_COS}); RA slot i = floor(ra / s_ra) modulo ceil(360 / s_ra), with ra in [0, 360).",
            f"tanseg_id = j * {sh.MAX_RA_SLOTS} + i.",
            "The tile centre is dec_c and ra_c = (lo + hi) / 2 modulo 360, with lo = i * s_ra and "
            "hi = min((i + 1) * s_ra, 360).",
            "Standard coordinates on the tile: with T, E, N the tile centre's unit vector and local east and north "
            "unit vectors, a direction v has xi = (v.E) / (v.T) and eta = (v.N) / (v.T) (radians; xi positive "
            "toward +RA).",
            f"Pixels: a {sh.SEGMENT_PIXEL_SIZE} x {sh.SEGMENT_PIXEL_SIZE} grid of {sh.PIXEL_SCALE_ARCSEC:g} arcsec "
            "pixels, crpix = 1024.5; px = clip(floor(-xi_deg / scale_deg + crpix - 0.5), 0, 2047), "
            "py = clip(floor(eta_deg / scale_deg + crpix - 0.5), 0, 2047).",
            f"Minipixes: {sh.MINIPIX_GRID_SIZE} x {sh.MINIPIX_GRID_SIZE} blocks of {sh.MINIPIX_PIXEL_SIZE} x "
            f"{sh.MINIPIX_PIXEL_SIZE} pixels; local_idx = (py // 32) * 64 + px // 32 (0 .. 4095). A minipix is "
            "owned by the tile whose cell (band and slot strips) contains its centre; neighbouring tiles overlap "
            "by 28.125 arcsec.",
        ],
        "reference": "argus_sim.skymap_shim (radec_to_composite_id, tile_center), reproducing hdps.skymap",
    }


# ---------------------------------------------------------------------------------------------------------------- Arrow
def columns(kind: str) -> list[Column]:
    """Return the column definitions of a file kind."""
    return FILES[kind]


def column(kind: str, name: str) -> Column | None:
    """Return the definition of column ``name`` of a file kind, or None."""
    optional = [*ATM_RATCHETS] if kind == "ratchets" else []
    if kind == "ratchets" and name.startswith(ATM_DMAG_PREFIX):
        optional += atm_dmag_columns([name[len(ATM_DMAG_PREFIX) :]])
    for col in [*FILES[kind], *optional]:
        if col.name == name:
            return col
    return None


def _numpy_like(t: pa.DataType):
    """Return an empty numpy array standing in for Arrow type t, for astropy's metadata header."""
    if pa.types.is_fixed_size_list(t):
        shape, leaf = [0], t
        while pa.types.is_fixed_size_list(leaf):
            shape.append(leaf.list_size)
            leaf = leaf.value_type
        return np.zeros(shape, leaf.to_pandas_dtype())
    if pa.types.is_string(t) or pa.types.is_large_string(t):
        return np.zeros(0, "U1")
    return np.zeros(0, t.to_pandas_dtype())


def _astropy_yaml(fields: list[pa.Field], meta: dict) -> str:
    from astropy.table import Table
    from astropy.table import meta as tmeta

    t = Table()
    for f in fields:
        md = {k.decode(): v.decode() for k, v in (f.metadata or {}).items()}
        t[f.name] = _numpy_like(f.type)
        t[f.name].unit = md.get("unit") or None
        t[f.name].description = md.get("description") or None
        if md.get("ucd"):
            t[f.name].meta["ucd"] = md["ucd"]
    t.meta.update(meta)
    return "\n".join(tmeta.get_yaml_from_table(t))


def field(col: Column, type_: pa.DataType | None = None) -> pa.Field:
    """Return the Arrow field of a column definition, with its unit, ucd and description as field metadata."""
    md = {b"unit": col.unit.encode(), b"ucd": col.ucd.encode(), b"description": col.description.encode()}
    return pa.field(col.name, type_ or col.type, metadata=md)


def schema(
    kind: str,
    extra: dict[str, pa.DataType] | None = None,
    n_ota: int | None = None,
    atm: tuple[list[str], int] | None = None,
) -> pa.Schema:
    """Return the Arrow schema of a file kind, with field and file metadata.

    ``extra`` appends columns not in the definitions (name -> type), with empty metadata. ``n_ota`` sets the list
    size of ratchets ota_recorded (appended last). ``atm`` (bands, n_airmass) adds the optional chromatic-atmosphere
    ratchet columns (:data:`ATM_RATCHETS` and one atm_dmag_<band> per band) before it.
    """
    fields = [field(c) for c in FILES[kind]]
    if kind == "ratchets" and atm is not None:
        fields += [field(c) for c in [*ATM_RATCHETS, *atm_dmag_columns(*atm)]]
    if kind == "ratchets" and n_ota is not None:
        fields.append(field(Column("ota_recorded", pa.list_(pa.bool_(), n_ota), "", "meta.code", _OTA_RECORDED_DOC)))
    for name, t in (extra or {}).items():
        fields.append(field(Column(name, t)))
    return with_file_metadata(pa.schema(fields), kind)


def with_file_metadata(s: pa.Schema, kind: str, str_lengths: dict[str, int] | None = None) -> pa.Schema:
    """Add the file-level metadata (astropy header, schema pointer) to an Arrow schema."""
    meta = {"argus_sim_store_file": PATHS[kind], "schema": SCHEMA_FILE, "description": FILE_DOCS[kind]}
    md = dict(s.metadata or {})
    md = {k: v for k, v in md.items() if k != b"pandas"}
    md[b"table_meta_yaml"] = _astropy_yaml(list(s), meta).encode()
    for f in s:
        if pa.types.is_string(f.type):
            md[f"table::len::{f.name}".encode()] = str((str_lengths or {}).get(f.name, 32)).encode()
    md[b"argus_sim_store_file"] = PATHS[kind].encode()
    md[b"schema"] = SCHEMA_FILE.encode()
    return s.with_metadata(md)


def annotate(table: pa.Table, kind: str) -> pa.Table:
    """Return ``table`` with each column's definition attached (columns not defined get empty metadata)."""
    fields = []
    for f in table.schema:
        col = column(kind, f.name) or Column(f.name, f.type)
        fields.append(field(col, f.type))
    lens = {
        f.name: max((len(v) for v in table.column(f.name).to_pylist() if v is not None), default=1)
        for f in table.schema
        if pa.types.is_string(f.type)
    }
    return table.cast(with_file_metadata(pa.schema(fields), kind, lens))


def field_metadata(f: pa.Field) -> dict:
    """Return the (unit, ucd, description) metadata of an Arrow field as a str dict."""
    return {k.decode(): v.decode() for k, v in (f.metadata or {}).items()}


# ---------------------------------------------------------------------------------------------------------- schema.json
def _type_name(t: pa.DataType) -> str:
    if pa.types.is_fixed_size_list(t):
        return f"fixed_size_list<{_type_name(t.value_type)}>[{t.list_size}]"
    return str(t)


def document(
    format_version: int,
    n_ota: int | None = None,
    nights_columns: list[str] | None = None,
    atm: tuple[list[str], int] | None = None,
) -> dict:
    """Return the schema.json document.

    The optional chromatic-atmosphere ratchet columns are always listed (marked optional); ``atm`` (bands,
    n_airmass) gives the atm_dmag_<band> columns of a store that has them.
    """
    files = {}
    for kind in FILES:
        cols = list(FILES[kind])
        if kind == "ratchets":
            size = n_ota if n_ota is not None else "n_layout_rows"
            cols += ATM_RATCHETS + atm_dmag_columns(*(atm or (None, None)))
            cols.append(Column("ota_recorded", pa.list_(pa.bool_(), n_ota or 1), "", "meta.code", _OTA_RECORDED_DOC))
        if kind == "nights" and nights_columns is not None:
            known = {c.name for c in cols}
            cols = [c for c in cols if c.name in nights_columns] + [
                Column(n, pa.null(), "", "", "") for n in nights_columns if n not in known
            ]
        entries = []
        for c in cols:
            tn = _type_name(c.type)
            if kind == "ratchets" and c.name == "ota_recorded":
                tn = f"fixed_size_list<bool>[{size}]"
            if kind == "ratchets" and c.name.startswith(ATM_DMAG_PREFIX) and atm is None:
                tn = "fixed_size_list<double>[n_airmass]"
            entries.append(
                {
                    "name": c.name,
                    "type": tn if tn != "null" else "",
                    "unit": c.unit,
                    "ucd": c.ucd,
                    "description": c.description,
                }
            )
        files[PATHS[kind]] = {"format": "parquet (zstd)", "description": FILE_DOCS[kind], "columns": entries}
    files["index.json"] = {
        "format": "json",
        "description": "metadata, constants, provenance and checks",
        "keys": INDEX_KEYS,
    }
    files["manifest.json"] = {"format": "json", "description": "path, size (bytes) and sha256 of every other file"}
    files[SCHEMA_FILE] = {"format": "json", "description": "this file"}
    files["config/"] = {"format": "text", "description": "the run's configuration and commands, when shipped"}
    return {
        "title": "ArgusSim visit store",
        "format_version": format_version,
        "description": (
            "Every exposure of a simulated Argus Array survey that covered a sky tile, one row per (tile, camera, "
            "ratchet) pair, with the per-ratchet, per-camera and per-tile tables needed to recompute each "
            "exposure's time, band, airmass, throughput, field angle and noise."
        ),
        "parquet_metadata": (
            "Each Parquet column has field metadata unit (VOUnit), ucd (IVOA UCD) and description; each file has "
            "astropy's table_meta_yaml header, so astropy.table.Table.read restores units and descriptions."
        ),
        "conventions": CONVENTIONS,
        "tile_system": tile_system(),
        "files": files,
    }


def write(
    index_dir: str,
    format_version: int,
    n_ota: int | None = None,
    nights_columns: list[str] | None = None,
    atm: tuple[list[str], int] | None = None,
) -> str:
    """Write ``schema.json`` into the store directory and return its path."""
    path = os.path.join(index_dir, SCHEMA_FILE)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(document(format_version, n_ota, nights_columns, atm), f, indent=1)
        f.write("\n")
    os.replace(tmp, path)
    return path
