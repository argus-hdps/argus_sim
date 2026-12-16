"""Visit store format 3: the Parquet tables, their column metadata and schema.json, without a survey run."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from argus_sim import skymap_shim as sh
from argus_sim.lightcurve import geometry as g
from argus_sim.lightcurve import schema as sc
from argus_sim.lightcurve import store as st


def _geometry(n=12):
    rng = np.random.default_rng(1)
    C = rng.normal(size=(n, 3))
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    et = np.cross([0.0, 0.0, 1.0], C)
    et /= np.linalg.norm(et, axis=1, keepdims=True)
    er = np.cross(C, et)
    tel_id = np.arange(n)[::-1] * 3 + 5  # ids not equal to rows, not in row order
    return g.Geometry(tel_id, np.arange(n) // 4, C, et, er, 0.05, 0.03)


def _ratchets(n=7, n_ota=12):
    rng = np.random.default_rng(2)
    rat = {k: rng.normal(size=n) for k in st.RATCHET_KEYS}
    rat["ratchet"] = np.arange(n) + 100
    rat["n_epochs"] = np.full(n, 15)
    rat["night"] = np.full(n, 61000)
    rat["period"] = np.zeros(n, np.int16)
    rat["rotation"] = rng.normal(size=(n, 3, 3))
    rat["rotation_mid"] = rng.normal(size=(n, 3, 3))
    rat["moon_altaz"] = rng.normal(size=(n, 3))
    flags = rng.random((n, n_ota)) < 0.5
    rat["ota_recorded"] = np.packbits(flags, axis=1)
    return rat, flags


def test_pair_schema_matches_the_definitions():
    s = st._pair_file_schema()
    assert s.equals(st.PAIR_SCHEMA, check_metadata=False)
    for f in s:
        assert sc.field_metadata(f)["description"]


def test_ratchets_round_trip(tmp_path):
    rat, flags = _ratchets()
    path = str(tmp_path / "ratchets.parquet")
    st.write_ratchets(path, rat, n_ota=12)
    back = st.read_ratchets(pq.read_table(path))
    for k in (*st.RATCHET_KEYS, "period", "rotation", "rotation_mid", "moon_altaz"):
        np.testing.assert_array_equal(back[k], rat[k])
    np.testing.assert_array_equal(back["ota_recorded"], flags)
    s = pq.read_schema(path)
    assert s.field("ota_recorded").type == pa.list_(pa.bool_(), 12)
    assert s.names[: len(st.RATCHET_KEYS)] == list(st.RATCHET_KEYS)


def test_layout_round_trip(tmp_path):
    geom = _geometry()
    bands = ["beta", "rho"]
    band_of_tel = np.full(int(geom.tel_id.max()) + 1, -1, np.int8)
    band_of_tel[geom.tel_id] = np.arange(len(geom.tel_id)) % 2
    band_of_tel[geom.tel_id[3]] = -1  # an OTA with no records
    path = str(tmp_path / "layout.parquet")
    st.write_layout(path, geom, band_of_tel, bands)
    back, band = st.read_layout(pq.read_table(path))
    for k, v in geom.arrays().items():
        np.testing.assert_array_equal(np.asarray(getattr(back, k)), np.asarray(v))
    assert band[3] is None
    assert [bands[band_of_tel[t]] for t in np.delete(geom.tel_id, 3)] == list(np.delete(band, 3))


def test_tiles_have_centres(tmp_path):
    tid = sh.tiles(-10, 10)["tanseg_id"][:50]
    tiles = {
        "tanseg_id": tid,
        "shard": np.zeros(50, np.int32),
        "row_group": np.arange(50, dtype=np.int32),
        "offset": np.zeros(50, np.int32),
        "n_rows": np.ones(50, np.int64),
    }
    path = str(tmp_path / "tiles.parquet")
    st.write_tiles(path, tiles)
    t = pq.read_table(path)
    ra, dec = sh.tile_center(tid)
    np.testing.assert_allclose(t.column("ra_center").to_numpy(), ra)
    np.testing.assert_allclose(t.column("dec_center").to_numpy(), dec)
    np.testing.assert_array_equal(t.column("tanseg_id").to_numpy(), tid)


def test_astropy_restores_units_descriptions_and_ucds(tmp_path):
    from astropy.table import Table

    rat, _ = _ratchets()
    path = str(tmp_path / "ratchets.parquet")
    st.write_ratchets(path, rat, n_ota=12)
    t = Table.read(path)
    assert str(t["mjd_first"].unit) == "d" and str(t["seeing_zenith"].unit) == "arcsec"
    assert "MJD (UTC)" in t["mjd_mid"].description
    assert t["mjd_mid"].meta["ucd"] == "time.epoch"
    assert t["ota_recorded"].shape == (7, 12) and t["ota_recorded"].dtype == bool
    assert t.meta["argus_sim_store_file"] == "ratchets.parquet"


def test_nights_annotation_keeps_unknown_columns(tmp_path):
    from astropy.table import Table

    table = pa.table({"night": [61000, 61001], "band": ["beta", "comb"], "a_new_column": [1.0, 2.0]})
    out = sc.annotate(table, "nights")
    assert sc.field_metadata(out.schema.field("night"))["unit"] == "d"
    assert sc.field_metadata(out.schema.field("a_new_column")) == {"unit": "", "ucd": "", "description": ""}
    path = str(tmp_path / "nights.parquet")
    pq.write_table(out, path)
    t = Table.read(path)
    assert list(t["band"]) == ["beta", "comb"]


def test_schema_json_covers_every_file_and_column(tmp_path):
    path = sc.write(str(tmp_path), st.FORMAT_VERSION, n_ota=1200, nights_columns=["night", "band", "extra"])
    doc = json.load(open(path))
    assert doc["format_version"] == st.FORMAT_VERSION
    for kind, rel in sc.PATHS.items():
        names = [c["name"] for c in doc["files"][rel]["columns"]]
        if kind == "nights":
            assert names == ["night", "band", "extra"]
        elif kind == "ratchets":
            optional = [c.name for c in sc.ATM_RATCHETS] + ["atm_dmag_<band>"]
            assert names == [c.name for c in sc.FILES[kind]] + optional + ["ota_recorded"]
            assert doc["files"][rel]["columns"][-1]["type"] == "fixed_size_list<bool>[1200]"
        else:
            assert names == [c.name for c in sc.FILES[kind]]
    for key in ("time", "night", "slot", "sigma_bkg"):
        assert doc["conventions"][key]
    assert "index.json" in doc["files"] and doc["files"]["index.json"]["keys"]["quantisation"]


@pytest.mark.parametrize("seed", [0, 1])
def test_tile_system_text_reproduces_the_tile_ids(seed):
    """The written tile-system recipe gives the same tanseg_id and local_idx as skymap_shim."""
    ts = sc.tile_system()
    s, nslot, pole = ts["spacing_deg"], ts["max_ra_slots"], ts["pole_cos"]
    rng = np.random.default_rng(seed)
    ra = rng.uniform(0, 360, 4000)
    dec = np.degrees(np.arcsin(rng.uniform(-0.99, 0.99, 4000)))
    j = np.clip(np.floor((dec + 90) / s).astype(int), 0, ts["max_dec_bands"] - 1)
    dec_c = -90 + (j + 0.5) * s
    s_ra = np.where(np.cos(np.radians(dec_c)) < pole, 360.0, s / np.cos(np.radians(dec_c)))
    i = np.floor(ra / s_ra).astype(int) % np.ceil(360 / s_ra).astype(int)
    tid = j * nslot + i
    lo, hi = i * s_ra, np.minimum((i + 1) * s_ra, 360.0)
    ra_c = ((lo + hi) / 2) % 360
    a, d, a0, d0 = (np.radians(x) for x in (ra, dec, ra_c, dec_c))
    den = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
    xi = np.degrees(np.cos(d) * np.sin(a - a0) / den)
    eta = np.degrees((np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a - a0)) / den)
    scale = ts["pixel_scale_arcsec"] / 3600
    crpix = ts["segment_pixels"] / 2 + 0.5
    px = np.clip(np.floor(-xi / scale + crpix - 0.5).astype(int), 0, ts["segment_pixels"] - 1)
    py = np.clip(np.floor(eta / scale + crpix - 0.5).astype(int), 0, ts["segment_pixels"] - 1)
    n = ts["minipix_pixels"]
    local = (py // n) * ts["minipix_grid"] + px // n
    ref_tid, ref_local = sh.radec_to_composite_id(ra, dec)
    np.testing.assert_array_equal(tid, ref_tid)
    np.testing.assert_array_equal(local, ref_local)


def test_ratchets_round_trip_with_the_chromatic_atmosphere(tmp_path):
    rat, flags = _ratchets()
    rng = np.random.default_rng(3)
    n = len(rat["ratchet"])
    for k in st.ATM_KEYS:
        rat[k] = rng.normal(size=n)
    rat[st.ATM_DMAG] = rng.normal(size=(n, 2, 30))
    path = str(tmp_path / "ratchets.parquet")
    with pytest.raises(ValueError, match="bands"):
        st.write_ratchets(path, rat, n_ota=12)
    st.write_ratchets(path, rat, n_ota=12, bands=["beta", "rho"])
    back = st.read_ratchets(pq.read_table(path))
    for k in (*st.RATCHET_KEYS, *st.ATM_KEYS, st.ATM_DMAG):
        np.testing.assert_array_equal(back[k], rat[k])
    np.testing.assert_array_equal(back["ota_recorded"], flags)
    s = pq.read_schema(path)
    dmag = ["atm_dmag_beta", "atm_dmag_rho"]
    assert [n for n in s.names if n.startswith("atm_dmag")] == dmag
    assert s.field("atm_dmag_rho").type == pa.list_(pa.float64(), 30)
    assert s.names[-1] == "ota_recorded"
    for name in (*st.ATM_KEYS, *dmag):
        assert sc.field_metadata(s.field(name))["description"].startswith(sc.ATM_OPTIONAL)
    from astropy.table import Table

    t = Table.read(path)
    assert t["atm_dmag_beta"].shape == (n, 30) and str(t["atm_dmag_beta"].unit) == "mag"
    np.testing.assert_array_equal(t["atm_dmag_rho"], rat[st.ATM_DMAG][:, 1])


def test_ratchets_without_the_chromatic_atmosphere_have_no_atm_columns(tmp_path):
    rat, _ = _ratchets()
    path = str(tmp_path / "ratchets.parquet")
    st.write_ratchets(path, rat, n_ota=12)
    names = pq.read_schema(path).names
    assert not [n for n in names if n.startswith("atm_")]
    assert st.ATM_DMAG not in st.read_ratchets(pq.read_table(path))


def test_schema_json_lists_the_optional_atmosphere_columns(tmp_path):
    doc = json.load(open(sc.write(str(tmp_path), st.FORMAT_VERSION, n_ota=12)))
    cols = {c["name"]: c for c in doc["files"]["ratchets.parquet"]["columns"]}
    for name in (*st.ATM_KEYS, "atm_dmag_<band>"):
        assert cols[name]["description"].startswith(sc.ATM_OPTIONAL)
    assert cols["atm_dmag_<band>"]["type"] == "fixed_size_list<double>[n_airmass]"
    doc = json.load(open(sc.write(str(tmp_path), st.FORMAT_VERSION, n_ota=12, atm=(["beta", "rho"], 30))))
    cols = {c["name"]: c for c in doc["files"]["ratchets.parquet"]["columns"]}
    assert "atm_dmag_<band>" not in cols
    for name in ("atm_dmag_beta", "atm_dmag_rho"):
        assert cols[name]["type"] == "fixed_size_list<double>[30]"
    assert "atmosphere_variation" in doc["files"]["index.json"]["keys"]
