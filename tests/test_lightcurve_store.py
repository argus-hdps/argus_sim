"""argus_sim.lightcurve: a compact, self-contained store readable from S3.

Uses the survey run named by ARGUS_LC_RUN (see test_lightcurve.py) and skips without it. The S3 test needs moto
(dev dependency) and skips without it.
"""

import json
import os
import shutil

import numpy as np
import pytest

from argus_sim.lightcurve import SurveyRun
from argus_sim.lightcurve import schema as sc
from argus_sim.lightcurve import store as st

RUN = os.path.expanduser(os.environ.get("ARGUS_LC_RUN", ""))
needs_run = pytest.mark.needs_lc_run
COLUMNS = (
    "mjd",
    "band",
    "tel_id",
    "subarray",
    "exptime_s",
    "n_frames",
    "sigma_bkg_e",
    "throughput",
    "airmass",
    "field_angle",
    "seeing_zenith",
    "transparency",
    "ratchet",
    "night",
)


@pytest.fixture(scope="module")
def store(lc_index, tmp_path_factory):
    """The run's compact store, copied alone to a directory with no run beside it."""
    alone = str(tmp_path_factory.mktemp("alone") / "store")
    shutil.copytree(lc_index, alone, ignore=shutil.ignore_patterns("build"))
    return alone


@pytest.fixture(scope="module")
def run(store):
    return SurveyRun(store)


def _points(run, n, seed=0):
    """Tile centres of tiles the run covered."""
    from argus_sim import skymap_shim as sh

    tid = np.load(os.path.join(RUN, "minipix", "tanseg_id.npy"))
    nobs = np.load(os.path.join(RUN, "minipix", "total_nobs.npy"), mmap_mode="r")
    rows = np.flatnonzero(np.asarray(nobs[0]).sum(1) > 0)
    rows = np.random.default_rng(seed).choice(rows, size=n, replace=False)
    ra, dec = sh.tile_center(tid[rows])
    return list(zip(np.asarray(ra, float), np.asarray(dec, float)))


def _survey_records(ra, dec):
    """The run's own per-pair values at a tile centre, read straight from the epoch records (full precision)."""
    from argus_sim import skymap_shim as sh

    t, _ = sh.radec_to_composite_id(np.array([ra]), np.array([dec]))
    out = {}
    for f in sorted(os.listdir(os.path.join(RUN, "epochs"))):
        d = np.load(os.path.join(RUN, "epochs", f))
        sel = np.flatnonzero(d["tanseg_id"] == t[0])
        for i in sel:
            out[(int(d["ratchet"]), int(d["tel_id"][i]))] = dict(
                sigma_bkg_e=float(d["noise"][i]),
                throughput=float(d["signal_tp"][i]),
                airmass=float(d["airmass"][i]),
                field_angle=float(d["field_angle"][i]),
            )
    return out


# --- self-contained ------------------------------------------------------------------------------------------------


@needs_run
def test_store_opens_with_nothing_beside_it(store, run):
    assert not os.path.exists(os.path.join(os.path.dirname(store), "epochs"))
    assert not os.path.exists(os.path.join(store, "build"))
    man = json.load(open(os.path.join(RUN, "exact_manifest.json")))
    assert run.zeropoints == man["band_zeropoints"]
    idx = json.load(open(os.path.join(store, "index.json")))
    for key in ("format_version", "zeropoints", "plan", "quantisation", "argus_sim_commit", "layout", "span"):
        assert key in idx, key


@needs_run
def test_visits_have_every_column_and_match_the_run_records(run):
    """Recomputed geometry and 16-bit noise columns reproduce the run's own per-pair values."""
    for ra, dec in _points(run, 5):
        vis = run.visits(ra, dec, position="minipix")
        assert len(vis) > 0
        for col in COLUMNS:
            assert col in vis.colnames, col
        truth = _survey_records(ra, dec)
        for row in vis:
            t = truth[(int(row["ratchet"]), int(row["tel_id"]))]
            assert abs(row["sigma_bkg_e"] / t["sigma_bkg_e"] - 1) <= 1e-4
            assert abs(row["throughput"] / t["throughput"] - 1) <= 1e-4
            assert abs(row["airmass"] - t["airmass"]) <= 1e-4 * t["airmass"]
            assert abs(row["field_angle"] - t["field_angle"]) <= 1e-3  # deg


@needs_run
def test_store_is_compact(store):
    idx = json.load(open(os.path.join(store, "index.json")))
    pair_bytes = sum(os.path.getsize(os.path.join(store, "pairs", f)) for f in os.listdir(os.path.join(store, "pairs")))
    assert pair_bytes / idx["n_pair_rows"] <= 6.0


# --- summaries ---------------------------------------------------------------------------------------------------


@needs_run
def test_nights_table_is_the_run_night_summary(run):
    import pandas as pd

    ref = pd.read_csv(os.path.join(RUN, "night_summary.csv"))
    got = run.nights().to_pandas()
    assert len(got) == len(ref)
    np.testing.assert_allclose(np.sort(got["median_limmag"]), np.sort(ref["median_limmag"]), rtol=1e-6)


@needs_run
def test_depth_maps_cover_every_period_and_add_up(run):
    periods = run.periods
    assert periods[-1] == "all" and len(periods) >= 2
    for band in run.bands:
        total = run.depth_map(band, "all")
        for col in ("tanseg_id", "ra", "dec", "limmag", "n_nights", "n_slots_60", "n_slots_1", "n_frames"):
            assert col in total.colnames, col
        parts = [run.depth_map(band, p) for p in periods[:-1]]
        frames = {int(t): 0 for t in total["tanseg_id"]}
        for part in parts:
            for t, n in zip(part["tanseg_id"], part["n_frames"]):
                frames[int(t)] += int(n)
        assert all(frames[int(t)] == int(n) for t, n in zip(total["tanseg_id"], total["n_frames"]))


@needs_run
def test_tile_depth_agrees_with_the_minipix_totals(run):
    """A tile's 5-year depth is within 0.1 mag of the median over its owned minipixes (fully covered tiles)."""
    from argus_sim.tanseg_coverage import owned_mask, run_ivar_convention, signal_rate

    man = json.load(open(os.path.join(RUN, "exact_manifest.json")))
    scaled, unit = run_ivar_convention(man)
    zp = man["band_zeropoints"]
    tid = np.load(os.path.join(RUN, "minipix", "tanseg_id.npy"))
    ivar = np.load(os.path.join(RUN, "minipix", "total_ivar.npy"), mmap_mode="r")
    nobs = np.load(os.path.join(RUN, "minipix", "total_nobs.npy"), mmap_mode="r")
    fpath = os.path.join(RUN, "minipix", "total_fast_units.npy")
    fast = np.load(fpath, mmap_mode="r") if os.path.isfile(fpath) else None
    for b, band in enumerate(run.bands):
        dm = run.depth_map(band, "all")
        row_of = {int(t): i for i, t in enumerate(tid)}
        full = dm[dm["covered_fraction"] > 0.99]
        pick = np.random.default_rng(3).choice(len(full), size=min(50, len(full)), replace=False)
        for i in pick:
            r = row_of[int(full["tanseg_id"][i])]
            own = np.asarray(owned_mask(tid[r : r + 1]))[0]
            iv = np.asarray(ivar[b, r], float)[own]
            n60 = np.asarray(nobs[b, r], float)[own]
            n1 = np.asarray(fast[b, r], float)[own] * unit if fast is not None else 0 * n60
            ok = iv > 0
            # the ivar convention (version 2: fast weights carry (1/60)^2) decides how the sums become a depth
            nsig = man.get("detection_snr", 5.0)
            rate = signal_rate(iv[ok], n60[ok], n1[ok], nsig, zp[band]["band_qe"], 60.0, 1.0, scaled=scaled)
            ref = np.median(-2.5 * np.log10(rate / zp[band]["zp_photons_per_sec"]))
            assert abs(float(full["limmag"][i]) - ref) < 0.1


# --- S3 ----------------------------------------------------------------------------------------------------------


@needs_run
def test_the_same_store_on_s3_gives_the_same_visits_in_one_request_per_query(store, run):
    moto_server = pytest.importorskip("moto.server")
    import boto3

    server = moto_server.ThreadedMotoServer(port=0, verbose=False)
    server.start()
    try:
        host, port = server.get_host_and_port()
        endpoint = f"http://{host}:{port}"
        s3 = boto3.client(
            "s3", endpoint_url=endpoint, aws_access_key_id="x", aws_secret_access_key="x", region_name="us-east-1"
        )
        s3.create_bucket(Bucket="argus")
        for root, _, files in os.walk(store):
            for f in files:
                p = os.path.join(root, f)
                s3.upload_file(p, "argus", "store/" + os.path.relpath(p, store))
        opts = dict(
            endpoint_override=f"{host}:{port}", scheme="http", access_key="x", secret_key="x", region="us-east-1"
        )
        remote = SurveyRun("s3://argus/store", storage_options=opts)
        pts = _points(run, 4, seed=5)
        for ra, dec in pts:
            a, b = run.visits(ra, dec), remote.visits(ra, dec)
            np.testing.assert_array_equal(np.asarray(a["mjd"]), np.asarray(b["mjd"]))
            np.testing.assert_array_equal(np.asarray(a["sigma_bkg_e"]), np.asarray(b["sigma_bkg_e"]))
        # after the shard has been opened once, a point query is one ranged GET
        ra, dec = pts[0]
        n0 = remote.io_stats()["get_requests"]
        remote.visits(ra, dec)
        assert remote.io_stats()["get_requests"] - n0 <= 1
    finally:
        server.stop()


@needs_run
def test_a_store_naming_beta_g_reads_as_beta(store, run, tmp_path):
    """Stores built before the rename call beta "g"; every band-keyed table reads back under beta."""
    old = str(tmp_path / "store")
    shutil.copytree(store, old)
    idx = json.load(open(os.path.join(old, "index.json")))
    with open(os.path.join(old, "index.json"), "w") as f:
        f.write(json.dumps(idx).replace('"beta', '"g'))
    legacy = SurveyRun(old)
    assert json.load(open(os.path.join(old, "index.json")))["bands"][0] == "g"
    assert legacy.bands == run.bands
    assert legacy.zeropoints == run.zeropoints
    assert legacy.meta["span"] == run.meta["span"]
    assert legacy._depth_groups == run._depth_groups


# --- metadata, handles and reads ------------------------------------------------------------------------------------


@needs_run
def test_index_names_the_run_and_carries_its_blocks(store):
    idx = json.load(open(os.path.join(store, "index.json")))
    man = json.load(open(os.path.join(RUN, "exact_manifest.json")))
    prov = json.load(open(os.path.join(RUN, "provenance.json")))
    assert idx["source_run"] == os.path.basename(os.path.abspath(RUN)) and os.sep not in idx["source_run"]
    assert idx["source_run_git_hash"] == prov.get("git_hash")
    assert idx["argus_sim_commit"] == idx["argus_sim"]["git_hash"]
    for key in ("seeing", "camera_downtime"):
        assert (key in idx) == (key in man) and idx.get(key) == man.get(key)
    assert idx["depth"]["nsigma"] == man.get("detection_snr", 5.0)
    assert "run_identity" in idx


@needs_run
def test_partial_row_count_and_ota_flags_match_the_pairs(store):
    import pyarrow.parquet as pq

    idx = json.load(open(os.path.join(store, "index.json")))
    pairs = [pq.read_table(os.path.join(store, "pairs", f)) for f in sorted(os.listdir(os.path.join(store, "pairs")))]
    assert idx["n_partial_rows"] == sum(int(np.sum(t.column("partial").to_numpy())) for t in pairs)
    r = st.read_ratchets(pq.read_table(os.path.join(store, "ratchets.parquet")))
    lay = pq.read_table(os.path.join(store, "layout.parquet"))
    flags = r["ota_recorded"]
    assert flags.dtype == bool and flags.shape == (len(r["ratchet"]), lay.num_rows)
    row_of = {int(t): i for i, t in enumerate(lay.column("tel_id").to_numpy())}
    seen = np.zeros_like(flags)
    for t in pairs:
        rp = np.searchsorted(r["ratchet"], t.column("ratchet").to_numpy())
        rows = [row_of[int(x)] for x in t.column("tel_id").to_numpy()]
        seen[rp, rows] = True
    np.testing.assert_array_equal(flags, seen)


@needs_run
def test_a_store_without_a_span_opens(store, tmp_path):
    copy = str(tmp_path / "store")
    shutil.copytree(store, copy)
    idx = json.load(open(os.path.join(copy, "index.json")))
    idx["span"] = None
    with open(os.path.join(copy, "index.json"), "w") as f:
        json.dump(idx, f)
    with SurveyRun(copy) as r:
        assert r.meta["span"] is None


@needs_run
def test_tiles_sharing_a_row_group_are_read_once(store):
    import pyarrow.parquet as pq

    tt = pq.read_table(os.path.join(store, "tiles.parquet"))
    t = {k: tt.column(k).to_numpy() for k in tt.column_names}
    key = t["shard"].astype(np.int64) * 2**32 + t["row_group"]
    _, first, cnt = np.unique(key, return_index=True, return_counts=True)
    if not np.any(cnt > 1):
        pytest.skip("every row group of this store holds one tile")
    i = int(first[np.argmax(cnt)])
    with SurveyRun(store) as r:
        r._tile_rows(int(t["tanseg_id"][i]))
        n0 = r.io_stats()["get_requests"]
        r._tile_rows(int(t["tanseg_id"][i + 1]))
        assert r.io_stats()["get_requests"] == n0


@needs_run
def test_close_releases_the_open_files(store):
    with SurveyRun(store) as r:
        ra, dec = _points(r, 1)[0]
        r.visits(ra, dec)
        r.depth_map(r.bands[0])
        assert r._shards and r._depth is not None
    assert not r._shards and r._depth is None


# --- format 3: Parquet tables, column metadata, schema.json -----------------------------------------------------------


@needs_run
def test_every_parquet_column_is_described_in_schema_json(store):
    """Every column written has unit/ucd/description metadata and an entry in schema.json, and vice versa."""
    import pyarrow.parquet as pq

    doc = json.load(open(os.path.join(store, "schema.json")))
    idx = json.load(open(os.path.join(store, "index.json")))
    assert doc["format_version"] == idx["format_version"] == st.FORMAT_VERSION
    man = json.load(open(os.path.join(store, "manifest.json")))
    assert "schema.json" in {f["path"] for f in man["files"]}
    assert not any(f["path"].endswith(".npz") for f in man["files"])
    paths = {"pairs/shard_0000.parquet": "pairs/shard_NNNN.parquet"}
    for rel in (
        "pairs/shard_0000.parquet",
        "depth.parquet",
        "nights.parquet",
        "tiles.parquet",
        "ratchets.parquet",
        "layout.parquet",
    ):
        s = pq.read_schema(os.path.join(store, rel))
        entry = doc["files"][paths.get(rel, rel)]
        assert [c["name"] for c in entry["columns"]] == s.names, rel
        for f in s:
            md = sc.field_metadata(f)
            assert set(md) == {"unit", "ucd", "description"}, (rel, f.name)
            if rel != "nights.parquet":
                assert md["description"], (rel, f.name)
        assert b"table_meta_yaml" in s.metadata
    assert set(idx) <= set(doc["files"]["index.json"]["keys"])


@needs_run
def test_astropy_reads_units_and_descriptions(store):
    from astropy.table import Table

    t = Table.read(os.path.join(store, "depth.parquet"))
    assert str(t["ra"].unit) == "deg" and str(t["limmag"].unit) == "mag"
    assert "detection limit" in t["limmag"].description
    r = Table.read(os.path.join(store, "ratchets.parquet"))
    assert str(r["mjd_first"].unit) == "d" and r["ota_recorded"].dtype == bool and r["ota_recorded"].ndim == 2
    lay = Table.read(os.path.join(store, "layout.parquet"))
    assert set(lay["band"]) <= {"beta", "rho", ""}


@needs_run
def test_a_format_2_store_reads_the_same(store, run, tmp_path):
    """A store with format 2's .npz tables gives the same visits."""
    import pyarrow.parquet as pq

    old = str(tmp_path / "v2")
    shutil.copytree(store, old)
    r = st.read_ratchets(pq.read_table(os.path.join(old, "ratchets.parquet")))
    r["ota_recorded"] = np.packbits(r["ota_recorded"], axis=1)
    np.savez(os.path.join(old, "ratchets.npz"), **r)
    geom, band = st.read_layout(pq.read_table(os.path.join(old, "layout.parquet")))
    idx = json.load(open(os.path.join(old, "index.json")))
    bot = np.full(int(geom.tel_id.max()) + 1, -1, np.int8)
    bot[geom.tel_id] = [-1 if b is None else idx["bands"].index(b) for b in band]
    np.savez(os.path.join(old, "layout.npz"), **geom.arrays(), band_of_tel=bot)
    tt = pq.read_table(os.path.join(old, "tiles.parquet"))
    np.savez(
        os.path.join(old, "tiles.npz"),
        **{k: tt.column(k).to_numpy() for k in ("tanseg_id", "shard", "row_group", "offset", "n_rows")},
    )
    for rel in ("ratchets.parquet", "layout.parquet", "tiles.parquet", "schema.json"):
        os.remove(os.path.join(old, rel))
    idx["format_version"] = 2
    with open(os.path.join(old, "index.json"), "w") as f:
        json.dump(idx, f)
    with SurveyRun(old) as r2:
        for ra, dec in _points(run, 3):
            a, b = run.visits(ra, dec), r2.visits(ra, dec)
            assert len(a) == len(b) > 0
            for col in a.colnames:
                np.testing.assert_array_equal(np.asarray(a[col]), np.asarray(b[col]))
            ta, tb = run.night_log(ra, dec), r2.night_log(ra, dec)
            assert list(ta["status"]) == list(tb["status"])
