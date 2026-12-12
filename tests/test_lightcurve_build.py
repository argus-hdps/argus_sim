"""argus_sim.lightcurve: build caches, night statuses, binning splits and other store details without a run.

Store-level checks of the same fixes are in test_lightcurve_store.py and need ARGUS_LC_RUN.
"""

import json
import os
from multiprocessing.pool import ThreadPool
import threading

import astropy.table as tbl
import numpy as np
import pytest

from argus_sim.lightcurve import bin_lightcurve
from argus_sim.lightcurve import depth as dp
from argus_sim.lightcurve import geometry as g
from argus_sim.lightcurve import store as st
from argus_sim.lightcurve.run import night_status

# --- caches keyed on their inputs -------------------------------------------------------------------------------------


def test_digest_changes_with_any_input():
    """The cache key changes with every input and not otherwise."""
    base = {"layout": np.arange(6.0).reshape(2, 3), "site": {"latitude": 31.0}, "check_every": 500}
    k = st._digest(base)
    assert k == st._digest({**base, "layout": np.arange(6.0).reshape(2, 3)})
    assert k != st._digest({**base, "layout": np.arange(6.0).reshape(3, 2)})
    assert k != st._digest({**base, "site": {"latitude": 31.5}})
    assert k != st._digest({**base, "check_every": 7})


def test_stored_key_reads_back_and_misses_cleanly(tmp_path):
    """A cache file's stored key reads back; a missing file or key gives None."""
    p = str(tmp_path / "c.npz")
    assert st._stored_key(p) is None
    np.savez(p, a=np.zeros(2))
    assert st._stored_key(p) is None
    np.savez(p, a=np.zeros(2), cache_key=np.str_("abc"))
    assert st._stored_key(p) == "abc"


def test_run_identity_follows_the_records(tmp_path):
    """The run identity changes when an epoch record changes size."""
    (tmp_path / "epochs").mkdir()
    f = tmp_path / "epochs" / "ratchet_0000000.npz"
    f.write_bytes(b"x" * 10)
    (tmp_path / "exact_manifest.json").write_text("{}")
    a = st.run_identity(str(tmp_path), [str(f)])
    f.write_bytes(b"x" * 11)
    assert st.run_identity(str(tmp_path), [str(f)]) != a


def test_sorted_shards_of_another_plan_are_removed(tmp_path):
    """Sorted shards keyed on another plan are discarded."""
    d = tmp_path / "sorted"
    (d / "pairs").mkdir(parents=True)
    shard = d / "pairs" / "shard_0000.parquet"
    shard.write_bytes(b"old")
    st._reset_stale_sorted(str(d), "plan-a")
    assert not shard.exists()
    shard.write_bytes(b"new")
    st._reset_stale_sorted(str(d), "plan-a")
    assert shard.exists()
    st._reset_stale_sorted(str(d), "plan-b")
    assert not shard.exists()


def test_compact_outputs_are_removed_after_a_failed_check(tmp_path):
    """A tolerance failure deletes the compacted shards, so a re-run recomputes them."""
    idx, build = tmp_path / "store", tmp_path / "store" / "build"
    (idx / "pairs").mkdir(parents=True)
    (build / "compact").mkdir(parents=True)
    for s in range(2):
        open(st.shard_path(str(idx), s), "w").close()
        open(build / "compact" / f"shard_{s:04d}.npz", "w").close()
    st._remove_compact_outputs(str(idx), str(build), 2)
    assert os.listdir(idx / "pairs") == [] and os.listdir(build / "compact") == []


def _fake_run(tmp_path):
    run = tmp_path / "run"
    (run / "epochs").mkdir(parents=True)
    (run / "epochs" / "ratchet_0000000.npz").write_bytes(b"")
    zp = {"zp_photons_per_sec": 8e8, "band_qe": 0.8}
    (run / "exact_manifest.json").write_text(
        json.dumps({"bands": ["beta", "rho"], "band_zeropoints": {"beta": zp, "rho": zp}})
    )
    (run / "provenance.json").write_text(json.dumps({"ring_layout": "A170r_1200"}))
    return run


def test_a_census_that_fails_the_mask_check_is_not_kept(tmp_path, monkeypatch):
    """census.npz is written only after the mask check passes."""
    run = _fake_run(tmp_path)
    calls = []

    def census(pool, files, universe, check_every):
        calls.append(1)
        return {
            "tile_counts": np.zeros(len(universe), np.int64),
            "n_partial": np.zeros(1, np.int64),
            "check_bits": np.int64(1000),
            "check_bad": np.int64(500),
        }

    monkeypatch.setattr(st, "_run_census", census)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="partial masks differ"):
            st.build_index(str(run), index_dir=str(tmp_path / "store"), workers=1)
    assert not (tmp_path / "store" / "build" / "census.npz").exists()
    assert len(calls) == 2  # the second build recomputed the census rather than reusing a failed one


# --- night statuses ---------------------------------------------------------------------------------------------------

PLANNED = np.array([10, 11, 12, 13])
RN = np.array([10, 11, 12, 12])  # night 13 has no ratchet: weather


def _status(rpos, rec, unrec, masked, **kw):
    kw = {"complete": True, "flags_known": True, "downtime_off": False, **kw}
    n_slots = np.array([5, 0, 0, 0])
    return night_status(
        PLANNED,
        RN,
        n_slots,
        np.asarray(rpos),
        np.asarray(rec, bool),
        np.asarray(unrec, bool),
        np.asarray(masked, bool),
        **kw,
    ).tolist()


def test_a_down_camera_is_camera_down_not_an_error():
    """A night covered only by OTAs that recorded nothing is camera_down."""
    assert _status([1, 2, 3], [0, 0, 0], [1, 0, 0], [0, 0, 0]) == [
        "observed",
        "camera_down",
        "not_in_footprint",
        "weather",
    ]


def test_moon_masked_ratchets_are_moon_even_when_their_otas_recorded_nothing():
    """Moon masking takes precedence over a silent OTA."""
    assert _status([1, 2, 3], [1, 0, 0], [1, 1, 0], [1, 1, 0])[1:3] == ["moon", "moon"]


def test_a_recording_ota_without_a_record_still_raises():
    """An OTA that recorded pairs but not this position is a store error."""
    with pytest.raises(RuntimeError, match="does not match the run"):
        _status([1, 2, 3], [0, 1, 0], [0, 0, 0], [0, 0, 0])


def test_without_ota_flags_unexplained_nights_are_unrecorded():
    """Old stores without OTA flags report unrecorded, unless downtime was off."""
    assert _status([1, 2, 3], [1, 0, 0], [0, 0, 0], [0, 0, 0], flags_known=False)[1] == "unrecorded"
    with pytest.raises(RuntimeError):
        _status([1, 2, 3], [1, 0, 0], [0, 0, 0], [0, 0, 0], flags_known=False, downtime_off=True)


def test_a_partial_store_does_not_judge_unobserved_nights():
    """A store that is not complete never calls a night weather or an error."""
    assert _status([], [], [], [], complete=False) == ["observed", "unrecorded", "unrecorded", "unrecorded"]


# --- binning never mixes positions or tiles ---------------------------------------------------------------------------


def _lc(n=20):
    k = np.arange(n)
    return tbl.Table(
        {
            "mjd": 62000.0 + k / 1440.0,
            "band": np.full(n, "beta"),
            "flux_obs_ujy": np.where(k % 2 == 0, 10.0, 100.0),
            "flux_err_ujy": np.ones(n),
            "night": np.full(n, 61999),
            "source": k % 2,
            "tanseg_id": np.full(n, 7),
        }
    )


def test_binning_keeps_sources_apart():
    """Binning groups by source as well as band and night."""
    out = bin_lightcurve(_lc(), by="night")
    assert len(out) == 2
    np.testing.assert_array_equal(np.asarray(out["source"]), [0, 1])
    np.testing.assert_allclose(np.asarray(out["flux_ujy"]), [10.0, 100.0])
    assert np.all(np.asarray(out["tanseg_id"]) == 7) and np.all(np.asarray(out["n"]) == 10)
    lc = _lc()
    lc.remove_columns(["source", "tanseg_id"])
    assert len(bin_lightcurve(lc, by="night")) == 1


# --- the manifest leaves temporary files out --------------------------------------------------------------------------


def test_manifest_skips_temporary_files(tmp_path):
    """Temporary files from an interrupted build stay out of the manifest."""
    for name in ("tiles.parquet", "tiles.npz.tmp.npz", "index.json.tmp"):
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "build").mkdir()
    (tmp_path / "build" / "census.npz").write_bytes(b"x")
    man = st.write_manifest(str(tmp_path))
    assert [f["path"] for f in man["files"]] == ["tiles.parquet"]


# --- at most a window of extracted ratchets in flight -----------------------------------------------------------------


def test_bounded_imap_keeps_order_and_bounds_the_tasks_in_flight():
    """Results come back in order with at most the window of tasks in flight."""
    lock, state = threading.Lock(), {"live": 0, "peak": 0}

    def work(x):
        with lock:
            state["live"] += 1
            state["peak"] = max(state["peak"], state["live"])
        return x * x

    with ThreadPool(4) as pool:
        out = []
        for y in st.bounded_imap(pool, work, range(50), window=3):
            out.append(y)
            with lock:
                state["live"] -= 1
    assert out == [x * x for x in range(50)]
    assert state["peak"] <= 3


# --- the depth threshold is the run's ---------------------------------------------------------------------------------


def test_tile_depth_uses_the_given_threshold():
    """Tile depths follow the configured detection threshold."""
    sums = np.ones((4, 1, 1, 64, 64))
    owned = np.ones((64, 64), bool)
    counts = {(0, 0): (1, 1, 0, 1)}
    zp = [(8e8, 0.8)]
    m5 = dp.tile_rows(1, sums, owned, counts, zp)[0][3]
    m10 = dp.tile_rows(1, sums, owned, counts, zp, nsigma=10.0)[0][3]
    assert m5 - m10 == pytest.approx(2.5 * np.log10(2.0))


# --- relative illumination keyed by either band name ------------------------------------------------------------------


def test_relative_illumination_falls_back_to_the_canonical_band():
    """The V(theta) curve is found by raw band name, then canonical name."""
    table = {"beta": ("th", "v")}
    assert st._band_curve(table, "g", "beta") == ("th", "v")
    assert st._band_curve({"g": 1, "beta": 2}, "g", "beta") == 1
    with pytest.raises(KeyError):
        st._band_curve(table, "r", "rho")


# --- an empty plan says so --------------------------------------------------------------------------------------------


def test_a_plan_with_no_rows_is_a_clear_error():
    """An empty tile range is refused with a clear message."""
    with pytest.raises(ValueError, match="No tile has pair rows"):
        st._plan(np.zeros(5, np.int64), 100, 100, 10)


# --- peak memory in GB on every platform ------------------------------------------------------------------------------


@pytest.mark.parametrize(("platform", "maxrss", "gb"), [("linux", 2_000_000, 2.048), ("darwin", 2_000_000_000, 2.0)])
def test_peak_rss_units(monkeypatch, platform, maxrss, gb):
    """ru_maxrss is bytes on macOS and KiB elsewhere."""

    class Usage:
        ru_maxrss = maxrss

    monkeypatch.setattr(st.sys, "platform", platform)
    monkeypatch.setattr(st.resource, "getrusage", lambda who: Usage)
    assert st._rss_gb() == pytest.approx(gb)


# --- the depth follows the run's ivar convention ----------------------------------------------------------------------


def test_tile_depth_follows_the_run_ivar_convention():
    """A scaled (version 2) sum divides by t_base; an unscaled one by the count-weighted mean exposure time."""
    sums = np.ones((4, 1, 1, 64, 64))
    owned = np.ones((64, 64), bool)
    counts = {(0, 0): (1, 1, 1, 2)}
    zp = [(8e8, 0.8)]
    new = dp.tile_rows(1, sums, owned, counts, zp, ivar_scaled=True)[0][3]
    old = dp.tile_rows(1, sums, owned, counts, zp, ivar_scaled=False)[0][3]
    assert new - old == pytest.approx(2.5 * np.log10(60.0 / 30.5))  # one 60-s and one 1-s exposure: mean 30.5 s


# --- site --------------------------------------------------------------------------------------------------------------

MCD = {"latitude": 30.6716, "longitude": -104.0215, "altitude": 2070.0}


def test_rotations_use_the_given_site_not_the_configuration():
    """ratchet_rotation follows an explicit site; without one it is the configuration's (31.0, -104.0 by default)."""
    from argus_sim import c

    default = {k: float(getattr(c.observatory, k)) for k in ("latitude", "longitude", "altitude")}
    mjd, theta = 62000.2, 3.0
    assert np.allclose(g.ratchet_rotation(mjd, theta), g.ratchet_rotation(mjd, theta, default))
    R = g.ratchet_rotation(mjd, theta, MCD)
    assert np.allclose(R @ R.T, np.eye(3))
    assert np.abs(R - g.ratchet_rotation(mjd, theta)).max() > 1e-3  # 0.33 deg of latitude is not negligible


def test_the_store_takes_its_site_from_the_run(monkeypatch):
    """The build reads the site from exact_manifest.json, and falls back to the configuration with a warning."""
    warned = []
    monkeypatch.setattr(st.log, "warning", warned.append)
    assert st.run_site({"site": MCD}) == MCD and not warned
    assert set(st.run_site({})) == {"latitude", "longitude", "altitude"}
    assert "does not record its site" in warned[0]
