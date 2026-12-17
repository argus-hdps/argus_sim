"""The survey driver: argument handling, configuration, the per-night and span summaries, local scratch."""

import copy
import datetime as dt
import json
import os

import numpy as np
import pytest

from argus_sim import c
from argus_sim import skymap_shim as sh
from argus_sim import survey_driver as drv


@pytest.fixture(autouse=True)
def restore_config():
    saved = {k: copy.deepcopy(getattr(c, k)) for k in ("survey", "output", "filter_strategy", "packing_strategy")}
    nproc = c.nproc
    yield
    for k, v in saved.items():
        setattr(c, k, v)
    c.nproc = nproc


def test_resolve_span():
    t0, t1 = drv.resolve_span("2026-06-14T12:00", n_nights=7)
    assert (t0, t1) == (dt.datetime(2026, 6, 14, 12), dt.datetime(2026, 6, 21, 12))
    assert drv.resolve_span("2026-06-14T12:00", end="2026-06-15T12:00")[1] == dt.datetime(2026, 6, 15, 12)
    for bad in (dict(), dict(end="2026-06-15", n_nights=1), dict(n_nights=0), dict(end="2026-06-14T11:00")):
        with pytest.raises(ValueError):
            drv.resolve_span("2026-06-14T12:00", **bad)


def test_parser_requires_one_span_and_outdir():
    p = drv.build_parser()
    a = p.parse_args(["--start", "2026-06-14T12:00", "--n-nights", "7", "--outdir", "o"])
    assert a.n_nights == 7 and a.end is None and a.local_scratch is None and a.coverage is None
    for argv in (
        ["--start", "2026-06-14T12:00", "--outdir", "o"],
        ["--start", "x", "--n-nights", "1", "--end", "y", "--outdir", "o"],
        ["--start", "2026-06-14T12:00", "--n-nights", "1"],
    ):
        with pytest.raises(SystemExit):
            p.parse_args(argv)


def test_configure_defaults_draw_and_record_a_seed(tmp_path):
    b = drv.build_parser().parse_args(["--start", "2026-06-14T12:00", "--n-nights", "1", "--outdir", "o"])
    s2 = drv.configure(b, str(tmp_path))
    assert isinstance(s2["seed"], int) and s2["seed"] >= 0 and s2["coverage"] == "exact"


def test_configure_applies_and_records(tmp_path):
    a = drv.build_parser().parse_args(
        [
            "--start",
            "2026-06-14T12:00",
            "--n-nights",
            "2",
            "--outdir",
            "o",
            "--seed",
            "1",
            "--cycle",
            "beta,beta,rho",
            "--coverage",
            "moc",
            "--nproc",
            "2",
        ]
    )
    s = drv.configure(a, str(tmp_path))
    assert c.survey.start_date == dt.datetime(2026, 6, 14, 12) and c.survey.end_date == dt.datetime(2026, 6, 16, 12)
    assert c.survey.coverage == "moc" and c.filter_strategy.options == ["beta", "beta", "rho"] and c.nproc == 2
    assert c.output.output_dir == str(tmp_path)
    assert s["seed"] == 1 and s["ratchet_len"] == c.survey.ratchet_len and s["reset_min"] == c.survey.reset_min


def _manifest(nights=3):
    rows = []
    for k in range(nights):
        nt = {
            "night": 61205 + k,
            "mjd_min": 61206.15 + k,
            "mjd_max": 61206.42 + k,
            "n_ratchets": 27,
            "moon_frac_min": 0.01 * k,
            "moon_frac_median": 0.02 * k,
            "moon_frac_max": 0.8 * k,
            "n_fast_ratchets": 3 * k,
        }
        for band, depth in (("beta", 24.0), ("rho", 23.0)):
            if k == 1 and band == "rho":
                continue  # a night with no rho coverage is skipped for that band
            nt.update(
                {
                    f"{band}_n_minipix": 100 + k,
                    f"{band}_area_deg2": 1.0 + k,
                    f"{band}_median_limmag": depth + 0.01 * k,
                    f"{band}_p16_limmag": depth - 0.5,
                    f"{band}_p84_limmag": depth + 0.4,
                    f"{band}_median_n_obs": 112.0,
                    f"{band}_mean_n_obs": 113.0,
                }
            )
        rows.append(nt)
    return {
        "coverage": "exact",
        "bands": ["beta", "rho"],
        "nights": rows,
        "band_zeropoints": {
            "beta": {"zp_photons_per_sec": 1e10, "band_qe": 0.8},
            "rho": {"zp_photons_per_sec": 2e10, "band_qe": 0.7},
        },
    }


def test_night_table_has_every_night():
    rows = drv.night_table(_manifest(3))
    assert [(r["night"], r["band"]) for r in rows] == [
        (61205, "beta"),
        (61205, "rho"),
        (61206, "beta"),
        (61207, "beta"),
        (61207, "rho"),
    ]
    assert rows[2]["median_limmag"] == pytest.approx(24.01)
    assert rows[3]["n_fast_ratchets"] == 6 and rows[3]["moon_frac_max"] == pytest.approx(1.6)


def _write_totals(d, tile_ids):
    m = os.path.join(d, "minipix")
    os.makedirs(m, exist_ok=True)
    n = len(tile_ids)
    np.save(os.path.join(m, "tanseg_id.npy"), tile_ids)
    ivar = np.zeros((2, n, sh.N_MINIPIX), np.float32)
    nobs = np.zeros((2, n, sh.N_MINIPIX), np.uint32)
    ivar[0, 0], nobs[0, 0] = 1e-4, 100
    ivar[1, 1], nobs[1, 1] = 3e-5, 50
    np.save(os.path.join(m, "total_ivar.npy"), ivar)
    np.save(os.path.join(m, "total_nobs.npy"), nobs)


def test_span_summary_owned_minipixes(tmp_path):
    tl = sh.tiles(10.0, 10.6)
    tid = tl["tanseg_id"][:2]
    _write_totals(str(tmp_path), tid)
    out = drv.span_summary(str(tmp_path), _manifest())
    from argus_sim.tanseg_coverage import owned_mask

    own = owned_mask(tid)
    assert out["beta"]["n_minipix"] == int(own[0].sum()) and out["rho"]["n_minipix"] == int(own[1].sum())
    rate = c.survey.detection_snr / np.sqrt(np.float32(1e-4)) / c.survey.base_cadence_s / 0.8
    assert out["beta"]["median_limmag"] == pytest.approx(-2.5 * np.log10(rate / 1e10), abs=1e-5)
    assert out["beta"]["median_n_obs"] == 100 and out["rho"]["median_n_obs"] == 50


def _legacy(manifest):
    """Return the manifest as older versions wrote it, with beta named "g"."""
    m = json.loads(json.dumps(manifest).replace('"beta', '"g'))
    assert m["bands"] == ["g", "rho"] and "g_n_minipix" in m["nights"][0]
    return m


def test_legacy_g_band_reads_as_beta(tmp_path):
    """Runs written before the rename call beta "g"; the summaries report it as beta."""
    assert drv.night_table(_legacy(_manifest(3))) == drv.night_table(_manifest(3))
    tid = sh.tiles(10.0, 10.6)["tanseg_id"][:2]
    _write_totals(str(tmp_path), tid)
    assert drv.span_summary(str(tmp_path), _legacy(_manifest())) == drv.span_summary(str(tmp_path), _manifest())


def test_run_with_local_scratch_copies_and_summarises(tmp_path, monkeypatch):
    tl = sh.tiles(10.0, 10.6)

    class FakeSurvey:
        def run(self, seed=None, shard=None):
            _write_totals(c.output.output_dir, tl["tanseg_id"][:2])
            os.makedirs(os.path.join(c.output.output_dir, "epochs"), exist_ok=True)
            return _manifest(3)

    import argus_sim.survey as survey_mod

    monkeypatch.setattr(survey_mod, "Survey", FakeSurvey)
    out, local = tmp_path / "final", tmp_path / "local"
    s = drv.run(
        [
            "--start",
            "2026-06-14T12:00",
            "--n-nights",
            "3",
            "--outdir",
            str(out),
            "--local-scratch",
            str(local),
            "--seed",
            "1",
            "--no-record-stats",
        ]
    )
    assert os.path.isfile(out / "night_summary.csv") and os.path.isfile(out / "span_summary.json")
    assert list(local.iterdir()) == []  # the local working copy is removed after the copy
    prov = json.loads((out / "provenance.json").read_text())
    for key in ("git_hash", "coverage", "ring_layout", "band_assignment", "ratchet_len", "reset_min", "seed"):
        assert key in prov
    assert prov["seed"] == 1 and prov["workdir"] != prov["outdir"]
    assert len(s["nights"]) == 5 and set(s["span"]) == {"beta", "rho", "comb"}  # comb: the matched two-band stack
    with open(out / "night_summary.csv") as f:
        assert len(f.read().strip().splitlines()) == 6


def test_configure_rejects_unknown_cycle_band(tmp_path):
    """A --cycle naming a band that is not a survey band (here beta's old name) fails before the run starts."""
    from argus_sim.config import ConfigException

    a = drv.build_parser().parse_args(
        ["--start", "2026-06-14T12:00", "--n-nights", "2", "--outdir", "o", "--cycle", "g,rho"]
    )
    with pytest.raises(ConfigException, match="Unknown filter bands"):
        drv.configure(a, str(tmp_path))


def test_shard_ratchets_partition_whole_nights():
    from argus_sim.survey import shard_ratchets

    nights = np.repeat([10, 11, 12, 14, 15, 17], [40, 38, 41, 5, 39, 40])
    for n in (1, 2, 3, 4, 6, 9):
        parts = [shard_ratchets(nights, k, n) for k in range(n)]
        np.testing.assert_array_equal(np.concatenate(parts), np.arange(len(nights)))
        for a, b in zip(parts, parts[1:]):
            if len(a) and len(b):
                assert nights[a[-1]] != nights[b[0]]  # never splits a night
    sizes = [len(shard_ratchets(nights, k, 2)) for k in range(2)]
    assert abs(sizes[0] - sizes[1]) <= np.unique(nights, return_counts=True)[1].max()  # balanced to within a night
    with pytest.raises(ValueError):
        shard_ratchets(nights, 2, 2)


def test_parse_shard():
    """--shard k/n parses to (k, n); k must be below n."""
    assert drv.parse_shard("1/3") == (1, 3) and drv.parse_shard(None) is None
    with pytest.raises(ValueError):
        drv.parse_shard("3/3")


# the physics keys of a five-year shard manifest as the exact engine writes them (values made up)
_PHYSICS = {
    "tessellation": "HDPS tanseg/minipix via skymap_shim (panoptes abc123)",
    "psf_model": "delivered",
    "psf_fits_path": "/data/psf.fits",
    "ee50_profile_path": None,
    "psf_assignment_path": "/data/assign.csv",
    "psf_sensor_signs": [1, -1],
    "psf_sharpness_key": "k1",
    "image_motion": {"jitter_arcsec": 0.1},
    "seeing": {"model": "het", "tau_min": 30.0, "enclosure_seeing_path": "/data/enc.csv"},
    "atmosphere_file": "mcdonald.dat",
    "camera_downtime": {"uptime_prob": 0.98},
    "relative_illumination": {"path": "/data/v.csv", "beta": [[0.0, 2.0], [1.0, 0.9]]},
    "transparency_prior": {"dist": "beta", "a": 9.0, "b": 1.0},
    "solar_activity_prior": "epoch",
    "min_moon_sep_deg": 5.0,
    "cadence": {"base_cadence_s": 60.0},
    "ivar_convention": {"version": 2},
    "site": {"latitude": 30.6716, "longitude": -104.0215, "altitude": 2070.0},
}


def _shard_run(tmp_path, monkeypatch, k, n, tid, nights, physics=None, per_shard=None, out_name=None):
    """Run a fake shard: its nights, an epoch record per ratchet, and totals that differ per shard."""

    class FakeSurvey:
        def run(self, seed=None, shard=None):
            assert shard == (k, n) and seed == 1
            d = c.output.output_dir
            m = os.path.join(d, "minipix")
            os.makedirs(m, exist_ok=True)
            np.save(os.path.join(m, "tanseg_id.npy"), tid)
            ivar = np.full((2, len(tid), sh.N_MINIPIX), 1e-4 * (k + 1), np.float32)
            nobs = np.full((2, len(tid), sh.N_MINIPIX), 10 * (k + 1), np.uint32)
            np.save(os.path.join(m, "total_ivar.npy"), ivar)
            np.save(os.path.join(m, "total_nobs.npy"), nobs)
            os.makedirs(os.path.join(d, "epochs"), exist_ok=True)
            for r in range(3 * k, 3 * k + 3):
                np.savez(os.path.join(d, "epochs", f"ratchet_{r:07d}.npz"), ratchet=r)
            man = _manifest(3)
            man["nights"] = [nt for nt in man["nights"] if nt["night"] in nights]
            man.update(ratchets=[3 * k, 3 * k + 2], n_ratchets=3, gpu_device_used_peak_bytes=100 + k)
            man.update(copy.deepcopy(_PHYSICS) if physics is None else physics)
            man.update(per_shard or {})
            with open(os.path.join(d, "exact_manifest.json"), "w") as f:
                json.dump(man, f)
            return man

    import argus_sim.survey as survey_mod

    monkeypatch.setattr(survey_mod, "Survey", FakeSurvey)
    out = tmp_path / (out_name or f"s{k}")
    argv = ["--start", "2026-06-14T12:00", "--n-nights", "3", "--outdir", str(out), "--seed", "1"]
    s = drv.run(argv + ["--shard", f"{k}/{n}"])
    assert s["settings"]["shard"] == [k, n] and "nights" not in s  # summaries wait for the merge
    return out


def test_merge_shards(tmp_path, monkeypatch):
    tid = sh.tiles(10.0, 10.6)["tanseg_id"][:2]
    s0 = _shard_run(tmp_path, monkeypatch, 0, 2, tid, {61205, 61206})
    s1 = _shard_run(tmp_path, monkeypatch, 1, 2, tid, {61207})
    out = tmp_path / "merged"
    with pytest.raises(ValueError):  # a shard missing
        drv.merge([str(s0), "--outdir", str(out), "--no-record-stats"])
    s = drv.merge([str(s1), str(s0), "--outdir", str(out), "--no-record-stats"])
    assert sorted(os.listdir(out / "epochs")) == [f"ratchet_{r:07d}.npz" for r in range(6)]
    assert os.path.samefile(out / "epochs" / "ratchet_0000004.npz", s1 / "epochs" / "ratchet_0000004.npz")
    iv = np.load(out / "minipix" / "total_ivar.npy")
    nobs = np.load(out / "minipix" / "total_nobs.npy")
    np.testing.assert_allclose(iv, np.float32(1e-4) + np.float32(2e-4), rtol=1e-7)
    assert np.all(nobs == 30) and not os.path.exists(out / "minipix" / "total_fast_units.npy")
    man = json.loads((out / "exact_manifest.json").read_text())
    assert [nt["night"] for nt in man["nights"]] == [61205, 61206, 61207] and man["n_ratchets"] == 6
    assert man["gpu_device_used_peak_bytes"] == 101 and len(man["shards"]) == 2
    assert len(s["nights"]) == 5 and set(s["span"]) == {"beta", "rho", "comb"}  # comb: the matched two-band stack
    assert "shard" not in s["settings"]
    with open(out / "night_summary.csv") as f:
        assert len(f.read().strip().splitlines()) == 6
    with pytest.raises(ValueError):  # not empty any more
        drv.merge([str(s0), str(s1), "--outdir", str(out), "--no-record-stats"])


def test_merge_accepts_shards_that_differ_only_per_shard(tmp_path, monkeypatch):
    """Five-year-like shards: same physics, their own GPU, backend, commit and timings."""
    tid = sh.tiles(10.0, 10.6)["tanseg_id"][:2]
    s0 = _shard_run(
        tmp_path,
        monkeypatch,
        0,
        2,
        tid,
        {61205, 61206},
        per_shard={"backend": "cupy", "gpu_device_total_bytes": 16e9, "git_start": {"git_hash": "a"}},
    )
    s1 = _shard_run(
        tmp_path,
        monkeypatch,
        1,
        2,
        tid,
        {61207},
        per_shard={"backend": "numpy", "gpu_device_total_bytes": None, "git_start": {"git_hash": "b"}},
    )
    drv.merge([str(s0), str(s1), "--outdir", str(tmp_path / "m"), "--no-record-stats"])
    man = json.loads((tmp_path / "m" / "exact_manifest.json").read_text())
    assert [sd["git_start"]["git_hash"] for sd in man["shards"]] == ["a", "b"] and "git_hash" in man["git_start"]


@pytest.mark.parametrize(
    "key, value",
    [
        ("seeing", {"model": "barker", "tau_min": 30.0, "enclosure_seeing_path": None}),
        ("camera_downtime", None),
        ("relative_illumination", None),
        ("atmosphere_file", "kpno.dat"),
        ("psf_model", "gaussian"),
        ("min_moon_sep_deg", 3.0),
        ("cadence", {"base_cadence_s": 30.0}),
        ("ivar_convention", {"version": 1}),
        ("site", {"latitude": 31.0, "longitude": -104.0, "altitude": 2070.0}),
    ],
)
def test_merge_rejects_shards_with_different_physics(tmp_path, monkeypatch, key, value):
    tid = sh.tiles(10.0, 10.6)["tanseg_id"][:2]
    s0 = _shard_run(tmp_path, monkeypatch, 0, 2, tid, {61205, 61206})
    other = copy.deepcopy(_PHYSICS)
    other[key] = value
    s1 = _shard_run(tmp_path, monkeypatch, 1, 2, tid, {61207}, physics=other)
    with pytest.raises(ValueError, match=key):
        drv.merge([str(s0), str(s1), "--outdir", str(tmp_path / "m"), "--no-record-stats"])


def test_manifest_differences_ignores_per_shard_fields():
    a = {"bands": ["beta"], "nights": [1], "ratchets": [0, 2], "gpu_device_used_peak_bytes": 5, "x": 1}
    b = {"bands": ["beta"], "nights": [2], "ratchets": [3, 4], "gpu_device_used_peak_bytes": 6, "x": 2, "y": 0}
    assert drv.manifest_differences(a, b) == ["x", "y"]


def test_shard_needs_a_seed(tmp_path):
    a = drv.build_parser().parse_args(
        ["--start", "2026-06-14T12:00", "--n-nights", "2", "--outdir", "o", "--shard", "0/2"]
    )
    with pytest.raises(ValueError, match="--seed"):
        drv.configure(a, str(tmp_path))


def test_gpu_pool_key_renamed_and_old_shard_summaries_still_merge(tmp_path, monkeypatch):
    tid = sh.tiles(10.0, 10.6)["tanseg_id"][:2]
    s0 = _shard_run(tmp_path, monkeypatch, 0, 2, tid, {61205, 61206})
    s1 = _shard_run(tmp_path, monkeypatch, 1, 2, tid, {61207})
    ss0 = json.loads((s0 / "span_summary.json").read_text())
    assert "gpu_pool_bytes_at_exit" in ss0 and "gpu_pool_peak_bytes" not in ss0
    ss0.pop("gpu_pool_bytes_at_exit")
    ss0["gpu_pool_peak_bytes"] = 123  # a shard written before the rename
    (s0 / "span_summary.json").write_text(json.dumps(ss0))
    # The merge keeps the largest pool size of any shard; on a CUDA host s1 records its real pool, so pin it to 0.
    ss1 = json.loads((s1 / "span_summary.json").read_text())
    ss1["gpu_pool_bytes_at_exit"] = 0
    (s1 / "span_summary.json").write_text(json.dumps(ss1))
    s = drv.merge([str(s0), str(s1), "--outdir", str(tmp_path / "m"), "--no-record-stats"])
    assert s["gpu_pool_bytes_at_exit"] == 123


def _write_mixed_totals(d, tile_ids, scaled):
    """One minipix row with 15 base (60 s) and 900 fast (1 s) exposures of weights w60, w1."""
    m = os.path.join(d, "minipix")
    os.makedirs(m, exist_ok=True)
    n = len(tile_ids)
    np.save(os.path.join(m, "tanseg_id.npy"), tile_ids)
    w60, w1 = 1e-6, 2e-4
    ivar = np.zeros((2, n, sh.N_MINIPIX), np.float32)
    nobs = np.zeros((2, n, sh.N_MINIPIX), np.uint32)
    fast = np.zeros((2, n, sh.N_MINIPIX), np.uint32)
    ivar[:, 0] = (15 * w60 + 900 * w1 / 3600) if scaled else (15 * w60 + 900 * w1)
    nobs[:, 0], fast[:, 0] = 15, 15
    np.save(os.path.join(m, "total_ivar.npy"), ivar)
    np.save(os.path.join(m, "total_nobs.npy"), nobs)
    np.save(os.path.join(m, "total_fast_units.npy"), fast)
    return w60, w1


def test_span_summary_mixed_cadence_new_and_old_runs(tmp_path):
    from argus_sim.tanseg_coverage import IVAR_CONVENTION, IVAR_CONVENTION_KEY

    tid = sh.tiles(10.0, 10.6)["tanseg_id"][:1]
    man = _manifest()
    man[IVAR_CONVENTION_KEY] = IVAR_CONVENTION
    man["cadence"] = {"base_cadence_s": 60.0, "fast_cadence_s": 1.0}
    w60, w1 = _write_mixed_totals(str(tmp_path), tid, scaled=True)
    out = drv.span_summary(str(tmp_path), man)
    rate = c.survey.detection_snr / np.sqrt(15 * 60**2 * w60 + 900 * w1) / 0.8  # hand-computed SNR^2 sum
    assert out["beta"]["median_limmag"] == pytest.approx(-2.5 * np.log10(rate / 1e10), abs=1e-4)
    mb, mr = out["beta"]["median_limmag"], out["rho"]["median_limmag"]  # one minipix: medians stack as the limits do
    assert out["comb"]["median_limmag"] == pytest.approx(1.25 * np.log10(10 ** (0.8 * mb) + 10 ** (0.8 * mr)), abs=1e-4)
    old_dir = tmp_path / "old"
    _write_mixed_totals(str(old_dir), tid, scaled=False)
    old = drv.span_summary(str(old_dir), _manifest())  # no convention key: read the old (biased) way
    legacy = c.survey.detection_snr / np.sqrt(15 * w60 + 900 * w1) / ((15 * 60 + 900) / 915) / 0.8
    assert old["beta"]["median_limmag"] == pytest.approx(-2.5 * np.log10(legacy / 1e10), abs=1e-4)


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="counts open files through /proc")
def test_record_stats_closes_the_epoch_records(tmp_path):
    tid = sh.tiles(10.0, 10.6)["tanseg_id"][:2]
    files = []
    for r in range(3):
        f = tmp_path / f"ratchet_{r:07d}.npz"
        np.savez(
            f,
            tanseg_id=tid,
            band=np.array([0, 1], np.int8),
            partial_from=np.int32(2),
            partial_mask=np.zeros((0, sh.N_MINIPIX // 8), np.uint8),
            mjd_first=61206.2,
            night=61205,
        )
        files.append(str(f))
    before = len(os.listdir("/proc/self/fd"))
    st = drv._night_record_stats(61205, files, np.sort(tid))
    assert st["n_ratchets"] == 3 and len(os.listdir("/proc/self/fd")) <= before
