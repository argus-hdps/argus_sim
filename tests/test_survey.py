import astropy.time as atime
import astropy.units as u
import numpy as np
import pytest

from argus_sim import c
from argus_sim.survey import draw_seeing, sample_ratchets


class TestRatchetChronologicalOrder:
    """Verify that sample_ratchets() preserves chronological order."""

    @pytest.fixture()
    def ratchet_times_and_nights(self):
        ratchet_len_with_overhead = c.survey.ratchet_len + c.uptime.slew_len
        start = atime.Time("2024-06-01T00:00:00", scale="utc")
        end = atime.Time("2024-06-08T00:00:00", scale="utc")
        nratchets = int((end - start) / (ratchet_len_with_overhead * u.minute))
        times = atime.Time([start + i * ratchet_len_with_overhead * u.minute for i in range(nratchets)])
        times = times[times < end]
        nights = np.arange(len(times))
        return times, nights

    @pytest.mark.parametrize("fraction", [0.1, 0.25, 0.5, 0.75, 1.0])
    @pytest.mark.parametrize("seed", [0, 42, 12345])
    def test_sampled_ratchets_chronological(self, ratchet_times_and_nights, fraction, seed):
        times, nights = ratchet_times_and_nights
        rng = np.random.default_rng(seed)

        sampled_times, _ = sample_ratchets(times, nights, fraction, rng)
        if len(sampled_times) == 0:
            pytest.skip("zero-length sample")

        mjds = np.array([t.mjd for t in sampled_times])
        assert np.all(np.diff(mjds) >= 0), (
            f"Ratchet timestamps are not monotonically non-decreasing (seed={seed}, fraction={fraction})"
        )

    @pytest.mark.parametrize("seed", [0, 42, 99])
    def test_sample_count_matches_fraction(self, ratchet_times_and_nights, seed):
        times, nights = ratchet_times_and_nights
        rng = np.random.default_rng(seed)
        fraction = 0.5

        sampled_times, sampled_nights = sample_ratchets(times, nights, fraction, rng)
        expected = int(np.round(len(times) * fraction))
        assert len(sampled_times) == expected
        assert len(sampled_nights) == expected


class TestSeeingDistribution:
    @pytest.mark.parametrize("seed", [42, 123, 9999])
    def test_lognormal_median_converges_to_seeing_mean(self, seed):
        seeing_mean = c.observatory.seeing_mean
        seeing_std = c.observatory.seeing_std

        rng = np.random.default_rng(seed)
        samples = np.array([draw_seeing(seeing_mean, seeing_std, rng) for _ in range(10_000)])

        median = np.median(samples)
        assert median == pytest.approx(seeing_mean, rel=0.05), (
            f"Sample median {median:.4f} does not converge to seeing_mean {seeing_mean} within 5%"
        )

    def test_draw_seeing_positive(self):
        rng = np.random.default_rng(0)
        for _ in range(1000):
            s = draw_seeing(2.0, 0.3, rng)
            assert s > 0


def test_write_parquet_with_metadata_round_trip(tmp_path):
    import pandas as pd
    import pyarrow.parquet as pq

    from argus_sim.survey import write_parquet_with_metadata

    df = pd.DataFrame({"healpix": [1, 2], "band": ["beta", "rho"], "limmag": [20.1, 19.7]})
    path = tmp_path / "ratchet.parquet"
    write_parquet_with_metadata(df, str(path), {"epoch_start_mjd": "61772.07", "n_epochs": 15})
    table = pq.read_table(path)
    assert table.schema.metadata[b"epoch_start_mjd"] == b"61772.07"
    assert table.schema.metadata[b"n_epochs"] == b"15"
    pd.testing.assert_frame_equal(table.to_pandas(), df)


def _stub_survey():
    from argus_sim.survey import Survey

    sv = Survey(with_cradle=False)
    bands = sorted(set(c.filter_strategy.options))
    sv._sharpness_tables = {b: (np.array([0.0]), np.array([0.5, 4.0]), np.full((1, 2), 0.05)) for b in bands}
    return sv, bands


def test_survey_start_and_end_arguments_are_used():
    from argus_sim.survey import Survey

    t0, t1 = atime.Time("2027-01-01T00:00", scale="utc"), atime.Time("2027-01-03T00:00", scale="utc")
    sv = Survey(start=t0, end=t1, with_cradle=False)
    assert sv.start == t0 and sv.end == t1
    sv = Survey(with_cradle=False)
    assert sv.start == atime.Time(c.survey.start_date, scale="utc")
    assert sv.end == atime.Time(c.survey.end_date, scale="utc")
    assert not hasattr(sv, "basemap")


@pytest.mark.parametrize("when", ["2026-06-15T06:00:00", "2026-06-30T06:00:00"])  # dark (60 s), bright (1 s)
def test_epoch_start_is_the_first_exposure(when):
    import astropy.table as tbl

    from argus_sim.spectral_sky import build_band_params

    sv, bands = _stub_survey()
    bp = build_band_params(bands, sv.throughputs, sv.ab)
    grid = tbl.Table({"alt": np.array([70.0]), "az": np.array([10.0]), "filter": np.array([bands[0]])})
    t = atime.Time(when)
    res = sv._proc_ratchet(0, t, bp, 0.87, 0.15, None, None, 1, n_dark=14, grid_tab=grid)
    e, n = res["exptime_s"], res["n_epochs"]
    assert n * e == pytest.approx(14 * c.survey.base_cadence_s)
    # t is the ratchet's mid-time: its exposures span n * e seconds centred on t
    expected = (t - (n * e / 2 - e / 2) * u.second).mjd
    assert res["epoch_start_mjd"] == pytest.approx(expected, abs=1e-9)


def test_an_empty_shard_fails_early(monkeypatch):
    import copy

    from argus_sim.survey import Survey

    saved = copy.deepcopy(c.survey)
    try:
        c.survey.start_date, c.survey.end_date = "2026-06-15T12:00", "2026-06-16T12:00"  # one night
        c.survey.apply_weather = False
        c.survey.coverage = "exact"
        sv, _ = _stub_survey()

        def boom(*a, **k):
            raise AssertionError("the engine must not start for an empty shard")

        monkeypatch.setattr(Survey, "_run_exact", boom)
        with pytest.raises(ValueError, match="has no nights"):
            Survey(with_cradle=False).run(seed=1, shard=(1, 2))
    finally:
        c.survey = saved


def test_a_failing_engine_setup_raises_its_own_error(monkeypatch, tmp_path):
    import argus_sim.tanseg_coverage as tc

    class Broken(RuntimeError):
        pass

    def broken(*a, **k):
        raise Broken("no device")

    monkeypatch.setattr(tc, "TansegCoverage", broken)
    sv, _ = _stub_survey()
    saved = c.nproc
    c.nproc = 1
    monkeypatch.setattr(c.output, "output_dir", str(tmp_path))
    try:
        t = atime.Time(["2026-06-15T06:00:00"])
        with pytest.raises(Broken):
            sv._run_exact(t, t, np.zeros(1), np.array([14]), np.array([0]), np.array([1]), {}, None, None, {})
    finally:
        c.nproc = saved
