"""Configurations of published runs (versioned_runs/) load, and the data files they name ship with the package."""

from pathlib import Path

import pytest

from argus_sim.config import _PACKAGE_DATA, data_path, get_config
from argus_sim.observatory import load_enclosure_seeing
from argus_sim.throughput import load_relative_illumination

RUNS = sorted((Path(__file__).resolve().parents[1] / "versioned_runs").glob("*/argussim.toml"))


def test_data_path_resolves_packaged_files(tmp_path, monkeypatch):
    """A relative path that exists is used as given; otherwise the packaged file of that name, else unchanged."""
    monkeypatch.chdir(tmp_path)
    assert data_path("site/enclosure_seeing_20260401.csv") == str(_PACKAGE_DATA / "site/enclosure_seeing_20260401.csv")
    (tmp_path / "site").mkdir()
    (tmp_path / "site" / "enclosure_seeing_20260401.csv").write_text("percentile,combined_arcsec\n50,0.1\n")
    assert data_path("site/enclosure_seeing_20260401.csv") == str(Path("site/enclosure_seeing_20260401.csv"))
    assert data_path("missing.csv") == "missing.csv"


@pytest.mark.parametrize("toml", RUNS, ids=[p.parent.name for p in RUNS])
def test_versioned_run_config(toml, tmp_path, monkeypatch):
    """The run's configuration loads, and its relative illumination and enclosure seeing resolve to packaged tables."""
    monkeypatch.chdir(tmp_path)  # resolve as a fresh install would, not against the repository
    cfg = get_config(toml)
    assert cfg is not None and (toml.parent / "run.sh").exists()
    if cfg.telescope.relative_illumination_path:
        assert set(load_relative_illumination(cfg.telescope.relative_illumination_path)) == {"beta", "rho"}
    if cfg.observatory.enclosure_seeing_path:
        q, v = load_enclosure_seeing(cfg.observatory.enclosure_seeing_path)
        assert q[0] == 0 and q[-1] == 1 and v[-1] < 1.0
