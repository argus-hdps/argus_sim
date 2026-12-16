"""The prototype joint atmosphere fit in examples/atmosphere_joint_fit.py (skipped without jax)."""

import importlib.util
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pytest

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "atmosphere_joint_fit.py"


def _tiny_fit():
    """Fit one tiny ratchet (20 cameras x 30 stars); returns fit-minus-truth errors.  Runs in a spawned process."""
    try:
        import jax
    except ImportError:
        return None
    jax.config.update("jax_enable_x64", True)
    spec = importlib.util.spec_from_file_location("atmosphere_joint_fit", EXAMPLE)
    jf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(jf)
    fwd = jf.Forward()
    data = jf.make_ratchet(np.random.default_rng(3), n_cam=20, n_star=30, geometry="uniform", model=fwd.m)
    chrom = jf.evaluate(fwd, data, jf.fit_ratchet(fwd, data, chromatic=True))
    grey = jf.evaluate(fwd, data, jf.fit_ratchet(fwd, data, chromatic=False))
    return chrom, grey


def test_tiny_joint_fit_recovers_tau():
    """tau_a500 within 40% and the beta colour term at least 2x better than grey-only, on a 20-camera ratchet.

    jax runs in a spawned subprocess (as in test_atmosphere_model.py): a later os.fork in the pytest process could
    otherwise deadlock on jax's thread pool.
    """
    if importlib.util.find_spec("jax") is None:
        pytest.skip("jax is not installed (optional extra 'atm')")
    with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as ex:
        out = ex.submit(_tiny_fit).result()
    if out is None:
        pytest.skip("jax is not importable")
    chrom, grey = out
    # this seed's tau_a500 is a factor ~3 from the climatology centre (the grey-only value): the data move it
    assert abs(grey["dlog_tau"]) > 0.7
    assert abs(chrom["dlog_tau"]) < np.log(1.4)
    assert 0.5 < chrom["chi2_per_dof"] < 1.5
    assert chrom["ct_rms_beta"] < 0.5 * grey["ct_rms_beta"]
    assert chrom["ct_rms_beta"] < 6.0  # mmag
