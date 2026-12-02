"""The packaged sample of per-telescope PSF tables, and binning tables to a coarser sampling."""

import numpy as np
import pytest
from astropy.io import fits

from argus_sim.config import TelescopeUnit
from argus_sim.psf import DeliveredPSF
from argus_sim.psf_assignment import SAMPLE, bin_psf_table, make_psf_assignment, sample_tables


def test_sample_tables_load_with_positions():
    """Six tables at OVERSAMP 4, each with 28 sensor positions per band."""
    tables = sample_tables()
    assert len(tables) == 6
    tel = TelescopeUnit()
    for p in tables:
        psf = DeliveredPSF(fits_path=str(p), plate_scale=tel.plate_scale, pixel_size=tel.pixel_size)
        for band in ("beta", "rho"):
            assert len(psf.field_angles(band)) == 28 and psf.sensor_positions(band).shape == (28, 2)
        assert fits.getheader(p, 1)["OVERSAMP"] == 4


def test_sample_assignment_covers_the_layout():
    """The sample assigns a table to every OTA of the adopted layout and uses all six."""
    from argus_sim.coverage_exact import Layout

    layout = Layout.from_config("A170r_1200", ["beta", "rho", "beta", "rho"])
    rows = make_psf_assignment(layout, sample_tables(), seed=0)
    assert len(rows) == len(layout.tel_id) and {r[2] for r in rows} == {str(p) for p in sample_tables()}
    assert SAMPLE == "sample"


def _table(path, n=32, over=8):
    """Write a two-row table with a Gaussian at the image centre."""
    yy, xx = np.mgrid[:n, :n] - (n - 1) / 2
    img = np.exp(-(xx**2 + yy**2) / (2 * 3.0**2)).astype(np.float32)
    cols = [
        fits.Column("BAND", "8A", array=["beta", "rho"]),
        fits.Column("THETA", "D", unit="deg", array=[0.0, 1.0]),
        fits.Column("PSF", f"{n * n}E", array=np.stack([img.ravel(), 2 * img.ravel()])),
        fits.Column("X_MM", "E", unit="mm", array=[0.0, 1.0]),
        fits.Column("Y_MM", "E", unit="mm", array=[0.0, -1.0]),
    ]
    h = fits.BinTableHDU.from_columns(cols)
    h.header["OVERSAMP"], h.header["NPIX"], h.header["PIXSCALE"] = over, n, 0.47
    fits.HDUList([fits.PrimaryHDU(), h]).writeto(path)


def test_binning_sums_blocks_and_keeps_pixel_boundaries(tmp_path):
    """Binned and cropped, every remaining detector pixel holds the flux it held before."""
    src, dst = tmp_path / "a.fits", tmp_path / "b.fits"
    _table(src)
    bin_psf_table(src, dst, factor=2, npix=8)  # 32 -> 16 samples at OVERSAMP 4, crop one pixel per side
    with fits.open(src) as a, fits.open(dst) as b:
        h = b[1].header
        assert (h["OVERSAMP"], h["NPIX"], h["PIXSCALE"]) == (4, 8, pytest.approx(0.94))
        full = a[1].data["PSF"][0].reshape(32, 32)
        binned = b[1].data["PSF"][0].reshape(8, 8)
        # detector pixels (8 x 8 originals, 4 x 4 binned) hold the same flux
        pix_full = full.reshape(4, 8, 4, 8).sum((1, 3))[1:3, 1:3]
        pix_bin = binned.reshape(2, 4, 2, 4).sum((1, 3))
        np.testing.assert_allclose(pix_bin, pix_full, rtol=1e-5)
        np.testing.assert_array_equal(b[1].data["X_MM"], a[1].data["X_MM"])
        assert list(b[1].data["BAND"]) == ["beta", "rho"]


def test_binning_refuses_a_crop_off_the_pixel_grid(tmp_path):
    """A crop that would shift the pixel grid is refused."""
    src = tmp_path / "a.fits"
    _table(src)
    with pytest.raises(ValueError, match="whole pixels"):
        bin_psf_table(src, tmp_path / "b.fits", factor=2, npix=14)  # one sample (a quarter pixel) per side
