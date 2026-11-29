import astropy.time as atime
import astropy.units as u
import pytest

from argus_sim import CradlePointing, c


def test_cradle_pointing_grid_initialization():
    """Test the initialization of CradlePointing in grid mode."""
    cradle_pointing = CradlePointing(tiling="grid", n_telescopes=650)
    assert cradle_pointing.long_axis_extent.value == pytest.approx(3.26, rel=1e-2)
    assert cradle_pointing.short_axis_extent.value == pytest.approx(2.44, rel=1e-2)
    assert cradle_pointing.short_axis_overlap == 0.257 * u.deg
    assert cradle_pointing.long_axis_overlap == 0.257 * u.deg
    assert cradle_pointing.n_telescopes == 650
    assert cradle_pointing.tiling == "grid"


def test_cradle_pointing_grid_to_hpx_table_at():
    """Test the to_hpx_table_at method with grid tiling."""
    cradle_pointing = CradlePointing(tiling="grid", n_telescopes=650)
    time = atime.Time("2024-06-15T03:00:00", scale="utc")  # fixed, so the test is reproducible
    grid_table = cradle_pointing.to_hpx_table_at(time)
    assert "ra" in grid_table.colnames
    assert "dec" in grid_table.colnames
    assert "alt" in grid_table.colnames
    assert "az" in grid_table.colnames
    assert "healpix" in grid_table.colnames


def test_cradle_pointing_ring_initialization(default_cradle):
    """Test CradlePointing defaults to ring tiling."""
    cradle_pointing = default_cradle
    assert cradle_pointing.tiling == "ring"
    assert len(cradle_pointing.cam_pointings) == 1200
    assert "subarray_n" in cradle_pointing.cam_pointings.colnames
    assert "rot_deg" in cradle_pointing.cam_pointings.colnames
    assert "filter" in cradle_pointing.cam_pointings.colnames


def test_cradle_pointing_ring_to_hpx_table_at(default_hpx_table):
    """Test to_hpx_table_at works with ring tiling (at a fixed time, not Time.now())."""
    table = default_hpx_table
    assert "ra" in table.colnames
    assert "dec" in table.colnames
    assert "alt" in table.colnames
    assert "az" in table.colnames
    assert "healpix" in table.colnames


@pytest.mark.parametrize("n_telescopes", [50, 650, 900])
def test_collecting_area_scales_with_n_telescopes(n_telescopes):
    """Collecting area equals N times the single-telescope annular area."""
    cradle = CradlePointing(tiling="grid", n_telescopes=n_telescopes)
    n = len(cradle.cam_pointings)

    expected = (n * c.telescope.collecting_area).to("m^2")

    assert cradle.collecting_area.unit == expected.unit
    assert cradle.collecting_area.value == pytest.approx(expected.value, rel=1e-10)


if __name__ == "__main__":
    pytest.main()


def test_grid_hpx_table_averages_ra_and_az_on_the_circle():
    """Samples either side of RA 0 in one HEALPix cell average to RA ~0, not ~180."""
    import astropy.coordinates as crds
    import astropy.table as tbl
    import astropy_healpix as ahpx
    import numpy as np

    from argus_sim.observatory import Observatory

    obs = Observatory()
    time = atime.Time("2024-06-15T03:00:00", scale="utc")
    hpx = ahpx.HEALPix(order="nested", nside=2**c.survey.sim_depth, frame="cirs")
    # a cell whose centre sits on RA 0 straddles it
    dec0 = next(
        d
        for d in np.arange(10.0, 40.0, 0.05)
        if abs(hpx.healpix_to_lonlat(hpx.lonlat_to_healpix(0 * u.deg, d * u.deg))[0].deg) < 1e-9
    )
    dec0 = hpx.healpix_to_lonlat(hpx.lonlat_to_healpix(0 * u.deg, dec0 * u.deg))[1].deg
    pts = crds.SkyCoord(ra=[359.999, 0.001] * u.deg, dec=[dec0, dec0] * u.deg, frame="cirs", obstime=time)
    altaz = pts.transform_to(crds.AltAz(obstime=time, location=obs.el))
    assert len(set(hpx.lonlat_to_healpix(pts.ra, pts.dec))) == 1
    cp = CradlePointing.__new__(CradlePointing)
    cp.__dict__.update(
        filter_maps=None, observatory=obs, hpx=hpx, hpx_pointings=tbl.Table({"alt": altaz.alt.deg, "az": altaz.az.deg})
    )
    out = cp.to_hpx_table_at(time)
    assert len(out) == 1
    assert min(out["ra"][0], 360 - out["ra"][0]) < 0.01
