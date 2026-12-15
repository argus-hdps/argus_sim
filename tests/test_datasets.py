"""Data products: manifests, packing into tar parts, and installing from a record or a local copy."""

import hashlib
import io
import json
import tarfile

import pytest

from argus_sim import datasets as ds


def _product(root, n=5, size=3000):
    """Make a small product directory: files in a subdirectory plus a loose CSV."""
    (root / "tables").mkdir(parents=True)
    for k in range(n):
        (root / "tables" / f"psf_{k}.fits").write_bytes(bytes([k]) * (size + k))
    (root / "assign.csv").write_text("tel_id,band,psf_path\n0,beta,tables/psf_0.fits\n")
    return root


@pytest.fixture
def registered(monkeypatch):
    """Register a product under a test name (no published record)."""
    d = ds.Dataset("test-product", "test", None, "MANIFEST.json", "1 kB")
    monkeypatch.setitem(ds.DATASETS, d.name, d)
    return d


def test_manifest_and_verify(tmp_path):
    """The manifest lists every file; verify reports missing files and changed contents."""
    src = _product(tmp_path / "p")
    man = ds.write_manifest(src, exclude=("assign",))
    assert [f["path"] for f in man["files"]] == [f"tables/psf_{k}.fits" for k in range(5)]
    assert man["total_bytes"] == sum(3000 + k for k in range(5))
    assert ds.verify(src) == []
    (src / "tables" / "psf_2.fits").write_bytes(b"\x09" * 3002)  # same size, different content
    assert ds.verify(src, hashes=False) == []
    assert ds.verify(src) == ["sha256 of tables/psf_2.fits differs from the manifest"]
    (src / "tables" / "psf_3.fits").unlink()
    assert "missing tables/psf_3.fits" in ds.verify(src)


def test_pack_splits_into_parts_and_fetch_installs_them(tmp_path, registered):
    """Parts hold whole files up to the part size; a local copy of the upload installs and verifies."""
    src = _product(tmp_path / "test-product")
    up = tmp_path / "upload"
    written = ds.pack(src, up, part_bytes=7000, loose=("assign.csv",))
    names = sorted(p.name for p in written)
    assert names == ["MANIFEST.json", "assign.csv"] + [f"test-product_part{k:02d}.tar" for k in (1, 2, 3)]
    with tarfile.open(up / "test-product_part01.tar") as t:
        assert t.getnames() == ["tables/psf_0.fits", "tables/psf_1.fits"]  # at most part_bytes, whole files

    dest = ds.fetch("test-product", root=tmp_path / "installed", source=up)
    assert ds.verify(dest) == [] and (dest / "assign.csv").read_text().startswith("tel_id")
    assert sorted(p.name for p in up.iterdir()) == names  # a local source is left as it was
    assert ds.fetch("test-product", root=dest, source=tmp_path / "nowhere") == dest  # installed: nothing to do


def test_fetch_from_a_record(tmp_path, registered):
    """A Zenodo-style record (served from file:// URLs) is downloaded, checked, unpacked and verified."""
    up = tmp_path / "upload"
    ds.pack(_product(tmp_path / "test-product"), up, part_bytes=10**9)
    api = tmp_path / "api"
    (api / "records").mkdir(parents=True)
    files = [
        {
            "key": p.name,
            "size": p.stat().st_size,
            "checksum": "md5:" + hashlib.md5(p.read_bytes()).hexdigest(),
            "links": {"self": p.as_uri()},
        }
        for p in sorted(up.iterdir())
    ]
    (api / "records" / "42").write_text(json.dumps({"files": files}))
    with pytest.raises(RuntimeError, match="no published Zenodo record"):
        ds.fetch("test-product", root=tmp_path / "a", api=api.as_uri())
    dest = ds.fetch("test-product", root=tmp_path / "a", record="42", api=api.as_uri())
    assert ds.verify(dest) == [] and not (dest / ".download").exists()

    files[0]["checksum"] = "md5:" + "0" * 32
    (api / "records" / "42").write_text(json.dumps({"files": files}))
    with pytest.raises(RuntimeError, match="checksum differs"):
        ds.fetch("test-product", root=tmp_path / "b", record="42", api=api.as_uri())


def test_unpacking_refuses_paths_outside_the_product(tmp_path):
    """A tar member that climbs out of the product directory is refused before anything is written."""
    bad = tmp_path / "bad.tar"
    with tarfile.open(bad, "w") as t:
        info = tarfile.TarInfo("../escape.txt")
        info.size = 3
        t.addfile(info, io.BytesIO(b"bad"))
    with pytest.raises(ValueError, match="refusing member"):
        ds._safe_extract(bad, tmp_path / "dest")
    assert not (tmp_path / "escape.txt").exists()


def test_registry_and_data_dir(monkeypatch, tmp_path):
    """Products install under $ARGUS_SIM_DATA, else $XDG_CACHE_HOME/argus_sim."""
    monkeypatch.setenv("ARGUS_SIM_DATA", str(tmp_path))
    assert ds.dataset_path("visit-store-5yr-v1.0.0") == tmp_path / "visit-store-5yr-v1.0.0"
    assert ds.get_dataset("visit-store-5yr-v1.0.0").record == "24738336"
    assert ds.get_dataset("visit-store-5yr-v1.0.0").manifest == "manifest.json"
    with pytest.raises(KeyError, match="known"):
        ds.get_dataset("nope")
    monkeypatch.delenv("ARGUS_SIM_DATA")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    assert ds.data_dir() == tmp_path / "cache" / "argus_sim"
