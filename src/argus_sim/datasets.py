"""Published ArgusSim data products: download, verify and pack them.

Large products live on Zenodo, not in the package; at present that is the visit store of the five-year survey run.
Each is a directory with a manifest (``path``, ``bytes`` and ``sha256`` of every file).
A Zenodo record holds the directory as a few tar parts plus loose files, because a record takes at most 100 files.

    asim data list                           # the registered products, and which are installed
    asim data fetch visit-store-5yr-v1.0.0   # download, unpack and verify into the data directory
    asim data path visit-store-5yr-v1.0.0    # where a product is (or would be) installed
    asim data verify visit-store-5yr-v1.0.0  # check an installed product against its manifest
    asim data pack DIR OUT                   # split a product directory into tar parts for upload (maintainers)

The data directory is ``$ARGUS_SIM_DATA``, else ``$XDG_CACHE_HOME/argus_sim``, else ``~/.cache/argus_sim``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import tarfile
import urllib.request
from pathlib import Path

from . import get_logger

log = get_logger(__name__)

ZENODO_API = "https://zenodo.org/api"
CHUNK = 1 << 20  # bytes per read while downloading and hashing
PART_BYTES = 2_000_000_000  # default size of a tar part from ``pack``


@dataclasses.dataclass(frozen=True)
class Dataset:
    """A published data product."""

    name: str
    title: str
    doi: str | None  # None until the record is reserved
    manifest: str  # manifest file name inside the product directory
    size: str  # approximate installed size, for listings

    @property
    def record(self) -> str | None:
        """Zenodo record id (the DOI's suffix), or None."""
        return self.doi.rsplit("zenodo.", 1)[1] if self.doi and "zenodo." in self.doi else None


DATASETS = {
    d.name: d
    for d in (
        Dataset(
            "visit-store-5yr-v1.0.0",
            "Visit store v1.0.0 of the five-year as-delivered survey run (ArgusSim I)",
            "10.5281/zenodo.24738336",
            "manifest.json",
            "6.7 GB",
        ),
    )
}


def get_dataset(name: str) -> Dataset:
    """Return the registered product ``name``; raise KeyError naming the known ones."""
    try:
        return DATASETS[name]
    except KeyError:
        raise KeyError(f"no dataset {name!r}; known: {', '.join(DATASETS)}") from None


def data_dir() -> Path:
    """Directory that products install into (see the module docstring)."""
    if os.environ.get("ARGUS_SIM_DATA"):
        return Path(os.environ["ARGUS_SIM_DATA"]).expanduser()
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(base) / "argus_sim"


def dataset_path(name: str, root: str | Path | None = None) -> Path:
    """Where product ``name`` is, or would be, installed."""
    get_dataset(name)
    return Path(root) if root is not None else data_dir() / name


# ---------------------------------------------------------------------------------------------------------------------
# manifests
# ---------------------------------------------------------------------------------------------------------------------
def sha256_file(path: str | Path) -> str:
    """Hex sha256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def write_manifest(root: str | Path, name: str = "MANIFEST.json", exclude: tuple[str, ...] = ()) -> dict:
    """Write ``root/name`` listing every file under ``root`` (except the manifest and ``exclude`` prefixes)."""
    root = Path(root)
    files = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if not p.is_file() or rel == name or rel.startswith(tuple(exclude)):
            continue
        files.append({"path": rel, "bytes": p.stat().st_size, "sha256": sha256_file(p)})
    man = {"format_version": 2, "total_bytes": sum(f["bytes"] for f in files), "files": files}
    (root / name).write_text(json.dumps(man, indent=1) + "\n")
    return man


def verify(root: str | Path, manifest: str = "MANIFEST.json", hashes: bool = True) -> list[str]:
    """Problems with the files under ``root`` against its manifest (missing, wrong size, wrong sha256); [] if none.

    ``hashes=False`` checks presence and sizes only.
    """
    root = Path(root)
    mpath = root / manifest
    if not mpath.exists():
        return [f"no manifest {mpath}"]
    problems = []
    for f in json.loads(mpath.read_text())["files"]:
        p = root / f["path"]
        if not p.is_file():
            problems.append(f"missing {f['path']}")
        elif p.stat().st_size != f["bytes"]:
            problems.append(f"size of {f['path']}: {p.stat().st_size} != {f['bytes']}")
        elif hashes and sha256_file(p) != f["sha256"]:
            problems.append(f"sha256 of {f['path']} differs from the manifest")
    return problems


# ---------------------------------------------------------------------------------------------------------------------
# packing (maintainers) and unpacking
# ---------------------------------------------------------------------------------------------------------------------
def pack(
    src: str | Path,
    out: str | Path,
    manifest: str = "MANIFEST.json",
    part_bytes: int = PART_BYTES,
    loose: tuple[str, ...] = (),
    exclude: tuple[str, ...] = (),
) -> list[Path]:
    """Split the product directory ``src`` into uncompressed tar parts in ``out``, ready to upload.

    The manifest (written first if ``src`` has none) and the ``loose`` files are copied alongside the parts so a
    record shows them directly; everything else goes into ``<src name>_partNN.tar`` of at most ``part_bytes``
    each (a single file larger than that gets a part of its own).  Paths inside the parts are relative to ``src``.
    """
    src, out = Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if not (src / manifest).exists():
        write_manifest(src, manifest, exclude)
    files = json.loads((src / manifest).read_text())["files"]
    written = []
    for rel in (manifest, *loose):
        shutil.copy2(src / rel, out / Path(rel).name)
        written.append(out / Path(rel).name)
    parts: list[list[str]] = [[]]
    size = 0
    for f in files:
        if f["path"] in loose:
            continue
        if parts[-1] and size + f["bytes"] > part_bytes:
            parts.append([])
            size = 0
        parts[-1].append(f["path"])
        size += f["bytes"]
    for k, members in enumerate(parts, 1):
        path = out / f"{src.name}_part{k:02d}.tar"
        with tarfile.open(path, "w") as tar:
            for rel in members:
                tar.add(src / rel, arcname=rel, recursive=False)
        written.append(path)
        log.info(f"{path.name}: {len(members)} files")
    return written


def _safe_extract(tar_path: Path, dest: Path) -> None:
    """Extract a tar part into ``dest``, refusing links, devices and paths that leave ``dest``."""
    dest = dest.resolve()
    with tarfile.open(tar_path) as tar:
        for m in tar.getmembers():
            target = (dest / m.name).resolve()
            if not (m.isfile() or m.isdir()) or not target.is_relative_to(dest):
                raise ValueError(f"{tar_path.name}: refusing member {m.name!r}")
        if hasattr(tarfile, "data_filter"):  # Python >= 3.10.12 / 3.11.4: the standard library's own checks too
            tar.extractall(dest, filter="data")
        else:
            tar.extractall(dest)


# ---------------------------------------------------------------------------------------------------------------------
# download
# ---------------------------------------------------------------------------------------------------------------------
def record_files(record: str, api: str = ZENODO_API) -> list[dict]:
    """Files of a published Zenodo record: ``key``, ``size``, ``checksum`` (``md5:...``) and download ``url``."""
    with urllib.request.urlopen(f"{api}/records/{record}", timeout=60) as r:
        meta = json.load(r)
    out = []
    for f in meta.get("files", []):
        links = f.get("links", {})
        url = links.get("content") or links.get("self") or f"{api}/records/{record}/files/{f['key']}/content"
        out.append({"key": f["key"], "size": int(f["size"]), "checksum": f.get("checksum", ""), "url": url})
    if not out:
        raise RuntimeError(f"Zenodo record {record} lists no files")
    return out


def _download(url: str, path: Path, size: int, checksum: str) -> None:
    """Download ``url`` to ``path`` through ``path.part``, resuming a partial file, and check size and md5."""
    part = path.with_name(path.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have < size:
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        with urllib.request.urlopen(req, timeout=60) as r:
            if have and r.status != 206:  # the server ignored the range: start over
                have = 0
            with open(part, "ab" if have else "wb") as f:
                while block := r.read(CHUNK):
                    f.write(block)
    if part.stat().st_size != size:
        raise RuntimeError(f"{path.name}: got {part.stat().st_size} bytes, expected {size}")
    algo, _, want = checksum.partition(":")
    if want:
        h = hashlib.new(algo)
        with open(part, "rb") as f:
            while block := f.read(CHUNK):
                h.update(block)
        if h.hexdigest() != want:
            part.unlink()
            raise RuntimeError(f"{path.name}: {algo} checksum differs from the record's; deleted, try again")
    part.rename(path)


def fetch(
    name: str,
    root: str | Path | None = None,
    record: str | None = None,
    source: str | Path | None = None,
    api: str = ZENODO_API,
    keep_parts: bool = False,
) -> Path:
    """Install product ``name`` into ``root`` (default :func:`dataset_path`) and verify it; returns the directory.

    Files come from the Zenodo record (``record`` overrides the registered one), or from ``source``, a local
    directory holding the record's files (a mirror, or an earlier download).  Downloads go to ``<root>/.download``
    (resumed if interrupted) and are deleted once the product verifies, unless ``keep_parts``.  An installed
    product (every manifest file present at its size) is left alone.
    """
    ds = get_dataset(name)
    dest = dataset_path(name, root)
    if not verify(dest, ds.manifest, hashes=False):
        log.info(f"{name} is already installed at {dest}")
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    stage = dest / ".download"
    stage.mkdir(exist_ok=True)
    if source is not None:
        files = [Path(source) / p.name for p in sorted(Path(source).iterdir()) if p.is_file()]
    else:
        rec = record or ds.record
        if rec is None:
            raise RuntimeError(f"{name} has no published Zenodo record yet; pass record= (or --record)")
        files = []
        for f in record_files(rec, api):
            path = stage / f["key"]
            if not path.exists():
                log.info(f"Downloading {f['key']} ({f['size'] / 1e9:.2f} GB)")
                _download(f["url"], path, f["size"], f["checksum"])
            files.append(path)
    for path in files:
        if path.name.endswith(".tar"):
            log.info(f"Unpacking {path.name}")
            _safe_extract(path, dest)
        else:
            shutil.copy2(path, dest / path.name)
    problems = verify(dest, ds.manifest)
    if problems:
        raise RuntimeError(f"{name} at {dest} does not match its manifest: " + "; ".join(problems[:5]))
    if not keep_parts:
        shutil.rmtree(stage, ignore_errors=True)
    log.info(f"{name} installed and verified at {dest}")
    return dest


def main(argv=None) -> None:
    """Command line: ``list``, ``path``, ``fetch``, ``verify`` or ``pack``."""
    import argparse

    ap = argparse.ArgumentParser(prog="asim data", description=(__doc__ or "").split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="registered products and where they are installed")
    for cmd, hlp in (("path", "print where a product is installed"), ("verify", "check a product's files")):
        p = sub.add_parser(cmd, help=hlp)
        p.add_argument("name")
        p.add_argument("--root", default=None, help="product directory (default: in the data directory)")
    ft = sub.add_parser("fetch", help="download, unpack and verify a product")
    ft.add_argument("name")
    ft.add_argument("--root", default=None, help="install here instead of the data directory")
    ft.add_argument("--record", default=None, help="Zenodo record id (default: the registered one)")
    ft.add_argument("--source", default=None, help="local directory holding the record's files")
    ft.add_argument("--keep-parts", action="store_true", help="keep the downloaded tar parts")
    pk = sub.add_parser("pack", help="split a product directory into tar parts for upload")
    pk.add_argument("src")
    pk.add_argument("out")
    pk.add_argument("--manifest", default="MANIFEST.json")
    pk.add_argument("--part-gb", type=float, default=PART_BYTES / 1e9)
    pk.add_argument("--loose", default="", help="comma-separated files to upload alongside the parts")
    pk.add_argument("--exclude", default="", help="comma-separated path prefixes left out of a new manifest")
    a = ap.parse_args(argv)

    if a.cmd == "list":
        for ds in DATASETS.values():
            dest = dataset_path(ds.name)
            state = "installed" if not verify(dest, ds.manifest, hashes=False) else "not installed"
            print(f"{ds.name:24s} {ds.size:>8s}  {ds.doi or 'DOI pending':26s} {state}: {dest}")
            print(f"{'':24s} {ds.title}")
    elif a.cmd == "path":
        print(dataset_path(a.name, a.root))
    elif a.cmd == "verify":
        problems = verify(dataset_path(a.name, a.root), get_dataset(a.name).manifest)
        print("\n".join(problems) if problems else "OK")
        if problems:
            raise SystemExit(1)
    elif a.cmd == "fetch":
        print(fetch(a.name, a.root, a.record, a.source, keep_parts=a.keep_parts))
    else:
        split = lambda s: tuple(x for x in s.split(",") if x)  # noqa: E731
        for p in pack(a.src, a.out, a.manifest, int(a.part_gb * 1e9), split(a.loose), split(a.exclude)):
            print(p)
