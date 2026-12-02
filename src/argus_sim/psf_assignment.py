"""Per-OTA delivered PSFs: the assignment CSV, per-OTA sharpness tables and their lookup.

An assignment gives every OTA of a layout its own PSF table (a FITS file in DeliveredPSF's format) for the OTA's
band.  The exact engine then evaluates each covering pair's sharpness on its own OTA's table: at the pair's sensor
position when the table carries positions (linear in log sharpness on the Delaunay triangulation of the tabulated
X_MM, Y_MM, and the nearest position outside their hull), else at its field angle (the nearest THETA, as the
single-table path does).  Per OTA, sharpness is tabulated over the table's rows and the survey's seeing
grid and averaged over the pixel phases, the same stamps survey.build_sharpness_tables makes for one table per band.

The CSV has columns ``tel_id, band, psf_path``; a relative ``psf_path`` is relative to the CSV's directory.  Every
OTA of the layout needs exactly one row, with the layout's band for that tel_id.

``psf_assignment_path = "sample"`` needs no file: the layout's OTAs draw (seed 0) from the small sample of tables
shipped in ``data/psf_sample`` (see its PROVENANCE.md).

    asim psf-tables make LAYOUT PSF_DIR OUT.csv [--seed N] [--options beta,rho,beta,rho]   # PSF_DIR may be "sample"
    asim psf-tables build                 # in a run directory: build its sharpness cache
    asim psf-tables bin SRC.fits... --out DIR [--factor 2] [--npix 120]   # coarser, cropped copies of tables
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

from . import get_logger
from .config import _PACKAGE_DATA, ConfigException
from .psf import DeliveredPSF

log = get_logger(__name__)

CACHE_VERSION = 1
# Blur RMS grid (arcsec) and major-axis angles (deg) of the image-motion axes (telescope.image_motion).
BLUR_SIGMAS = np.array([0.0, 0.15, 0.3, 0.45, 0.6, 0.8, 1.05])
BLUR_ANGLES = (0.0, 45.0, 90.0, 135.0)


SAMPLE = "sample"  # psf_assignment_path / PSF_DIR value naming the packaged sample
PSF_SAMPLE_DIR = Path(_PACKAGE_DATA) / "psf_sample"


def sample_tables() -> list[Path]:
    """Return the packaged sample of per-telescope PSF tables."""
    return sorted(PSF_SAMPLE_DIR.glob("psf_*.fits"))


def bin_psf_table(src: str | Path, dst: str | Path, factor: int, npix: int) -> None:
    """Write ``src`` binned by ``factor`` per axis (OVERSAMP / factor) and cropped to ``npix`` samples, centred.

    Binning sums whole blocks, so detector-pixel boundaries stay on sample boundaries; the crop removes the same
    whole number of new pixels from each side, so pixel phases keep their meaning.  Other columns are copied.
    """
    from astropy.io import fits

    with fits.open(src) as hdul:
        hdu = hdul[1]
        n, over = int(hdu.header["NPIX"]), int(hdu.header["OVERSAMP"])
        if n % factor or over % factor:
            raise ValueError(f"{src}: NPIX {n} and OVERSAMP {over} must both divide by {factor}")
        new_over, m = over // factor, n // factor
        lo = (m - npix) // 2
        if npix > m or (m - npix) % 2 or lo % new_over:
            raise ValueError(f"{src}: cannot crop {m} samples to {npix} on whole pixels of {new_over} samples")
        rows = len(hdu.data)
        img = np.asarray(hdu.data["PSF"], np.float64).reshape(rows, m, factor, m, factor).sum((2, 4))
        img = img[:, lo : lo + npix, lo : lo + npix].reshape(rows, -1).astype(np.float32)
        cols = []
        for col in hdu.columns:
            if col.name == "PSF":
                cols.append(fits.Column("PSF", f"{npix * npix}E", array=img))
            else:
                cols.append(fits.Column(col.name, col.format, unit=col.unit, array=hdu.data[col.name]))
        out = fits.BinTableHDU.from_columns(cols)
        for k, v in hdu.header.items():
            if k not in out.header and not k.startswith(("TTYPE", "TFORM", "TUNIT", "NAXIS", "TFIELDS")):
                out.header[k] = v
        out.header["OVERSAMP"] = (new_over, "samples per detector pixel")
        out.header["NPIX"] = (npix, "image side, samples")
        if "PIXSCALE" in out.header:
            out.header["PIXSCALE"] = float(hdu.header["PIXSCALE"]) * factor
        fits.HDUList([fits.PrimaryHDU(), out]).writeto(dst, overwrite=True)


def load_psf_assignment(path: str | Path) -> dict[int, tuple[str, str]]:
    """Read an assignment CSV: ``{tel_id: (band, psf_path)}``, relative paths resolved against the CSV's directory."""
    base = Path(path).resolve().parent
    out: dict[int, tuple[str, str]] = {}
    with open(path, newline="") as f:
        for rec in csv.DictReader(f):
            tid = int(rec["tel_id"])
            if tid in out:
                raise ConfigException(f"PSF assignment {path}: tel_id {tid} is listed twice.")
            p = Path(rec["psf_path"].strip())
            out[tid] = (rec["band"].strip(), str(p if p.is_absolute() else base / p))
    return out


def assigned_tables(layout, assignment: dict[int, tuple[str, str]]) -> list[str]:
    """PSF path of each OTA, in layout row order; raises unless the assignment covers the layout band for band."""
    tel_ids = [int(t) for t in layout.tel_id]
    missing = sorted(set(tel_ids) - set(assignment))
    extra = sorted(set(assignment) - set(tel_ids))
    wrong = [
        (t, assignment[t][0], str(b))
        for t, b in zip(tel_ids, layout.band)
        if t in assignment and assignment[t][0] != str(b)
    ]
    problems = []
    if missing:
        problems.append(f"{len(missing)} OTAs have no table (tel_id {missing[:5]}...)")
    if extra:
        problems.append(f"{len(extra)} tel_ids are not in layout {layout.name} ({extra[:5]}...)")
    if wrong:
        problems.append(f"{len(wrong)} bands differ from the layout's (tel_id, assigned, layout: {wrong[:3]}...)")
    if problems:
        raise ConfigException("PSF assignment does not match the layout: " + "; ".join(problems) + ".")
    return [assignment[t][1] for t in tel_ids]


def make_psf_assignment(layout, psf_paths, seed: int = 0) -> list[tuple[int, str, str]]:
    """Assign tables to the layout's OTAs: per band, a random permutation of ``psf_paths`` over its OTAs.

    The bands draw independent permutations, so a file's beta and rho rows usually go to different OTAs.  A band with more
    OTAs than files takes further permutations, so each file is used at most ceil(n_ota / n_files) times.
    Returns ``(tel_id, band, psf_path)`` rows in tel_id order.
    """
    files = sorted(str(p) for p in psf_paths)
    if not files:
        raise ValueError("no PSF tables to assign")
    rng = np.random.default_rng(seed)
    rows = []
    for band in sorted(set(str(b) for b in layout.band)):
        tids = np.sort(np.asarray(layout.tel_id)[np.asarray(layout.band) == band])
        reps = math.ceil(len(tids) / len(files))
        pick = np.concatenate([rng.permutation(files) for _ in range(reps)])[: len(tids)]
        if reps > 1:
            log.info(f"{band}: {len(tids)} OTAs from {len(files)} tables, each table used up to {reps} times")
        rows += [(int(t), band, str(f)) for t, f in zip(tids, pick)]
    return sorted(rows)


def write_psf_assignment(rows, path: str | Path) -> None:
    """Write ``(tel_id, band, psf_path)`` rows as an assignment CSV."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tel_id", "band", "psf_path"])
        w.writerows(rows)


def seeing_bracket(grid, seeing) -> tuple[np.ndarray, np.ndarray]:
    """Lower grid index and log-linear weight of each seeing on ``grid`` (clipped to the grid)."""
    lg = np.log(grid)
    ls = np.log(np.clip(seeing, grid[0], grid[-1]))
    j = np.clip(np.searchsorted(lg, ls) - 1, 0, len(lg) - 2)
    return j, (ls - lg[j]) / (lg[j + 1] - lg[j])


@dataclasses.dataclass
class OtaSharpness:
    """Per-OTA sharpness tables, rows padded to the longest table (layout row order)."""

    tel_id: np.ndarray  # (n_ota,)
    theta: np.ndarray  # (n_ota, n_pos) deg, NaN padding
    xy: np.ndarray  # (n_ota, n_pos, 2) mm, NaN where a table has no positions or for padding
    log_sharpness: np.ndarray  # (n_ota, n_pos, n_seeing), or (n_ota, n_pos, n_seeing, n_blur, n_blur) with blur
    seeing: np.ndarray  # (n_seeing,) arcsec
    key: str
    blur: np.ndarray | None = None  # (n_blur,) arcsec RMS: the [major, minor] axes, or None without image motion

    def __post_init__(self) -> None:
        """Precompute the radial lookup's midpoints and which OTAs look up in 2-D."""
        self.has_xy = ~np.isnan(self.xy[:, 0, 0])
        mids = (self.theta[:, 1:] + self.theta[:, :-1]) / 2
        self._mids = np.where(np.isnan(mids), np.inf, mids)
        self._tri: dict[int, object] = {}
        self._clip_counts = np.zeros(3, np.int64)  # rows looked up, seeing outside the grid, blur beyond the grid
        self._clip_warned = False
        self._clip_next_log = 10**6

    def _note_clipping(self, seeing, blur_major) -> None:
        """Count rows whose seeing or blur lies outside the tabulated grids (they are clamped to its edge) and log it.

        Warns on the first clipped call, then logs the cumulative fractions each time the row count passes a power of
        ten from 10^6, while any row has been clipped.
        """
        s = np.asarray(seeing, np.float64)
        n_s = int(np.count_nonzero((s < self.seeing[0]) | (s > self.seeing[-1])))
        n_b = 0
        if blur_major is not None and self.blur is not None:
            n_b = int(np.count_nonzero(np.asarray(blur_major, np.float64) > self.blur[-1]))
        self._clip_counts += (s.size, n_s, n_b)
        if (n_s or n_b) and not self._clip_warned:
            self._clip_warned = True
            log.warning(
                f"Sharpness lookup clamps {n_s / s.size:.2%} of rows to the seeing grid "
                f'[{self.seeing[0]:.2f}, {self.seeing[-1]:.2f}]" FWHM'
                + (
                    ""
                    if self.blur is None
                    else f' and {n_b / s.size:.2%} to the blur grid (<= {self.blur[-1]:.2f}" RMS)'
                )
            )
        if self._clip_counts[0] >= self._clip_next_log:
            while self._clip_next_log <= self._clip_counts[0]:
                self._clip_next_log *= 10
            if self._clip_counts[1:].any():
                f = self.clip_fractions()
                log.info(
                    f"Sharpness lookup so far: {f['seeing']:.3%} of {int(self._clip_counts[0])} rows clamped to the "
                    f"seeing grid, {f['blur']:.3%} to the blur grid"
                )

    def clip_fractions(self) -> dict[str, float]:
        """Cumulative fractions of looked-up rows clamped to the seeing and blur grids."""
        n = max(int(self._clip_counts[0]), 1)
        return {"rows": int(self._clip_counts[0]), "seeing": self._clip_counts[1] / n, "blur": self._clip_counts[2] / n}

    def _triangulation(self, k: int):
        """Delaunay triangulation of OTA k's tabulated positions and their row indices (None if under 3)."""
        if k not in self._tri:
            from scipy.spatial import Delaunay, QhullError

            ok = np.flatnonzero(~np.isnan(self.xy[k, :, 0]))
            try:
                self._tri[k] = (Delaunay(self.xy[k, ok]), ok) if len(ok) >= 3 else None
            except QhullError:  # collinear positions
                self._tri[k] = None
        return self._tri[k]

    def _position_weights(self, ota, angle_deg, x_mm, y_mm) -> tuple[np.ndarray, np.ndarray]:
        """Table rows (n, 3) and weights (n, 3) of each pair's sensor position.

        With sensor positions: linear (barycentric) on the Delaunay triangulation of the OTA's tabulated positions,
        and the nearest position outside their hull.  Otherwise the nearest tabulated field angle.
        """
        ota = np.asarray(ota, np.intp)
        n = len(ota)
        idx = np.zeros((n, 3), np.intp)
        w = np.zeros((n, 3))
        w[:, 0] = 1.0
        r = ~self.has_xy[ota]
        if r.any():  # nearest THETA, as survey.sharpness_at: the count of midpoints below the angle
            idx[r, 0] = (np.asarray(angle_deg)[r, None] > self._mids[ota[r]]).sum(1)
        q = np.flatnonzero(~r)
        if len(q):
            x = np.asarray(x_mm, np.float64)[q]
            y = np.asarray(y_mm, np.float64)[q]
            oq = ota[q]
            d2 = (self.xy[oq, :, 0] - x[:, None]) ** 2 + (self.xy[oq, :, 1] - y[:, None]) ** 2
            idx[q, 0] = np.argmin(np.where(np.isnan(d2), np.inf, d2), axis=1)
            order = np.argsort(oq, kind="stable")
            ks, starts = np.unique(oq[order], return_index=True)
            for k, sel in zip(ks, np.split(order, starts[1:])):
                t = self._triangulation(int(k))
                if t is None:
                    continue
                tri, rows = t
                pts = np.stack([x[sel], y[sel]], axis=-1)
                s = tri.find_simplex(pts)
                inside = s >= 0
                if not inside.any():
                    continue
                si, pi = s[inside], pts[inside]
                T = tri.transform[si]
                b = np.einsum("nij,nj->ni", T[:, :2], pi - T[:, 2])
                bw = np.c_[b, 1.0 - b.sum(1)]
                g = q[sel[inside]]
                idx[g] = rows[tri.simplices[si]]
                w[g] = bw
        return idx, w

    def lookup(self, ota, angle_deg, x_mm, y_mm, seeing_arcsec, blur_major=None, blur_minor=None) -> np.ndarray:
        """Sharpness of each pair on its OTA's table at its sensor position (or field angle) and seeing.

        Linear (in log sharpness) across the sensor between tabulated positions (:meth:`_position_weights`),
        log-linear in seeing, and with blur axes linear in the blur's major and minor RMS.
        """
        ota = np.asarray(ota, np.intp)
        self._note_clipping(seeing_arcsec, blur_major)
        idx, wp = self._position_weights(ota, angle_deg, x_mm, y_mm)
        j, f = seeing_bracket(self.seeing, np.asarray(seeing_arcsec, np.float64))
        L = self.log_sharpness
        if self.blur is None:
            if blur_major is not None:
                raise ValueError("these tables have no blur axes")
            out = np.zeros(len(ota))
            for c in range(3):
                out += wp[:, c] * ((1 - f) * L[ota, idx[:, c], j] + f * L[ota, idx[:, c], j + 1])
            return np.exp(out)
        if blur_major is None:
            raise ValueError("these tables have blur axes: pass blur_major and blur_minor")
        a, fa = _linear_bracket(self.blur, blur_major)
        b, fb = _linear_bracket(self.blur, blur_minor)
        out = np.zeros(len(ota))
        for c in range(3):
            ic = idx[:, c]
            for dj, wj in ((0, 1 - f), (1, f)):
                for da, wa in ((0, 1 - fa), (1, fa)):
                    for db, wb in ((0, 1 - fb), (1, fb)):
                        out += wp[:, c] * wj * wa * wb * L[ota, ic, j + dj, a + da, b + db]
        return np.exp(out)

    def save(self, path: str | Path) -> None:
        """Write the tables to ``path`` (npz), atomically."""
        tmp = f"{path}.tmp.npz"
        np.savez(
            tmp,
            tel_id=self.tel_id,
            theta=self.theta,
            xy=self.xy,
            log_sharpness=self.log_sharpness,
            seeing=self.seeing,
            key=self.key,
            **({} if self.blur is None else {"blur": self.blur}),
        )
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str | Path) -> OtaSharpness:
        """Read tables written by :meth:`save`."""
        with np.load(path) as z:
            blur = z["blur"] if "blur" in z.files else None
            return cls(z["tel_id"], z["theta"], z["xy"], z["log_sharpness"], z["seeing"], str(z["key"]), blur)


def _linear_bracket(grid, x) -> tuple[np.ndarray, np.ndarray]:
    """Lower grid index and linear weight of each x on ``grid`` (clipped to the grid)."""
    x = np.clip(np.asarray(x, np.float64), grid[0], grid[-1])
    j = np.clip(np.searchsorted(grid, x) - 1, 0, len(grid) - 2)
    return j, (x - grid[j]) / (grid[j + 1] - grid[j])


def _table_sharpness(args):
    """Rows (field angles, positions or None, sharpness (n_pos, n_seeing[, n_blur, n_blur])) of one file's band."""
    path, band, psf_kwargs, seeings, phases, blur = args
    psf = DeliveredPSF(path, **psf_kwargs)
    if band not in psf.bands:
        raise ConfigException(f"{path} has no {band} rows (bands {psf.bands}).")
    theta = psf.field_angles(band)
    if blur is None:
        S = np.stack([psf.sharpness_grid(band, i, seeings, phases) for i in range(len(theta))])
    else:
        S = np.stack([psf.sharpness_blur_grid(band, i, seeings, phases, *blur) for i in range(len(theta))])
    return theta, psf.sensor_positions(band), S


def _cache_key(paths, bands, tel_ids, psf_kwargs, seeings, phases, blur=None) -> str:
    stat = {p: (os.stat(p).st_size, os.stat(p).st_mtime_ns) for p in set(paths)}
    blob = dict(
        version=CACHE_VERSION,
        rows=[(int(t), b, p, *stat[p]) for t, b, p in zip(tel_ids, bands, paths)],
        psf=psf_kwargs,
        seeing=[float(s) for s in seeings],
        phases=[list(map(float, ph)) for ph in phases],
    )
    if blur is not None:  # left out without image motion, so those caches keep their keys
        blob["blur"] = [list(map(float, blur[0])), list(map(float, blur[1]))]
    return hashlib.sha256(json.dumps(blob, sort_keys=True).encode()).hexdigest()


def build_ota_sharpness(cfg, layout, seeings, phases, nproc: int | None = None) -> OtaSharpness:
    """Per-OTA sharpness tables for ``cfg.telescope.psf_assignment_path`` on ``layout``.

    Reuses the cache (``psf_sharpness_cache``, default ``<assignment>.sharpness.npz``) while the assignment, its
    files, the PSF sampling, the seeing grid and (with ``image_motion``) the blur grid are unchanged; otherwise
    builds the tables on ``nproc`` processes (one job per distinct file and band) and rewrites the cache.
    Call it before CUDA is initialised: it forks.
    """
    tel = cfg.telescope
    if tel.psf_model != "delivered":
        raise ConfigException("psf_assignment_path needs psf_model = 'delivered'.")
    if tel.ee50_profile_path:
        raise ConfigException(
            "ee50_profile_path broadens the single PSF table; it does not apply with psf_assignment_path."
        )
    if tel.psf_assignment_path == SAMPLE:
        assignment = {t: (b, p) for t, b, p in make_psf_assignment(layout, sample_tables(), seed=0)}
        default_cache = os.path.join(cfg.output.output_dir, "psf_sample.sharpness.npz")
    else:
        assignment = load_psf_assignment(tel.psf_assignment_path)
        default_cache = f"{tel.psf_assignment_path}.sharpness.npz"
    paths = assigned_tables(layout, assignment)
    bands = [str(b) for b in layout.band]
    psf_kwargs = dict(
        plate_scale=float(tel.plate_scale),
        pixel_size=float(tel.pixel_size),
        n_pixels_x=int(tel.n_pixels_x),
        n_pixels_y=int(tel.n_pixels_y),
        stamp_size=int(cfg.survey.stamp_size),
    )
    blur = (BLUR_SIGMAS, BLUR_ANGLES) if tel.image_motion else None
    key = _cache_key(paths, bands, layout.tel_id, psf_kwargs, seeings, phases, blur)
    cache = tel.psf_sharpness_cache or default_cache
    os.makedirs(os.path.dirname(os.path.abspath(cache)), exist_ok=True)
    if os.path.exists(cache):
        tab = OtaSharpness.load(cache)
        if tab.key == key:
            log.info(f"Per-OTA PSF sharpness from {cache} ({len(tab.tel_id)} OTAs)")
            return tab
        log.info(f"{cache} is for a different assignment or grid; rebuilding")

    jobs = list(dict.fromkeys(zip(paths, bands)))
    log.info(f"Building per-OTA PSF sharpness: {len(jobs)} tables on {nproc or cfg.nproc} processes")
    args = [(p, b, psf_kwargs, np.asarray(seeings), tuple(phases), blur) for p, b in jobs]
    res = {}
    with mp.Pool(nproc or cfg.nproc) as pool:
        for k, r in enumerate(pool.imap(_table_sharpness, args)):
            res[jobs[k]] = r
            if (k + 1) % 100 == 0 or k + 1 == len(jobs):
                log.info(f"  {k + 1}/{len(jobs)} tables")

    n_pos = max(len(r[0]) for r in res.values())
    n = len(paths)
    theta = np.full((n, n_pos), np.nan)
    xy = np.full((n, n_pos, 2), np.nan)
    logS = np.zeros((n, n_pos, *next(iter(res.values()))[2].shape[1:]))
    for i, job in enumerate(zip(paths, bands)):
        t, pos, S = res[job]
        theta[i, : len(t)] = t
        if pos is not None:
            xy[i, : len(t)] = pos
        logS[i, : len(t)] = np.log(S)
    tab = OtaSharpness(
        np.asarray(layout.tel_id),
        theta,
        xy,
        logS,
        np.asarray(seeings, np.float64),
        key,
        None if blur is None else np.asarray(blur[0], np.float64),
    )
    tab.save(cache)
    log.info(f"Wrote {cache}")
    return tab


def main(argv=None) -> None:
    """Command line: ``make`` an assignment for a layout, or ``build`` a config's sharpness cache."""
    import argparse

    ap = argparse.ArgumentParser(prog="asim psf-tables", description=(__doc__ or "").split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("make", help="assign the PSF tables in a directory to a layout's OTAs")
    mk.add_argument("layout", help="registered ring layout, e.g. A170r_1200")
    mk.add_argument("psf_dir", help='directory of PSF tables (psf_*.fits), or "sample" for the packaged sample')
    mk.add_argument("out", help="assignment CSV to write")
    mk.add_argument("--seed", type=int, default=0)
    mk.add_argument("--options", default="beta,rho,beta,rho", help="filter cycle (filter_strategy.options)")
    mk.add_argument("--pattern", default="psf_*.fits")
    bd = sub.add_parser("build", help="build the per-OTA sharpness cache for the run directory's argussim.toml")
    bd.add_argument("--nproc", type=int, default=None)
    bn = sub.add_parser("bin", help="write binned, cropped copies of PSF tables")
    bn.add_argument("src", nargs="+")
    bn.add_argument("--out", required=True, help="output directory (same file names)")
    bn.add_argument("--factor", type=int, default=2, help="samples binned per axis")
    bn.add_argument("--npix", type=int, default=120, help="samples per side after binning")
    a = ap.parse_args(argv)

    if a.cmd == "bin":
        os.makedirs(a.out, exist_ok=True)
        for s in a.src:
            bin_psf_table(s, os.path.join(a.out, os.path.basename(s)), a.factor, a.npix)
        print(f"{len(a.src)} tables -> {a.out}")
        return

    from .coverage_exact import Layout

    if a.cmd == "make":
        layout = Layout.from_config(a.layout, a.options.split(","))
        files = sample_tables() if a.psf_dir == SAMPLE else sorted(Path(a.psf_dir).glob(a.pattern))
        rows = make_psf_assignment(layout, [f.resolve() for f in files], seed=a.seed)
        write_psf_assignment(rows, a.out)
        print(f"{len(rows)} OTAs <- {len(files)} tables -> {a.out}")
    else:
        from . import c
        from .survey import PIXEL_PHASES, SEEING_TABLE_ARCSEC

        tab = build_ota_sharpness(c, Layout.from_config(), SEEING_TABLE_ARCSEC, PIXEL_PHASES, a.nproc)
        print(f"{len(tab.tel_id)} OTAs, {int(tab.has_xy.sum())} with sensor positions, key {tab.key[:12]}")
