"""Run a Survey over an arbitrary span and summarise every night and the span.

Used by ``asim survey``.  Defaults come from the configuration: the exact coverage engine, the configured ratchet
and reset, the configured ring layout and filter cycle.  With ``local_scratch`` the run writes to a directory on
local disk and is copied to ``outdir`` afterwards: the per-night flush of the minipix totals can be ~30x slower on
NFS (69 s against 2.4 s per night in one test).
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import shutil
import tempfile
import time

import numpy as np

from argus_sim import c, get_logger
from argus_sim.throughput import canonical_band

log = get_logger(__name__)


def resolve_span(start: str, end: str | None = None, n_nights: int | None = None) -> tuple[dt.datetime, dt.datetime]:
    """(start, end) as UTC datetimes from an ISO start and either an ISO end or a number of nights (24-h days)."""
    if (end is None) == (n_nights is None):
        raise ValueError("give exactly one of end or n_nights")
    t0 = dt.datetime.fromisoformat(start)
    if n_nights is not None:
        if n_nights < 1:
            raise ValueError(f"n_nights must be >= 1, got {n_nights}")
        t1 = t0 + dt.timedelta(days=int(n_nights))
    else:
        t1 = dt.datetime.fromisoformat(end)
    if t1 <= t0:
        raise ValueError(f"end {t1.isoformat()} is not after start {t0.isoformat()}")
    return t0, t1


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser of ``asim survey``."""
    ap = argparse.ArgumentParser(description="Run an ArgusSim Survey over a span and summarise every night.")
    ap.add_argument("--start", required=True, help="UTC start, ISO (e.g. 2026-06-14T12:00)")
    span = ap.add_mutually_exclusive_group(required=True)
    span.add_argument("--end", help="UTC end, ISO")
    span.add_argument("--n-nights", type=int, help="number of 24-h days from --start")
    ap.add_argument("--outdir", required=True, help="final output directory")
    ap.add_argument(
        "--local-scratch",
        default=None,
        help="run in a new directory under this local path, then copy to --outdir (recommended on NFS)",
    )
    ap.add_argument("--coverage", choices=("exact", "moc"), default=None, help="default: config (exact)")
    ap.add_argument("--layout", default=None, help="ring layout name or path; default: config (A170r_1200)")
    ap.add_argument("--cycle", default=None, help="filter cycle, comma-separated; default: config")
    ap.add_argument("--seed", type=int, default=None, help="Survey seed; drawn and recorded if omitted")
    ap.add_argument("--nproc", type=int, default=None, help="CPU workers for photometry; default: config")
    ap.add_argument("--sim-depth", type=int, default=None, help="HEALPix depth (moc engine only)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument(
        "--weather",
        dest="weather",
        action="store_true",
        default=None,
        help="apply the nightly weather cull (default: config, on)",
    )
    g.add_argument(
        "--no-weather", dest="weather", action="store_false", help="observe every night (deterministic span)"
    )
    ap.add_argument("--no-record-stats", action="store_true", help="skip per-night swap / n_looks / edge stats")
    ap.add_argument(
        "--shard",
        default=None,
        help="K/N: run only shard K (0-based) of N of the span, whole nights, with the full run's seeds and draws; "
        "summaries are left to `asim survey-merge`",
    )
    return ap


def parse_shard(text: str | None) -> tuple[int, int] | None:
    """``"K/N"`` -> (K, N), or None."""
    if text is None:
        return None
    k, n = (int(v) for v in text.split("/"))
    if not (n >= 1 and 0 <= k < n):
        raise ValueError(f"--shard {text}: need 0 <= K < N")
    return k, n


def configure(args: argparse.Namespace, workdir: str) -> dict:
    """Apply the arguments to the global config; return the resolved run settings."""
    t0, t1 = resolve_span(args.start, args.end, args.n_nights)
    s = c.survey
    s.start_date, s.end_date = t0, t1
    if args.coverage is not None:
        s.coverage = args.coverage
    if args.layout is not None:
        c.packing_strategy.layout_file = args.layout
    if args.cycle is not None:
        c.filter_strategy.options = args.cycle.split(",")
        c.filter_strategy.validate()
    if args.nproc is not None:
        c.nproc = args.nproc
    if args.sim_depth is not None:
        s.sim_depth = args.sim_depth
    if args.weather is not None:
        s.apply_weather = bool(args.weather)
    c.output.output_dir = workdir
    c.output.cadence_levels = ["ratchet", "night"]
    c.output.save_grid_tables = True
    shard = parse_shard(getattr(args, "shard", None))
    if shard is not None and s.coverage != "exact":
        raise ValueError("--shard needs the exact coverage engine")
    if shard is not None and args.seed is None:
        raise ValueError("--shard needs --seed: every shard of a run must draw from the same seed")
    seed = args.seed if args.seed is not None else int(np.random.SeedSequence().generate_state(1)[0] >> 1)
    return {
        "start": t0.isoformat(),
        "end": t1.isoformat(),
        "coverage": s.coverage,
        "ratchet_len": s.ratchet_len,
        "reset_min": s.reset_min,
        "cycle": list(c.filter_strategy.options),
        "seed": int(seed),
        "nproc": c.nproc,
        "apply_weather": s.apply_weather,
        **({} if shard is None else {"shard": list(shard)}),
    }


def night_table(manifest: dict) -> list[dict]:
    """One row per night and band from an exact_manifest.json, plus the combined stack (band ``comb``) if present."""
    rows = []
    from .survey import COMBINED_BAND

    for nt in manifest["nights"]:
        for band in list(manifest["bands"]) + [COMBINED_BAND]:
            if f"{band}_n_minipix" not in nt:
                continue
            rows.append(
                {
                    "night": nt["night"],
                    "mjd_min": nt["mjd_min"],
                    "mjd_max": nt["mjd_max"],
                    "band": canonical_band(band),
                    "n_minipix": nt[f"{band}_n_minipix"],
                    "area_deg2": nt.get(f"{band}_area_deg2"),
                    "median_limmag": nt[f"{band}_median_limmag"],
                    "p16_limmag": nt[f"{band}_p16_limmag"],
                    "p84_limmag": nt[f"{band}_p84_limmag"],
                    "median_n_obs": nt[f"{band}_median_n_obs"],
                    "mean_n_obs": nt[f"{band}_mean_n_obs"],
                    "median_n_obs_base": nt.get(f"{band}_median_n_obs_base"),
                    "median_n_obs_fast": nt.get(f"{band}_median_n_obs_fast"),
                    "n_ratchets": nt.get("n_ratchets"),
                    "moon_frac_min": nt.get("moon_frac_min"),
                    "moon_frac_median": nt.get("moon_frac_median"),
                    "moon_frac_max": nt.get("moon_frac_max"),
                    "n_fast_ratchets": nt.get("n_fast_ratchets"),
                }
            )
    return rows


def span_summary(workdir: str, manifest: dict, chunk: int = 2048) -> dict:
    """Depth and coverage of the whole span from the minipix totals (owned minipixes only)."""
    from .coverage_exact import get_backend
    from .tanseg_coverage import MINIPIX_AREA_DEG2, owned_mask, run_ivar_convention, signal_rate

    xp = get_backend("auto")
    d = os.path.join(workdir, "minipix")
    tid = np.load(os.path.join(d, "tanseg_id.npy"))
    ivar = np.load(os.path.join(d, "total_ivar.npy"), mmap_mode="r")
    nobs = np.load(os.path.join(d, "total_nobs.npy"), mmap_mode="r")
    scaled, unit = run_ivar_convention(manifest)
    fast_path = os.path.join(d, "total_fast_units.npy")
    nfast = np.load(fast_path, mmap_mode="r") if os.path.exists(fast_path) else None
    zps = manifest["band_zeropoints"]
    cad = manifest.get("cadence") or {}  # the run's own cadences; older manifests: this process's config
    snr = manifest.get("detection_snr", c.survey.detection_snr)
    t60 = cad.get("base_cadence_s", c.survey.base_cadence_s)
    t1 = cad.get("fast_cadence_s", c.survey.fast_cadence_s)
    out = {}
    for b, band in enumerate(manifest["bands"]):
        mags, ns = [], []
        for s in range(0, len(tid), chunk):
            sl = slice(s, s + chunk)
            n60 = np.asarray(nobs[b, sl], np.float64)
            n1 = np.asarray(nfast[b, sl], np.float64) * unit if nfast is not None else 0.0 * n60
            if not (n60.any() or (nfast is not None and n1.any())):
                continue
            n = n60 + n1
            iv = np.asarray(ivar[b, sl], np.float64)
            own = owned_mask(tid[sl], xp)
            ok = (iv > 0) & (n > 0) & (own.get() if xp is not np else own)
            rate = signal_rate(iv[ok], n60[ok], n1[ok], snr, zps[band]["band_qe"], t60, t1, scaled=scaled)
            mags.append((-2.5 * np.log10(rate / zps[band]["zp_photons_per_sec"])).astype(np.float32))
            ns.append(n[ok].astype(np.float32))
        m, n = np.concatenate(mags), np.concatenate(ns)
        out[canonical_band(band)] = {
            "n_minipix": int(len(m)),
            "area_deg2": float(len(m) * MINIPIX_AREA_DEG2),
            "median_limmag": float(np.median(m)),
            "p16_limmag": float(np.percentile(m, 16)),
            "p84_limmag": float(np.percentile(m, 84)),
            "median_n_obs": float(np.median(n)),
            "mean_n_obs": float(n.mean()),
        }
    if len(manifest["bands"]) == 2:  # matched flat-f_nu stack of both bands per minipix: m = 1.25 log10 sum 10^(0.8 m_b)
        from .survey import COMBINED_BAND

        mags, ns = [], []
        for s in range(0, len(tid), chunk):
            sl = slice(s, s + chunk)
            tot, ntot = None, None
            for b, band in enumerate(manifest["bands"]):
                n60 = np.asarray(nobs[b, sl], np.float64)
                n1 = np.asarray(nfast[b, sl], np.float64) * unit if nfast is not None else 0.0 * n60
                n = n60 + n1
                iv = np.asarray(ivar[b, sl], np.float64)
                ok = (iv > 0) & (n > 0)
                rate = signal_rate(
                    np.where(ok, iv, 1.0),
                    np.where(ok, n60, 1.0),
                    np.where(ok, n1, 0.0),
                    snr,
                    zps[band]["band_qe"],
                    t60,
                    t1,
                    scaled=scaled,
                )
                m = -2.5 * np.log10(rate / zps[band]["zp_photons_per_sec"])
                term = np.where(ok, 10.0 ** (0.8 * m), 0.0)
                tot = term if tot is None else tot + term
                ntot = np.where(ok, n, 0.0) if ntot is None else ntot + np.where(ok, n, 0.0)
            if not tot.any():
                continue
            own = owned_mask(tid[sl], xp)
            ok = (tot > 0) & (own.get() if xp is not np else own)
            mags.append((1.25 * np.log10(tot[ok])).astype(np.float32))
            ns.append(ntot[ok].astype(np.float32))
        m, n = np.concatenate(mags), np.concatenate(ns)
        out[COMBINED_BAND] = {
            "n_minipix": int(len(m)),
            "area_deg2": float(len(m) * MINIPIX_AREA_DEG2),
            "median_limmag": float(np.median(m)),
            "p16_limmag": float(np.percentile(m, 16)),
            "p84_limmag": float(np.percentile(m, 84)),
            "median_n_obs": float(np.median(n)),
            "mean_n_obs": float(n.mean()),
        }
    return out


def record_stats(workdir: str, n_sample_tiles: int = 4000, seed: int = 5, nproc: int = 1) -> list[dict]:
    """Per-night statistics from the per-epoch records.

    Pointing-to-pointing band swap, seam share, both-band share, same-band n_looks share (on a tile sample), and
    the southern edge in of-date declination.  The nights' tile samples are drawn in night order, then the nights
    run on ``nproc`` processes.
    """
    recs = sorted(glob.glob(os.path.join(workdir, "epochs", "ratchet_*.npz")))
    by_night: dict[int, list[str]] = {}
    for f in recs:
        with np.load(f) as d:
            by_night.setdefault(int(d["night"]), []).append(f)
    rng = np.random.default_rng(seed)
    jobs = []
    for night, files in sorted(by_night.items()):
        with np.load(files[0]) as d:
            u = np.unique(d["tanseg_id"])
        jobs.append((night, files, np.sort(rng.choice(u, min(n_sample_tiles, len(u)), replace=False))))
    if nproc <= 1 or len(jobs) < 2:
        return [_night_record_stats(*j) for j in jobs]
    import multiprocessing as mp

    with mp.get_context("forkserver").Pool(min(nproc, len(jobs))) as pool:
        return pool.starmap(_night_record_stats, jobs, chunksize=1)


def _night_record_stats(night: int, files: list[str], sample: np.ndarray) -> dict:
    """:func:`record_stats` for one night's records on its tile sample."""
    import astropy.time as atime
    import erfa

    from . import skymap_shim as sh

    xi, eta = sh.minipix_offsets()
    labels, looks_ge2, looks_cov, south = [], 0, 0, []
    for f in files:
        with np.load(f) as d:
            tids, band, pf = d["tanseg_id"], d["band"], int(d["partial_from"])
            pm = np.unpackbits(d["partial_mask"], axis=1)[:, : sh.N_MINIPIX].astype(bool)
            mjd_first = float(d["mjd_first"])
        t = atime.Time(mjd_first, format="mjd", scale="utc")
        M = erfa.c2i06a(t.tt.jd1, t.tt.jd2)
        ra_c, dec_c = sh.tile_center(tids)
        s = np.flatnonzero(dec_c < -20)
        if len(s):
            T, E, N = sh.tangent_basis(ra_c[s], dec_c[s])
            P = T[:, None, :] + xi[None, :, None] * E[:, None, :] + eta[None, :, None] * N[:, None, :]
            P /= np.linalg.norm(P, axis=-1, keepdims=True)
            dec = np.degrees(np.arcsin((P @ M.T)[..., 2]))
            m = np.ones((len(s), sh.N_MINIPIX), bool)
            part = s >= pf
            m[part] = pm[s[part] - pf]
            south.append(float(dec[m].min()))
        lab = np.zeros((len(sample), sh.N_MINIPIX), np.int8)
        cnt = np.zeros((2, len(sample), sh.N_MINIPIX), np.int16)
        pos = np.searchsorted(sample, tids)
        ok = (pos < len(sample)) & (sample[np.clip(pos, 0, len(sample) - 1)] == tids)
        for k in np.flatnonzero(ok):
            mk = np.ones(sh.N_MINIPIX, bool) if k < pf else pm[k - pf]
            lab[pos[k]] |= np.where(mk, 1 << int(band[k]), 0).astype(np.int8)
            cnt[min(int(band[k]), 1), pos[k]] += mk
        looks_cov += int((cnt.sum(0) > 0).sum())
        looks_ge2 += int((cnt >= 2).any(0).sum())
        labels.append(lab)
    L = np.stack(labels)
    a, b = L[:-1], L[1:]
    tr = (a > 0) & (b > 0)
    swap = tr & (((a == 1) & (b == 2)) | ((a == 2) & (b == 1)))
    pure = tr & (a < 3) & (b < 3)
    seen = (L > 0).any(0)
    return {
        "night": night,
        "n_ratchets": len(files),
        "swap": float(swap.sum() / max(tr.sum(), 1)),
        "swap_single_band": float(swap.sum() / max(pure.sum(), 1)),
        "seam_pointings": float((L == 3).sum() / max((L > 0).sum(), 1)),
        "both_bands_in_night": float(((L & 1).any(0) & (L & 2).any(0)).sum() / max(seen.sum(), 1)),
        "same_band_looks_ge2": float(looks_ge2 / max(looks_cov, 1)),
        "southern_edge_cirs_min": float(min(south)) if south else None,
        "southern_edge_cirs_max": float(max(south)) if south else None,
    }


def run(argv: list[str] | None = None) -> dict:
    """Parse, configure, run, summarise, and copy from local scratch if asked.  Returns the span summary."""
    from .provenance import capture_start_state

    capture_start_state()  # the commit this run starts from
    args = build_parser().parse_args(argv)
    outdir = os.path.abspath(args.outdir)
    if args.local_scratch:
        os.makedirs(args.local_scratch, exist_ok=True)
        workdir = tempfile.mkdtemp(prefix="argussim_", dir=args.local_scratch)
    else:
        os.makedirs(outdir, exist_ok=True)
        workdir = outdir
    settings = configure(args, workdir)
    settings.update({"outdir": outdir, "workdir": workdir})
    log.info(
        f"Survey {settings['start']} -> {settings['end']}, coverage {settings['coverage']}, seed {settings['seed']}"
    )

    from .provenance import write_provenance
    from .survey import Survey

    t_start = time.time()
    pool_at_exit = None
    survey = Survey()
    shard = tuple(settings["shard"]) if "shard" in settings else None
    manifest = survey.run(seed=settings["seed"], shard=shard)
    if manifest is None:
        raise SystemExit("No ratchets survived culling")
    wall = time.time() - t_start
    try:
        import cupy as cp

        pool_at_exit = cp.get_default_memory_pool().total_bytes()
    except Exception:
        pass

    summary: dict = {
        "settings": settings,
        "wall_s": wall,
        "gpu_pool_bytes_at_exit": pool_at_exit,
        "gpu_device_used_peak_bytes": manifest.get("gpu_device_used_peak_bytes"),
        "gpu_pool_fraction": manifest.get("gpu_pool_fraction"),
        "depth_convention": manifest.get("depth_convention"),
    }
    if shard is None:
        summarise(workdir, manifest, summary, record=not args.no_record_stats)
    summary["disk_bytes"] = int(sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(workdir) for f in fs))
    with open(os.path.join(workdir, "span_summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=float)
    write_provenance(workdir, "survey", settings)

    if workdir != outdir:
        t_copy = time.time()
        shutil.copytree(workdir, outdir, dirs_exist_ok=True)
        summary["copy_s"] = time.time() - t_copy
        with open(os.path.join(outdir, "span_summary.json"), "w") as f:
            json.dump(summary, f, indent=1, default=float)
        shutil.rmtree(workdir)
        log.info(f"Copied {workdir} -> {outdir} in {summary['copy_s']:.0f} s and removed the local copy.")
    return summary


def summarise(workdir: str, manifest: dict, summary: dict, record: bool = True) -> dict:
    """Night table, span summary and (``record``) per-night record statistics of an exact run, into ``summary``."""
    if manifest.get("coverage") != "exact":
        return summary
    import pandas as pd

    rows = night_table(manifest)
    pd.DataFrame(rows).to_csv(os.path.join(workdir, "night_summary.csv"), index=False)
    summary["nights"] = rows
    t0 = time.time()
    if record:
        stats = record_stats(workdir, nproc=c.nproc)
        pd.DataFrame(stats).to_csv(os.path.join(workdir, "night_record_stats.csv"), index=False)
        summary["night_record_stats"] = stats
        log.info(f"Per-night record statistics in {time.time() - t0:.0f} s.")
    t0 = time.time()
    summary["span"] = span_summary(workdir, manifest)
    log.info(f"Span summary in {time.time() - t0:.0f} s.")
    return summary


def build_merge_parser() -> argparse.ArgumentParser:
    """Return the argument parser of ``asim survey-merge``."""
    ap = argparse.ArgumentParser(description="Merge the shards of a sharded `asim survey` run and summarise it.")
    ap.add_argument("shards", nargs="+", help="the shards' output directories (every K of one N)")
    ap.add_argument("--outdir", required=True, help="merged output directory (new or empty)")
    ap.add_argument("--nproc", type=int, default=None, help="processes for the record statistics; default: config")
    ap.add_argument("--no-record-stats", action="store_true", help="skip per-night swap / n_looks / edge stats")
    ap.add_argument("--move", action="store_true", help="move the epoch records instead of hard-linking them")
    return ap


_SHARD_FREE = ("shard", "outdir", "workdir", "nproc")
# exact_manifest keys that legitimately differ between the shards of one run: their own nights and ratchets, the
# device and its memory, the starting commit (recorded per shard), and descriptive text.  Every other key (bands,
# zero points, seeing, PSF model and paths, relative illumination, camera downtime, atmosphere, priors, Moon mask,
# cadences, image motion, ivar convention, ...) defines the physics and must agree.
_MANIFEST_SHARD_FREE = (
    "nights",
    "ratchets",
    "n_ratchets",
    "backend",
    "gpu_pool_fraction",
    "gpu_device_used_peak_bytes",
    "gpu_device_total_bytes",
    "git_start",
    "depth_convention",
    "shards",
)


def manifest_differences(a: dict, b: dict) -> list[str]:
    """Physics-defining keys (all but :data:`_MANIFEST_SHARD_FREE`) whose values differ between two manifests."""
    keys = (set(a) | set(b)) - set(_MANIFEST_SHARD_FREE)
    return sorted(k for k in keys if a.get(k) != b.get(k))


def merge(argv: list[str] | None = None) -> dict:
    """Merge shards into one run directory equal to the unsharded run.

    Epoch records are hard-linked (or moved); the minipix totals are summed in shard order (the float32 inverse
    variances differ from a single run's night-by-night sum only by rounding); the nights are concatenated.
    """
    from .provenance import capture_start_state

    capture_start_state()  # the commit the merge starts from
    args = build_merge_parser().parse_args(argv)
    if args.nproc is not None:
        c.nproc = args.nproc
    t_start = time.time()
    shards = []
    for d in args.shards:
        with open(os.path.join(d, "span_summary.json")) as f:
            ss = json.load(f)
        with open(os.path.join(d, "exact_manifest.json")) as f:
            man = json.load(f)
        if "shard" not in ss["settings"]:
            raise ValueError(f"{d} is not a shard")
        shards.append((tuple(ss["settings"]["shard"]), d, ss, man))
    shards.sort(key=lambda t: t[0])
    n = shards[0][0][1]
    if [k for (k, _), *_ in shards] != list(range(n)) or any(nn != n for (_, nn), *_ in shards):
        raise ValueError(f"need every shard 0..{n - 1} of {n} once, got {[t[0] for t in shards]}")
    base = {k: v for k, v in shards[0][2]["settings"].items() if k not in _SHARD_FREE}
    for (k, _), d, ss, man in shards:
        other = {kk: v for kk, v in ss["settings"].items() if kk not in _SHARD_FREE}
        if other != base:
            raise ValueError(f"shard {k} ({d}) was run with different settings: {other} vs {base}")
        diff = manifest_differences(man, shards[0][3])
        if diff:
            raise ValueError(f"shard {k} ({d}) differs from shard 0 in {', '.join(diff)}")
    ranges = [man["ratchets"] for *_, man in shards]
    for (a0, a1), (b0, _) in zip(ranges, ranges[1:]):
        if b0 != a1 + 1:
            raise ValueError(f"shards are not contiguous: {ranges}")

    outdir = os.path.abspath(args.outdir)
    os.makedirs(os.path.join(outdir, "epochs"), exist_ok=True)
    os.makedirs(os.path.join(outdir, "minipix"), exist_ok=True)
    if os.listdir(os.path.join(outdir, "epochs")) or os.listdir(os.path.join(outdir, "minipix")):
        raise ValueError(f"{outdir} is not empty")

    # epoch records: plan-wide ratchet indices, so the names never collide
    n_rec = 0
    for *_, d, _ss, _man in shards:
        src = os.path.join(d, "epochs")
        for name in sorted(os.listdir(src)):
            a, b = os.path.join(src, name), os.path.join(outdir, "epochs", name)
            if args.move:
                os.replace(a, b)
            else:
                try:
                    os.link(a, b)
                except OSError:
                    shutil.copy2(a, b)
            n_rec += 1
    log.info(f"Linked {n_rec} epoch records from {n} shards.")

    # minipix totals: sum the shards' run totals in row blocks
    mp_out = os.path.join(outdir, "minipix")
    tid = np.load(os.path.join(shards[0][1], "minipix", "tanseg_id.npy"))
    for *_, d, _ss, _man in shards[1:]:
        if not np.array_equal(np.load(os.path.join(d, "minipix", "tanseg_id.npy")), tid):
            raise ValueError(f"{d}: different tanseg grid")
    np.save(os.path.join(mp_out, "tanseg_id.npy"), tid)
    for key, dtype in (("ivar", np.float32), ("nobs", np.uint32), ("fast_units", np.uint32)):
        parts = [os.path.join(d, "minipix", f"total_{key}.npy") for *_, d, _ss, _man in shards]
        parts = [np.load(p, mmap_mode="r") for p in parts if os.path.exists(p)]
        if not parts:
            continue
        out = np.lib.format.open_memmap(os.path.join(mp_out, f"total_{key}.npy"), "w+", dtype, parts[0].shape)
        for r0 in range(0, parts[0].shape[1], 4096):
            blk = np.array(parts[0][:, r0 : r0 + 4096], dtype)
            for q in parts[1:]:
                blk += q[:, r0 : r0 + 4096]
            out[:, r0 : r0 + 4096] = blk
        out.flush()
        del out
    log.info(f"Summed the minipix totals in {time.time() - t_start:.0f} s.")

    manifest = dict(shards[0][3])
    manifest["nights"] = [nt for *_, man in shards for nt in man["nights"]]
    manifest["n_ratchets"] = int(sum(man["n_ratchets"] for *_, man in shards))
    manifest["ratchets"] = None
    manifest["gpu_device_used_peak_bytes"] = max(int(man["gpu_device_used_peak_bytes"]) for *_, man in shards)
    manifest["shards"] = [
        {"shard": list(k), "dir": os.path.abspath(d), "ratchets": man["ratchets"], "git_start": man.get("git_start")}
        for k, d, _ss, man in shards
    ]
    manifest["git_start"] = capture_start_state()  # the merge's own commit; each shard's is under "shards"
    with open(os.path.join(outdir, "exact_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1, default=float)

    settings = dict(base, outdir=outdir, workdir=outdir, nproc=c.nproc, shards=n)
    summary: dict = {
        "settings": settings,
        "wall_s": float(max(ss["wall_s"] for _k, _d, ss, _m in shards)),
        "shard_wall_s": [float(ss["wall_s"]) for _k, _d, ss, _m in shards],
        "gpu_pool_bytes_at_exit": max(
            (ss.get("gpu_pool_bytes_at_exit", ss.get("gpu_pool_peak_bytes")) or 0) for _k, _d, ss, _m in shards
        ),
        "gpu_device_used_peak_bytes": manifest["gpu_device_used_peak_bytes"],
        "gpu_pool_fraction": manifest.get("gpu_pool_fraction"),
        "depth_convention": manifest.get("depth_convention"),
    }
    summarise(outdir, manifest, summary, record=not args.no_record_stats)
    summary["merge_s"] = time.time() - t_start
    summary["disk_bytes"] = int(sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(outdir) for f in fs))
    with open(os.path.join(outdir, "span_summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=float)
    from .provenance import write_provenance

    write_provenance(outdir, "survey", settings)
    log.info(f"Merged {n} shards into {outdir} in {summary['merge_s']:.0f} s.")
    return summary
