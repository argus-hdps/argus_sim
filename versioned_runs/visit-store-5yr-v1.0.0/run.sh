#!/bin/bash
# The ArgusSim I five-year run and its visit store (v1), as run: two shards in parallel on one GPU, merged, then
# the store built.  Run from this directory (asim reads argussim.toml from the working directory).
# Needs the per-OTA PSF assignment named in argussim.toml (not distributed).  Each shard takes ~10 h and ~15 GB of
# GPU memory on an NVIDIA GPU; the merged run is ~100 GB and the store 6.7 GB.
set -euo pipefail
OUT=${1:-delivered-5yr-2028-mcd-r3}
A="--start 2028-01-01T00:00 --n-nights 1827 --seed 1 --weather --nproc 16"
pids=()
for k in 0 1; do asim survey $A --shard $k/2 --outdir $OUT-s$k > $OUT-s$k.log 2>&1 & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done   # stops here if a shard failed
asim survey-merge $OUT-s0 $OUT-s1 --outdir $OUT --nproc 64
python -m argus_sim.lightcurve build $OUT --out $OUT-store
