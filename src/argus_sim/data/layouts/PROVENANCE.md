# Layout Data Provenance

The default ring layout is `A170r_1200` (`A170r_1200_telescopes.csv`, band table
`A170r_1200_bands_alt5_2026-11-06.csv`). Registry: `argus_sim.ring_layout.LAYOUTS`.

## A170r_1200_telescopes.csv (array layout)

PROVENANCE: github.com/argus-hdps/array_arrangement @ 9206cc3b13236a4c9fda2b1164db9e634f7ca241,
`array_layout/A170r_1200_telescopes.csv`. Its data rows are identical to that file (sha256 of the file shipped here:
0d2b3154541c5f083e57e8183756696cb234ff8e3e8e660bcf8eb4c045b8c9d1). The generator at the same commit writes the same rows:
`argus_array_layout.get_layout('A170r_1200')` then `write_telescope_csv(cams, layout_name='A170r_1200')`. The layout is described in
`array_layout/README_LAYOUT_A170r_1200.md` of that repository.

1200 OTAs in 22 rings (zenith distance 1.0-51.24 deg, pitch 2.392494 deg) on 8 subarrays, 4 mount types x 2
(subarray = 2*type + parity; 133/133/151/151/159/159/157/157 OTAs). Each ring is split between the two mounts of one
type at alternate stations. The camera field is 3.252897 deg (along the ring) x 2.442494 deg (radial). The file's `az_deg` is a station bearing (0 = east, 90 = south). Every sight line points to bearing
`az_deg + 180`, i.e. compass azimuth `az_deg + 270` (north 0, east 90), as array_arrangement states from 551a968 on. The
loader adds 270 deg. Versions of this package before the fix added 90 deg, read from the generator at 9206cc3, whose tracking axis
put the pole toward the south (fixed upstream in 551a968). The footprint is invariant under that 180-deg rotation, but which
OTA sits where is not: 49% of positions change band and mount.

The layout is registered as `A170r_1200` (the default) with the band table below. `A170r_1200-strips` is the same
layout with bands assigned by the strip rule. `A170r_1200-b2r1` is the same layout with the 2:1 comparison table below.

## A170r_1200_bands_alt5_2026-11-06.csv (A170r_1200 band table, default)

sha256 e4227b31dc529fd76d7f53bf7670e1277e37ee52e4ab81af5dcc141bc5d1cc35; 600 OTAs in beta (`b`) and 600 in rho. Re-optimised on 2026-11-06 after the compass-azimuth fix, with
language (e) of the 2026-09-23 study (annealing over flips of the 598 E/W twin pairs, 16 starts x 64M steps, 5% dec-line
tolerance) on the array-frame transition model at the McDonald latitude (30.6716). Array-frame alternation 0.8493 (upper
bound 0.9608); the exact coverage engine gives 0.8494 over one summer season (2026-06-01 + 91 nights), against 0.6528 for
the strip rule and 0.5776 for the 2026-09-23 table in the corrected placement. Every twin pair carries opposite bands, so
every 0.5-deg dec line is balanced exactly, or to 3.7% on the lines of ring 0. 588 of the 1,200 OTAs differ from the
2026-09-23 table.

## A170r_1200_bands_b2r1_2026-11-08.csv (2:1 comparison table, layout `A170r_1200-b2r1`)

sha256 67a3c23ff7b67bbc68e29075dd978a93db02da29935861faf0d36f563df5f6e0; 800 OTAs in beta (`b`) and 400 in rho. A
comparison design for a 2:1 beta:rho split, not the default. Optimised on 2026-11-08 on the same array-frame transition
model and McDonald latitude as the default table: free per-OTA annealing over beta/rho swap moves (16 starts x 64M
steps) maximising alternation subject to a beta share of 2/3 on every constrained 0.5-deg dec line to 5% (relative).
Eight edge lines (dec -22.0, -21.5 and 80.0-83.0, 0.4% of the line area) are covered by 2-10 OTAs and cannot reach 5%;
their tolerance is the best joint split of those OTAs (exhaustive) plus 0.5%, up to 26% on the two northernmost lines.
Array-frame alternation 0.7166 (upper bound 0.9608; the 1:1 default reaches 0.8493); the exact coverage engine gives
0.7166 over one summer season (2026-06-01 + 91 nights), a beta share of exposures of 0.6667, and 96.6% of the
exposure-weighted tile area within 10% of the 2/3 share (93.3% for the 1:1 default against 1/2).

## A170r_1200_bands_alt5_2026-09-23.csv (superseded A170r_1200 band table)

Optimised for the pre-fix (+90 deg) placement; kept because stores built before 2026-11-06 record it.

sha256 1a380a9bf8bcb48309572cb43a1063208562e1dd8e5fd841200e37f0daa431ba; 600 OTAs in beta (`b`) and 600 in rho. The
header comments were updated on 2026-10-21 to use the name beta instead of the old `g`; the data rows are unchanged. Stores built
before then record the earlier file's sha256, 51f8b087a78b1f69244a4ebfd334aeb50462eafc21dc6a9959f7755460d4da4c. The assignment maximises band alternation between successive 16-minute pointings (ratchets)
while balancing the two bands on every 0.5-deg dec line. The layout is E/W mirror-symmetric: 598 twin pairs of OTAs
have identical dec-line coverage and sit on opposite mounts. The table gives every pair opposite bands, so each
0.5-deg dec line is balanced exactly, or to 3.7% on the lines of ring 0. The array-frame alternation between
successive pointings is 0.8492 with overlaps credited (upper bound 0.9608; the strip rule gives 0.653). The exact
coverage engine gives 0.8493 over one summer season.
