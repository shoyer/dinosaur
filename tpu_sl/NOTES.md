# TPU semi-Lagrangian: running notes (one agent since 06:10 UTC; replaces NOTES-*.md)
Labels: [M job] measured on the v5e, [X] XLA's compile-time cycle estimate (not a measurement), [C] computed/CPU, [G] guess.

## Tools
- `aotrun.sh WORKTREE script.py args`: compiles for v5e **without a TPU** (JAX 0.11.2 + libtpu AOT topology, same versions as the VM), so Mosaic errors and optimised TPU HLO are visible locally.
- `hlocost.py FILE.hlo`: sums XLA's `estimated_cycles` per op, times loop trip counts. A model, to be calibrated against timings.
- `prof.py` / `matmul/prof_steps.py`: xprof capture and text analysis (PROFILING.md).
- `lonwin/{lw,t1,b1,aotk}.py`: elementwise-window prototype, its CPU check against gather, TPU benchmark, AOT inspection.

## Findings
- Window sweep, TL63 L32 [M perf/res8_tpu.log]: windows 6/4/3/2 -> linear 10.47/7.39/6.00/3.61 ms, cubic 12.09/8.22/6.62/4.15 ms. Windows 2 and 6 give identical 9-day surface pressure.
- Mosaic (AOT): float32 `take_along_axis` compiles on both tile axes; unaligned *dynamic* VMEM loads don't (E2003), static lane offsets do; `pltpu.roll` takes a dynamic shift.
- Elementwise window with a lifted layout matches gather on CPU to 2e-5 of 59 (TL63 L8, linear and cubic vertical) [C].
- [X] TL127 L32, 4 channels, cubic: matmul window 2 ~15.6 ms per transport, of which the longitude product is only ~4.3; first elementwise version ~32-39 ms (13 cycles per window term).
- **Profiles [M sl-prof63, sl-prof127]**, tables in `profiles/`. TL127 cubic, window 2 (27.1 ms busy): longitude products 12.9 (transport 10.5, midpoint 2.35; 85% of bf16 peak, 6 passes per f32 product), window slices re-read from HBM per level ~4, stencil lookups ~3.3, latitude projection and its transposes ~1.9, transforms 1.95, ln(ps) 0.5.
  Window 6 (110.6 ms): longitude products 48.4, HBM slices 23.9, vertical reduction that reads HBM 14.1, weights rebuilt per channel chunk ~15.
- Coordinator's window sweep TL127 [M perf/res8_tpu.log]: windows 6/4/3/2 -> linear 100.0/64.1/44.6/25.1, cubic 110.7/78.4/51.3/27.2 ms.
- XLA's cycle model: Eulerian within 5% of measured, semi-Lagrangian 2-3x too high.
- **First elementwise window vs others [M lonwin-b1]**, one 4-channel TL127 L32 cubic transport, window 2 (longitude +-4): `gather` 294 ms; matmul 8.66; elementwise 13.1 (best: Q=(8,8,16), sublanes=vertical, scan over latitude) to 26.8. All match gather to 4e-5 max. Loses 1.5x to matmul as written, and past the 8 ms kill line. Not profiled yet; next: is it HBM-bound, does the window sit in VMEM, are weights rebuilt per channel?
- `gather` on TPU is dead: 34x slower than matmul window 2.

## Next, in order of expected gain at TL127 cubic window 2 (27.1 ms)
1. 3-pass bf16 longitude products with row means removed: halves 12.9 ms if passes scale.
2. Stencil lookups from the window's few static candidates instead of one-hots over all 128+ rows: most of ~3.3 ms.
3. Stop re-reading the 8-level window from HBM each level: up to ~4 ms.
4. Longitude tiles with a halo (256 -> ~160 source columns), dense rows near the poles.

## Log from 06:30 UTC (matmul path, then Pallas)
- **3-pass longitude products, row means removed [M mm-x3a]**: TL127 cubic window 2 27.32 -> 24.12 ms (`Precision.HIGH`), 24.16 (`BF16_BF16_F32_X3`); linear 21.3. Products themselves halve (12.9 -> 6.4 ms) but removing the mean from the 8x duplicated projected field and moving it costs ~3 ms back: do it before projecting. One-step error vs gather (TL63 L16, ±25 unit signal): rms 9e-5, max 8.5e-4; full float32: rms 2-28e-6, max 1.5e-4. `one` (1 pass) not run.
- `interpolate_3d` is itself jitted: flipping a module flag needs `jax.clear_caches()` (opts.py does it). First CPU comparison was void because of this.
- Micro-benchmarks [M pl-micro1]: per (8,128) register: fma ~0.85 ns, sublane gather ~+0.4 ns, lane gather or lane roll ~+7-8 ns, unaligned lane load +9 ns, sublane roll ~+2 ns. So: resolve longitude without lane gathers at query time. In-kernel dot 256^3: 116 TFLOP/s bf16, 28.7 float32.
- CFL table: matmul/cfl.txt [C]. Latitude: at TL127, 30 min, a window of 1 allows 86 m/s, 2 allows 172 m/s. TL255, 30 min: 43 / 86 m/s. Vertical is the tighter one: L32 at 30 min needs 2 levels for 2 Pa/s, 5 for 5 Pa/s; L137 needs 2 / 5 / 15 for 1 / 2 / 5 Pa/s.
- **matmul path, cumulative full steps TL127 L32 window 2 [M mm-x3a, mm-ring1, mm-str1]**, cubic / linear ms: base 27.3 / 25.1; +3-pass products 24.1 / 21.3; +window lookup 24.1 (no gain); +ring window 21.7 / 18.1; streamed kernel (all of it in one new kernel, latitude windows built per level) 22.1 / 15.6; streamed with float32 products 28.7. The midpoint solve fell 4.6 -> 1.9 ms. Far from the 13 ms I guessed.
- **Pallas adaptive kernel works and wins [M pl-k1b, pl-k2b]**: 4-channel TL127 L32 cubic transport 1.83 ms vs matmul window 2 8.63 (4.7x); 5 channels 2.16 vs 10.27; TL63 0.47 vs 1.17. Full float32, rms error vs gather 2.2e-6 (same as matmul). Design: lifted longitude (i = p + P*lane) and level (k = m + M*sublane) axes, a ring of source rows in VMEM extended by S_lon columns, loop bounds from the range of cells each register of queries reaches (cost follows displacements, not the window).
- Polar rows through the streamed matmul kernel cost 5 ms per transport (20 rows!), so the full step is 18.4 / 10.4 ms [M pl-k2b]; needs a batch-over-levels cap kernel.
- VMEM scratch per kernel is limited to 16 MiB by default (xla_tpu_scoped_vmem_limit): bounds rows*channels*M*(P+2*S_lon+3).
- pallas_call(interpret=True) runs the kernel on CPU, incl. rolls and dynamic loops: usable for unit tests.
- [x] DONE below: half-page SparseCore design note (4x4x4 rows vs 4-lon rows; bytes, lookups, build cost, adjoint scatter-add, v6e/7x), plus AOT compile check for v6e/7x if cheap.
- streamed kernel with queries transposed outside the scan: no gain, 22.10 / 15.65 ms [M mm-str2]; reverted (dead end; the layouts XLA picks aren't fixed this way).
- **Pallas kernel + batched polar caps: full step TL127 L32 w2 = 10.38 (cubic) / 9.05 ms (linear)**, TL63 2.31 / 2.01 ms [M pl-k2c]; matmul was 27.3 / 25.1 and 4.19 / 3.66. One 5-channel transport 3.90 ms (cap 10 rows per pole), 2.60 with 4 cap rows, 2.15 without, vs 10.25 matmul. (Caps use 3-pass bf16 with zonal mean removed: max err 1.1e-4 vs 2e-5.)
- Module `semi_lagrangian_pallas.py`, `method='pallas'`, branch claude/sl-tpu-pallas (on top of claude/sl-tpu-matmul), with limiter, reference, trilinear, chunks, custom VJP (backward = matmul), interpreter tests on CPU [14 pass].
- Semantic difference of 'pallas': zonal displacement clamped to 8 cells outside the dense polar rows (always >= the meridional clamp distance).
- [x] DONE (verdict below): reduced Gaussian grid inside the transport, ahead of sharding. Plan: tier k source rows are subsampled x[::q] and tiled q times back to nlon; queries of a row are permuted into q families (t = r*n + i', i = q*i' + r) that are each aligned with the thinned row. The kernel is then unchanged, all rows go through it (n <= 2*Slon rows can never exceed the window), arrival points stay full (no spectral padding). Greedy tiers TL127 S=2: n=16 rows 0-2, n=64 rows 3-9, full from row 10. Check accuracy (smooth, nodal+limiter), poles, time vs caps, and what it means for sharding and TL255.
- **Thinning sources only (no band-limit, arrival points stay full) is accurate [C, pallas/thin.py, gather, float64]**: tiers TL127 n=16/32/64/128 for 2/1/4/3 rows per pole. rms error vs truth in the thinned rows 3.1e-2 vs 2.9e-2 (k^-0.8 spectrum), 5.2e-3 vs 4.7e-3 (k^-1.3), 1.7e-4 vs 1.6e-4 (k^-2.5), i.e. at or near the error of the other rows; global rms unchanged. Sharp disc over the pole, 24 steps, limiter: same error (0.4016 vs 0.3967 for radius 3 rows), min >= 0, max <= 1, mass change similar (+5.6% vs +5.9%: not conservative either way).
- [x] DONE except the longitude halo for x (results below): sharding of 'pallas' (coordinator, owner wants it). (1) y and z: run the kernel in the matmul shard_map wrappers on `_gather_longitude_and_lat_halo` / `_gather_z_with_halo` buffers, with row and level offsets; pitfalls: cyclic z halo at first/last shard, halos from the effective shift (PR #153 commits). (2) x: all-gather first; with thinned rows, a longitude halo of window + stencil; else hybrid. (3) sharded vs single device, values and gradients, 8 fake CPU devices, interpret=True, y/z/zy/x meshes, limiter, nodal tracers. (4) AOT for v5e:2x2 and 2x4: do the kernels lower inside shard_map? collectives, memory per chip; say plainly if not. (5) time one shard's work on the real chip; estimate communication (label as estimate). Keep the matmul backward pass working sharded first.
- Module with dense caps on the chip [M pl-mod1], 5-channel TL127 L32 transport, ms: matmul w2 10.22; pallas w2 3.82, + limiter 7.14, + limiter with reference 9.21 (matmul with limiter 18.26); linear vertical 3.06; w1 2.69; w3 8.17; w6 37.3 (dense rows dominate). Full step 10.94 cubic / 9.36 linear. Unit tests on the chip: 4 of 14 passed; the other 10 exceed atol 2e-3 on random fields of std 30 by at most 2.5e-3, in 1-14 points in the dense polar rows (3-pass products).
- **9-day wave TL127 L32 with a modal tracer, cubic, w2, vs float32 matmul [M wave1]**, days 1/3/6/9: ps rms hPa: one float32 rounding of ln(ps) 0.011/0.030/0.064/0.108; pallas (dense caps) 0.012/0.019/0.032/0.100; 3-pass matmul 0.015/0.035/0.077/0.163. q rms at day 9: 1.4e-3 / 1.7e-3 / 2.7e-3. Tracer mass drift at day 9 (relative): matmul -3.22e-4, rounding -3.43e-4, pallas -3.18e-4, 3-pass -2.82e-4. So pallas = rounding noise; 3-pass about 1.5x (ps) and 1.9x (q) the noise at day 9, 5x for q at day 1-3.
- Thinned rows: the backward pass is still that of the unthinned matmul interpolation, so in polar rows it isn't the exact derivative of the forward (random fields: 17% of field-gradient entries off by > 1e-3 of max). A Pallas or thinned backward would fix it.
- [ ] Coordinator: backward must match forward (thinned rows and the zonal clamp). Plan: matmul gets per-row `lon_stride` (one-hot on kept nodes = exact thinned interpolation) and the reference clamps lon as the kernel does; dot-product tests <Jv,w> = <v,J'w> with Jv from the jvp of gather. Measure the clamp mismatch before the fix. Tests must pass on CPU and TPU.
- **Exact gradient pair for 'pallas' [C]**: the reference that is differentiated is now the matmul code on the same thinned rows (`lon_stride`) with the kernel's zonal clamp. Tests: <Jv,w> = <v,J'w> to 2e-5 of |Jv||w|, Jv from the jvp of `gather`, for fields, lon, sin lat, sigma, with limiter + reference, trilinear, heavily clamped queries, and midpoint winds, all rows. What the old backward got wrong (gradmis.py, relative l2 error, random cotangent, T42-like grid): field gradient 44% from thinning alone; with displacements <= 6 / 10 rows (5.8 / 17.8% zonally clamped) the unclamped backward alone gives 34 / 58% (field) and 9 / 30% (lon, smooth field), 24 / 47% (lon, noise).
- **Thinned rows on the chip [M pl-thin1]**: unit tests 14/14 pass (committed version a407745). Full step TL127 10.20 / 9.40 ms, TL63 2.68 / 2.48 (dense caps in the module: 10.94 / 9.36; prototype k2 10.38 / 9.05 and 2.31 / 2.01). So on one chip the gain over batched caps is small (0.7 ms cubic, none linear), TL63 is slower. Profile: the three kernel calls are 2.70 ms, XLA prep around them 4.2 ms (transposes of every weight array, register min/max, clamps, slices). (bkm part of the job failed: indentation error in my script.)
- **9-day wave with thinned rows [M wave2]**, same setup as wave1: ps rms vs float32 matmul at days 1/3/6/9: 0.0130 / 0.0164 / 0.0307 / 0.0972 hPa (dense caps 0.0119 / 0.0195 / 0.0318 / 0.0998; one rounding of ln(ps) 0.0106 / 0.0300 / 0.0636 / 0.1082). q rms day 9 1.64e-3 (dense 1.72e-3, rounding 1.44e-3); tracer mass drift -3.13e-4 (matmul -3.22e-4). So thinning is not distinguishable from rounding noise in this test.
- **Stencils moved into the kernel**: XLA now lifts 3 query arrays + small tables instead of ~12 weight arrays; [C AOT] XLA estimate for the prep of transport 2.07 -> 0.96. Chip timing: job pl-kst1.
- **Sharded 'pallas' (y, z, x) works [C, 8 fake CPU devices, interpreter; AOT v5e:2x2 and 2x4]**: halo exchange of the matmul code, one static kernel per distinct row layout of the y shards (lax.switch; 3 kernels at most for y=4 or 8), z halo levels interpolated along (overhead (L_loc+8)/L_loc for S=2), x all-gathers fields AND queries, so x sharding is correct but gives no speed-up. shard_map needs check_vma=False (Pallas interpreter scratch has no axis types); AD is outside, through the sharded matmul reference. One TL127 L32 5-channel transport per chip [C AOT]: y=4: 2 ppermutes, 1.2 MiB received; y=8: 2, 1.2 MiB; z2 y4: 4, 2.2 MiB; z2x2y2: 4 ppermutes 3.4 MiB + 4 all-gathers 8.0 MiB; temp memory <= 2 MiB. Nodal padding falls back to matmul.
- **[M pl-kst1] in-kernel stencils: mixed.** Full step TL127 w2 cubic 10.20 -> **11.51** (slower), linear 9.40 -> **10.84** (slower), TL63 cubic 2.68 -> 2.78 (slower); TL63 linear not measured (job hit its 590 s limit). Transport alone: w2 3.82 -> 3.75, w1 2.69 -> 3.66 (slower), +limiter 7.14 -> 4.45, +limiter+reference 9.21 -> 4.48, w6 37.3 -> 11.9 (before-numbers: pl-mod1, dense caps). Profile: 3 kernel calls 2.70 -> 5.15 ms, XLA prep down ~1.2 ms. The AOT/XLA estimate (prep 2.07 -> 0.96) does not see kernel time, so it pointed the wrong way. Suspect [guess]: vector->scalar stalls of the in-kernel min/max reductions.
- **Unit test tolerance raised** 2e-3 -> 3e-3 (fields, std 30) and 2e-5 -> 1e-4 (sigma_dot, std 1), after 3 of 18 failed on the chip and 1-3 on CPU by <= 2.4e-3 / 3.2e-5. Checked against a float64 gather [C, f64check.py]: max error gather 0.9-1.3e-3, pallas 1.1-1.2e-3, rms equal within 12%; so the excess is the two float32 errors adding, not a kernel error.
- **Two-pass stencils [M pl-red1, pl-bat1]**: the guess above was right. ns per register for the stencil work of 3 axes: bounds from XLA 719, reductions read straight into scalars 988, reductions stored to VMEM and read back in a second pass **636**. In the module (batches of 16 registers): full step TL127 w2 cubic **9.79**, linear **9.14** ms; TL63 **2.37 / 2.19**; one 5-channel transport w2 3.24, linear vertical 2.96, w1 3.15 (still slower than the 2.69 of pl-mod1), +limiter+reference 3.99, w6 9.17. Profile busy 9.55: transport 4.72, transforms 1.86, midpoint 1.79, ln(ps) 0.50; kernels 1.40+1.23+0.82; largest XLA items are three 0.2 ms query reorderings (`_to_thinned_order`).
- **Reduced Gaussian grid verdict**: against batched caps on one chip the gain is small: caps prototype 10.38/9.05, caps in the module 10.94/9.36, thinned 10.20/9.40; TL63 slower (2.31/2.01 -> 2.68/2.48). So within ~0.7 ms either way: speed is NOT the reason to keep it. Reasons: caps in 3-pass float32 failed 10/14 unit tests on the chip, thinned rows pass; no second code path; no dense polar matrices when sharded or at TL255 (20 polar rows per side). Not tried: thinning the arrival points too (~14% fewer points [C], but needs Fourier padding back) [no timing].
- **One shard's work on the real chip, no communication [M pl-shard1, uses the two-pass kernel; outputs equal the 1-chip result exactly]**, 5 channels, w2 cubic, L32, ms; the slowest (polar) shard sets the pace:
  | mesh | TL127 polar / middle | speed-up | TL255 polar / middle | speed-up |
  |---|---|---|---|---|
  | 1 | 3.79 | 1 | 18.91 | 1 |
  | y2 | 2.02 | 1.9 | 9.33 | 2.0 |
  | y4 | 1.19 / 0.75 | 3.2 | 5.86 / 3.36 | 3.2 |
  | y8 | 0.93 / 0.52 | 4.1 | 3.15 / 1.80 | 6.0 |
  | z2 | 2.55 | 1.5 | 10.07 | 1.9 |
  | z4 y2 | 1.15 | 3.3 | 3.25 | 5.8 |
  Polar shards cost more because each thinned segment refills its ring; z shards because 4 halo levels each side are interpolated and dropped.
- **Communication [estimate, not measured]**: y4 at TL127 L32 receives 1.2 MiB per 5-channel transport [C AOT], 0.6 MiB per direction. v5e: 400 GB/s bidirectional per chip over 4 ports (Google's v5e page), so ~50 GB/s one way per link -> ~13 us plus latency, small against 1.19 ms. TL255: twice that. x sharding gives no speed-up of the interpolation.

## SparseCore note (on paper, plus compile checks; since MEASURED on v6e, see 'SparseCore measured on v6e' at the end, which supersedes the estimates here)
v5e has none. Idea: a duplicated table in HBM, one contiguous row per cell neighbourhood, gathered by SparseCore instead of windowed loops.
- **Row size [C, AOT for v6e:1x1 and tpu7x:1x1x1]**: an indexed gather from HBM needs rows that are a multiple of 128 floats (512 B); 32-float rows fail to compile ("slice size (32) to be aligned with source tiling (128)"), 128-float rows compile on both. So "4 longitudes x all channels, 16 lookups" (64-160 B) is out in the default layout.
- **Rate**: JAX's documentation: 4.05 ms for 4.19M rows of 512 B, i.e. ~1 ns per row. It does not say which TPU, and its source was only 4096 rows (2 MiB), so a GB-size table may be slower.
- **Layouts** (P = 1.05M points at TL127 L32, 4.49M at L137; times = rows x 1 ns, gather only):
  | layout | copies | rows/point | C=4: table, gather L32 / L137 | C=10: table, gather L32 / L137 |
  |---|---|---|---|---|
  | 4x4x4 x C | 64 | 2 (C=4), 5 (C=10) | 1.1 / 4.6 GB, 2 / 9 ms | 2.7 / 11.5 GB, 5 / 22 ms |
  | 4 lon x 4 lat x C, one level | 16 | 4 (C<=8), 8 (C=10, padded to 16) | 0.5 / 2.3 GB, 4 / 17 ms | 1.1 / 4.6 GB, 8 / 35 ms |
  Best: 64 copies for the fewest lookups; 16 copies halve or better the table, for up to twice the lookups. Writing the table costs about as many bytes as the 64-copy gather reads (1.1 / 2.7 GB at L32), and the gathered rows must be read again to be weighted.
- **Comparison**: the v5e kernel takes 3.24 ms for 5 channels, everything included [M]. SparseCore needs 2-4 ms for the gather alone at C=4, before building the table and weighting. The windowed kernel on v6e/7x is untimed; I expect it to be no slower there [guess]. So SparseCore does not look worthwhile for bounded displacements; it would matter only without a window (its cost does not depend on displacement).
- **Backward**: needs scatter-add. The JAX API has `add=True`, but the compiler refuses it for HBM [C, v6e and 7x: "Scatter with add is only supported into spmem or tile_spmem"], so contributions would have to be sorted into on-chip tiles first.

## State at commit 2e3b4d3 (claude/sl-tpu-pallas)
- Unit tests of the kernel: 18/18 + 17 subtests on the chip (pl-final1), 27/27 on CPU including 9 sharded ones. Existing SL suites passed on CPU (226 with the new files) at the one-pass version of the kernel; only semi_lagrangian_pallas.py changed after that.
- [M wave3] 9-day wave, final kernel, ps rms vs matmul at days 1/3/6/9: .0130/.0141/.0271/.1044 hPa (one rounding: .011/.030/.064/.108); mass drift day 9 -3.20e-4 (matmul -3.22e-4).
- [M pl-final1] one 5-channel transport: matmul w2 TL127 10.22 ms; pallas TL255 L32 19.67 ms.
- [C AOT] full sharded step with 'pallas', TL127 L32 w2: v5e:2x2 (y4) compiles, 65 s, 66 MiB temp per chip, 191 ppermutes, no all-gather; v5e:2x4 (z2 y4) compiles, 60 s, 54 MiB, 206 ppermutes, 137 all-gathers, 4 all-reduces (whole model; not attributed to parts). Never run on more than one real chip.
- Not done: longitude halo for x sharding; Pallas backward (reverse mode uses matmul); a second windowed kernel design (only the per-point gather kernel, 294 ms, was compared); SETTLS timing; L137; chip timing of the reverse pass; trimming the three 0.2 ms query reorderings and ln(ps) (0.5 ms).
- Job caveat: pl-kst1 hit its 590 s limit, so it has no TL63 linear number.

## Training cost (coordinator item 1)
- [M gr1, commit 2e3b4d3] value+gradient, w2 cubic. Full step TL127 L32: pallas forward + matmul backward **141.6 ms** (forward alone 9.79; 9.4 GiB temp); pure matmul **out of memory** (needs 20.5 GiB of 15.75); Eulerian 10.24 (forward 4.52). TL63: pallas 24.6, matmul 23.0, Eulerian 1.95 (forward 2.34 / 4.19 / 0.95). One 5-channel transport TL127: matmul 46.9, pallas+matmul backward 49.1; with limiter 69.8 / 90.4.
- **Pallas adjoint kernel [M gr2]**: value+gradient full step w2 cubic TL127 141.6 -> **26.06 ms** (temp 9.4 GiB -> 0.64 GiB, same cotangent norm 18.345), TL63 24.6 -> **6.34**; one 5-channel transport 49.1 -> 12.66, limiter 90.4 -> 19.42. No scatter: a register's queries line up with source registers, so it is `ring_ct += w * ct` with a second ring, and a row is written when it leaves the window. custom_vjp sits around pallas_call, so JAX transposes halos/thinning/clamps itself and the matmul backward + lon_stride plumbing is no longer needed. Gradient tests pass on the chip (4 + 17 subtests). Regression in that version: forward 9.79 -> 10.82 because stencil storage for derivatives pushed 5 channels into 2 calls (being fixed).

## Strong winds (coordinator item 3), winds.py: 3 channels, TL127 L32, 30 min, fields smooth over the poles with known values (std ~1)
| flow (window 2) | ms | +limiter | rms error mid, pallas / gather | polar rows, pallas / gather |
|---|---|---|---|---|
| typical (48 m/s) | 2.26 | 2.59 | 5.3e-4 / 5.3e-4 | 5.4e-4 / 5.4e-4 |
| jet 100 m/s | 2.18 | 2.48 | 2.1e-5 / 2.1e-5 | 7.8e-5 / 1.9e-6 |
| straight over both poles 60 m/s | 2.23 | | 5.7e-5 / 5.7e-5 | 1.2e-4 / 7.4e-5 |
| vertical noise +-1.5 levels per point | 2.25 | | 1.0e-3 / 1.0e-3 | 1.0e-3 / 1.0e-3 |
| all + horizontal noise (277 m/s) | 3.14 | 4.68 | 1.0e-3 / 1.0e-3 | 1.0e-3 / 1.0e-3 |
| random anywhere in the window | 3.07 | | | |
[M wind1]. Worst / typical = 1.4 (1.8 with limiter). Max difference pallas-gather away from the poles 9.4e-6. Polar rows: thinning is visible only where gather is nearly exact (no wind at the pole: gather just copies the field, thinned rows still interpolate, 7.8e-5 rms per step, max 1e-3), below the 5e-4 of a typical step.

## Second kernel design and the bound (coordinator item 2)
- **Compact ring** (each source row stored once, lanes rotated at every load, ~10x less VMEM; the current design stores rotated copies) [M cmp1], one 5-channel transport TL127, forward / value+gradient ms: w2 extended 3.34 / 11.68, compact **8.19 / 20.67** (slower); with limiter 4.06 / 18.39 vs 8.37 / 37.20; w6 compact 8.41 / 20.05, extended 9.17 forward (pl-bat1) and its **adjoint does not compile** (VMEM OOM, one channel needs two 10.5 MB rings). TL63 not measured (job hit its limit). So: compact only when the extended ring of one channel does not fit.
- **Vector unit rates [M vpu1]**: independent multiply-adds in registers peak at 3.2 ops/ns; the row loop of the kernel (5 channels x 6 columns: 31 loads, 35 mul, 30 add) takes 21.4 ns = 3.0 arithmetic ops/ns, i.e. at the arithmetic peak; with 1 channel only 0.9. A lane rotation by a traced amount costs ~20 ns (86 ns for 4 with 4 adds), a sublane roll ~2 ns; an iteration costs >= 7.3 ns.
- **Reach [C reach.py]**: registers of 1024 queries: 1024 of them at TL127 L32; mean loops lon 5.5 x lat 4.7 x level 7.0 = 180 cells, against 64 for one query.
- Window 6 [M wind2], ms, 3 channels (+limiter): typical 4.97 (5.34), jet 4.82, all combined 7.28 (9.11), random anywhere in the window 39.1 (not a realistic flow). Errors as at window 2.
- Final numbers of the adjoint version [M gr4], full step w2 L32, forward / value+gradient ms: TL127 cubic 9.78 / **24.94**, linear 9.11 / **22.64** (0.68 GiB temp); TL63 cubic 2.36 / **6.37**. Per simulated 30 min, Eulerian value+gradient: TL127 61.4 (5 min) or 30.7 (10 min); TL63 5.85 (10 min), so SL training at TL63 is slightly slower than Eulerian at 10 min.
- [C AOT] adjoint of a sharded 5-channel transport compiles for v5e:2x2 (y4): 9 kernels (3 layouts x 3 calls), 4 ppermutes, 26 MiB temp.
- **How far from the bound** (one 5-channel transport, TL127 L32, w2, 3.33 ms [M gr3]) [C from the rates above]: HBM traffic 65 MB (thinned source rows 31, queries 13, results 21) = 0.08 ms at 819 GB/s. Arithmetic for the cells this design visits (1024 registers x 33 row loops x 65 operations at 3.2/ns) = 0.69 ms; if every register only needed 4x4x4 cells, 0.23 ms. So the transport is ~5x above the arithmetic floor of the design and HBM is irrelevant. Where the rest goes [M profile pl-bat1]: ~1.9 ms outside the kernel (reordering thinned rows' queries, lifting, copies), ~0.6 ms computing stencils in the kernel, and the row loop itself is at the arithmetic peak. So a better inner loop can gain little; less preparation can.
- [M gr3] unit tests of the adjoint version 20/20 + 17 subtests on the chip; w6 transport forward 9.23, value+gradient 20.94 (compact ring in the adjoint).
- **Deep grids run out of VMEM** at dfdf8da: L137 at TL127 and TL255 (forward) fail to compile (vertical constants table 61 columns x M=18 registers = 4.5 MB, plus the ring). Dead end [M it4c]: packing the table's columns into lanes (broadcast from a lane) slows every case: transport 3.33 -> 3.56, step 9.78 -> 10.38, w6 9.23 -> 11.53 ms, and L137 still did not fit. Not committed.

## Deep grids, SETTLS, TL255 and the memory planner (item 4)

[M] on the chip, w2 cubic, one step; Eulerian per step of its own (shorter) time step:

| grid, levels | pallas RK2 | pallas SETTLS | matmul RK2 | Eulerian | job |
|---|---|---|---|---|---|
| TL127 L32 | 9.64 | 6.27 | - (SETTLS 16.95) | 4.34-4.52 | it4a, fin2 |
| TL127 L137 | 64.6 | 42.0 | 169.9 | 30.3 | it4d, it4a |
| TL255 L32 | 53.5 | 36.1 | 262.2 | 32.3 | it4b, it4e |
| TL255 L137 | 302.2 | - | - | 136.7 | it4e, it4b |

- TL127 L137 value+gradient 175.4 ms, 2.9 GiB temp (it4f). Compile times are long: 111 s (TL127 L137 step), 217 s (TL255 L137), 357 s (gradient, TL127 L137).
- Deep grids are done in slabs of at most 56 levels with `level_shift + 2` halo levels, in one kernel call per slab. L32 is unchanged.
- Planning: `_slab_levels` tries slabs of 56, 40, 32, 24, 16 levels; the ring is extended if one channel fits, else compact; if nothing fits, matmul with a warning. The estimate covers the compiler's stack: bound fitted to the smallest `xla_tpu_scoped_vmem_limit_kib` for which 24 kernels compile (AOT for v5e, O/pallas/minmem.py, calib.py); it is 0-7% above the need. The previous estimate was up to 780 registers too low.
- User option, untested on the chip: a larger `xla_tpu_scoped_vmem_limit_kib` helps the compiler, but the planner does not read it (`_SCRATCH_BYTES` = 16 MiB).
- Falls back to matmul: vertical windows from about 16-20 cells on deep grids; TL255 L32 with lat window >= 16 and vertical >= 12.

## SETTLS accuracy (settls1-3) [M]

**Superseded 25 Dec.** An earlier version of this section blamed a 0.1 hPa model top and called a 10 hPa top stable. The units were wrong (`p_top` is in hPa): the failing runs had a 10 hPa top, and the 'stable' ones an atmosphere about 11 hPa deep.
Original finding, still valid: with a 10 hPa top SETTLS becomes NaN within the first day at 15, 20 and 30 min steps, with matmul and with pallas; RK2 is stable at 30.
Causes, both fixed in neuralgcm/dinosaur#161: (1) on hybrid levels the implicit terms left out how the geopotential of the reference temperature depends on surface pressure; (2) SETTLS has no stability margin if the implicit terms are too weak, hence `implicit_factor=1.25`.
After the fixes [M, T4, method 'gather', TL127 L32, 30 min, 9 days], ps rms against a 5-min SL run: SETTLS 0.38 hPa, RK2 0.69; T 0.14 / 0.27 K; tracer 0.0073 / 0.0114. Factor 1: 82 hPa; 1.5: 0.44; 2: 0.56. An isothermal 350 K reference is stable with a factor of 1 (0.27 hPa). 60 days of Held-Suarez over a mountain at TL63: climate as the Eulerian model.
RK2 at 30 min, default top, day 9: ps rms 1.27 hPa against SL at 5 min, 0.78 against Eulerian; those two references differ by 1.1.

## Query reordering (item 5) [M ord1, ord2]

TL127 L32 w2 cubic; all variants bit-identical on CPU.

| variant | transport fwd / grad | step fwd | step grad |
|---|---|---|---|
| base | 3.32 / 11.66 | 9.64 | 25.21 |
| one: reorder and lift the queries in one transpose | 3.34 / 11.52 | **8.99** | 24.87 |
| mm: reorder queries and results by an exact permutation matmul | 2.40 / 9.50 | 9.37 | - |
| one-mm: queries as 'one', results as 'mm' | 2.44 / 9.38 | not measured (job limit) | - |
| one-out: results in one transpose too | 3.39 / 10.46 | 9.62 | - |
| mm-out | 3.32 / 10.54 | 9.95 | - |

'one' is in claude/sl-pallas-clean only. The lone transport and the step rank the variants differently since XLA fuses and lays out the neighbours differently: judge by the step. Open: 'one-mm' in a step (a matmul spreads a NaN along its row of longitudes).
(In ord1 the row 'V none' is really 'one': its name contains 'one'.)

## Design note: longitude halo for x sharding (not implemented)

Now: every x shard all-gathers sources and queries along x, interpolates all longitudes and keeps its part. Correct, but no speed-up along x, and it gathers N/x_shards longitudes from every shard.
- Unthinned rows: a shard with n = N / x_shards longitudes needs `lon_shift + 3` halo columns per side (8 + 3 at w2), by two ppermutes on the ring of x shards. The kernel is periodic in the longitudes of a row; the extended row has n + 2h of them. Treat the extended row as if periodic: queries in the halo columns are dummies (copies of the edge query), so nothing real reads across the false seam. Needs `_Lift` for n + 2h longitudes, rounded up to a multiple of p, and `_lon_displacement` relative to the shard's first longitude (a traced offset).
- Thinned rows: a row keeps every q-th longitude and the kernel sees q repeats. The halo would be q * (lon_shift + 3) original longitudes: near the poles that is the whole circle. So keep the all-gather for polar segments (TL127 w2: the thinned rows are a minority) and use the halo in the middle segment only. That means two kernel calls per shard, or y shards that are polar gather and others not (as `lax.switch` over segments does now).
- Pole halo: rows beyond a pole are shifted by N/2 longitudes, i.e. come from the opposite x shard. Only the polar segments read them, which gather anyway.
- Cost [C]: at TL127 with x2, n = 128 and halo 22 is 17% extra longitudes; at x4, 34%. TL255: 9% and 17%.
- Order of preference on real meshes: y, then z, then x. x sharding also shares the transform's work, so meshes are chosen for the whole model.

## Clean branch claude/sl-pallas-clean

One commit on origin/main (1dd01b8). Tests: CPU 223 passed (pallas, sharding, lagrange_interpolation, semi_lagrangian, matmul, x64); chip 24/24 kernel tests (clean1) and 129/129 lagrange_interpolation + semi_lagrangian (clean2). Timings [M clean1]: TL127 L32 9.00 / SETTLS 5.75 / gradient 24.9 ms; TL63 2.38.
Memory estimate: besides the 24 bisected kernels, every kernel of 16 planned configurations compiled for v5e (sweep2-4), up to windows of 12 at TL255 L137. The rest of the sweep was cut short by this machine's memory.

### 'one-mm' in a full step (mm1, mm2) [M]: dropped

Queries in one transpose and results by the permutation matmul, TL127 L32 w2: values and gradients of a transport are bit-identical on the chip too. Step forward 9.00 against 8.98-9.00 ms, gradient 24.59 against 24.78 ms: below the 0.3 ms that would justify it. The gain of the lone transport (3.34 -> 2.44) does not carry over to the step.

### Clean branch, second round

- Off TPU, method='pallas' falls back to 'matmul' with a warning; tests turn the interpreter on (`_INTERPRET`).
- The Pallas interpreter hangs in tracing on JAX 0.6.2 (Python 3.10); 0.7.2, 0.8.3, 0.9.2 and 0.10.2 run the same three tests in 29-39 s. The interpreter tests are skipped below 0.7.
- Test time alone on a CPU with 4 cores: kernel file 794 -> 128-139 s, sharding file 890 -> 98-104 s. It is all compile time (a run takes 0.1 s), so what counts is the number of distinct kernels; `jax_disable_most_optimizations` saves only 10-30%. Skipped on Python 3.10: 3 s and 2 s.
- 11 bugs planted in the kernel, the slabs, the halos and the adjoint were all caught by the smaller suite (O/pallas/mutate.py).
- Chip: 21 passed, 1 skipped (a test of other platforms); step 8.98 ms (clean3). The committed tree 4cf40ce: clean4.

## SparseCore measured on v6e (25 Dec, one chip, JAX 0.11.2, libtpu as on Colab; jobs v6-*; scripts in O/sc/)

TL127 L32, float32, cubic, 'usual flow' of pallas/flow.py (jet 60 m/s, 30 min). Median of 9 blocked calls (7 for the steps), compile excluded; spread <2% unless said. All [M] except where marked.

**Baseline, clean branch 4cf40ce** (v5e in brackets): transport 5 ch w2 2.48 ms forward, 9.29 forward+gradient [3.33, 11.5]; w6 7.61 / 17.1 [9.24, 20.9]; 4 ch w2 2.14 / 9.91, w6 6.03 / 17.3; 8 ch w2 4.37 / 17.4. matmul 4 ch w2 4.50 / 21.5. Step cubic w2 1 tracer 6.95 [8.98], with gradient 19.2 in one run whose forward read 7.26 [24.8]; Eulerian 3.17 [4.4], gradient 7.04 [10.24].
**Kernel tests on v6e**: as committed 16 passed, 5 failed, 1 skipped. All 5 are test_values_and_gradients, and all fail while compiling the *reference* (jvp of method='gather'): XLA moves its gather to the SparseCore and dies ("RET_CHECK failure (platforms/xla/sparse_core/lowering_emitter.cc:5506) buffer_found Could not find buffer for index {} of %param = f32[2560,2]"). With only the reference evaluated on the host CPU (O/sc/tree, not committed): 21 passed, 1 skipped. The kernel is fine.

**Table**: 128 floats (512 B) per cell = 2 levels x 4 latitudes x 4 longitudes x 4 channels (or 2x2x4x8): 32 (16) copies, 0.55 GB, 2 rows per point (4 for 8 ch). Half the table of the 64-copy layout above for the same lookups.

| piece, 4 channels | ms |
|---|---|
| jnp.take(mode='clip'), 2.1M rows, forced onto the TensorCore (xla_tpu_offload_gather_to_sparsecore=False) | 24.3 |
| same with default flags: XLA itself runs it on the SparseCore | 1.88 |
| same, default mode='fill' (one more pass for NaNs) | 3.4-3.7 |
| Pallas SparseCore gather as in the JAX docs, written back to HBM | 2.39-2.41 (random row order: the same) |
| Pallas gather into subcore memory only | 1.37-1.40 |
| Pallas gather + weighting in the subcores, 4 values per point out | 2.87 (8 windows of 16 points) |
| building the table (concatenation in XLA) | 2.3 (two-step 3.3, one-hot convolution 5.1) |
| cells and weights | 1.02 |

| whole transport, any displacement | ms | kernel w2 | kernel w6 |
|---|---|---|---|
| Pallas SparseCore, 4 ch, jet 60 | 5.03 | 2.12 | 6.00 |
| same, jet 180 (w2 clamps there) | 5.03 | 2.48 | 8.90 |
| same, 8 ch, jet 60 | 8.15 | 4.35 | 12.1 |
| jnp.take + weighting on the TensorCore, 4 ch | 12.7 (einsum 18.2) | | |
| method='gather' (existing) | 34.7 | | |

Values: gathers bit-identical to jnp.take; transports match the unwindowed method='gather' to 3.4e-5 on fields of 76 (rms 3.6e-6).

**Reverse mode**
- Pallas scatter-add into HBM does not compile: "'sc_tpu.enqueue_indirect_transfer' op Scatter with add is only supported into spmem or tile_spmem" (same AOT and on the chip). Into the core's shared memory (1024 rows) it works, 1.28 ms for 2.1M rows, values checked; with vector scatter-adds into a subcore's own memory 11.0 ms, checked. The table (1.08M rows) fits in neither.
- XLA does have a SparseCore scatter-add into HBM, off by default because the order of additions is not deterministic. It needs BOTH xla_tpu_sc_scatter_offload_non_deterministic_reduction_order and xla_tpu_enable_offloading_scatter_to_sparsecore (found in libtpu's strings, undocumented): 13.6 ms against 21.6 ms by default for 2.1M rows into the table; differences 5e-7.
- Overwriting scatter in Pallas: 1.90 ms.
- Forward+gradient of the jnp.take transport: 73.2 ms with those flags, 88.7 without; kernel 9.91 at w2, 17.3 at w6. method='gather': 877. Gradients agree with method='gather' (field: 3e-3 of 96), except d/d sin_lat, max difference 2.1e3 of 3.1e4, rms 8: probably my plain arcsin next to the poles, not looked into.

**Conclusion**: not worth it at w2 (2.4x slower forward, no usable gradient). It wins only over windows of about 5 and more [interpolated between w2 and w6], forward only. Best case if the table were written at HBM speed (0.35 ms) and everything else stayed: ~4 ms [estimate], still behind w2. Not tried: a Pallas kernel for the table, 7x, bf16.

## Other kernels: Eulerian step on TPU, SL on GPU (25 Dec; scripts in O/ex, jobs g1-g9)

Versions: T4 = JAX 0.11.1; TPU compile-only estimates [E] and the morning's v5e profile [M] = JAX 0.11.2, libtpu 0.0.50. No TPU was available for this part: nothing below about TPU variants is measured.

**SL on GPU (T4), TL127 L32, cubic, RK2, 1 tracer [M]**, medians of 9, old and new code alternating (g7):
| | main | branch claude/pallas-explore |
|---|---|---|
| step, forward | 41.4, 41.8 ms | 35.3, 34.8 |
| step, value+gradient | 230.5, 230.2 | 131.2, 133.5 |
| step, temporary memory forward / gradient | 238 / 4686 MiB | 235 / 1321 |
| step, compile time forward / gradient | 22, 20 / 42, 42 s | 31, 32 / 52, 52 |
| one transport, 5 channels, forward / value+gradient | 12.1 / 103 | 8.5 / 54.6 |
| Eulerian step, forward / value+gradient (same card) | 35.5 / 68.7 | |
Change: no scan over the levels, unrolled binary search, hand-written adjoint with one scatter per level (no limiter, no trilinear output, not on TPU). Other adjoints, one transport value+grad / compile / memory: one scatter of 64 points 51.7-56.0 ms / 13-14 s / 360-865 MiB; block gather + autodiff 53.0 / 3.9 s / 749 MiB but forward 18.6 ms (step 54 / 160 ms).
Accuracy, transport alone against float64 (CPU, TL63 L16): identical for old and new to the digits given: value 2.7e-7, d/dfield 5.0e-6, d/dlon 2.3e-6, d/dsinlat 6.2e-5, d/dsigma 7.5e-7 (rms). The 5e-3 difference in divergence between variants on the T4 was rounding: float32 main is itself 2.6e-2 from float64 after one step, new code the same; new differs from main by 3e-4 to 8e-4 there.
Profile of main (g4): forward 34.9 ms busy: transport 16.6 (48%), spherical transforms 8.2 (24%), explicit 2.2, copies 2.4; value+gradient 229: transport 150 (66%), unattributed 29, transforms 19.
T4 clocks: the card is held at its power limit (throttle reason 0x4), 585-900 MHz under load. Same script and tree as optgpu/n1: Eulerian 34.3 ms here, 26.35 there; RK2 39.6 / 38.1. The Eulerian/SL ratio on a T4 therefore depends on the card.
Pallas: Triton backend refuses the T4 ("only enabled for Ampere GPUs"), Mosaic GPU too. L4: 503, later "precondition failed"; A100: 503.

**Float32 gradients depend on the JAX version (cause found).** With JAX 0.11.1 (T4) and 0.11.2 (CPU), float32 gradients of a step in the default units are wrong (relative errors up to 1e2, Eulerian and SL, main too); with JAX 0.12.2 (CPU) they are <=5e-4. Cause: up to 0.11.2 the derivative of x/y is -x*y**-2. In DEFAULT_SCALE and NEURALGCM_V1_SCALE 1000 hPa is 3e19, so y**-2 = 1e-39 underflows to 0 in float32 and the derivative with respect to pressure is lost. JAX 0.12.2 computes -(x/y)/y. This is not specific to 0.11: the coordinator found the old rule in every release checked from 0.4.30 to 0.12.0.1; it is fixed in 0.12.1 (jax-ml/jax#37909). `a*p**-1` and `a*jnp.reciprocal(p)` still underflow on 0.12.2. ATMOSPHERIC_SCALE (1000 hPa = 5.8) is fine on 0.11.2: <=4e-4. Scripts scratchpad/tt/ga/{bis,bis2,dv}.py, scratchpad/gradacc/h.py; T4 job h8.

**Eulerian step on TPU v5e, TL127 L32 [E]** (ms, XLA's estimate; default step 4.53 estimated, 4.31 measured): forward real 4.53, fast 3.96, fast+merged kinetic/geopotential 3.78, fast 3-pass 2.74, 3-pass+merged 2.61; value+gradient 12.26 / 11.09 / 10.77 / 3-pass 8.67.
Slower than fast by estimate: radix-2 5.24, fold 4.29, radix-2+fold 5.57, all fields concatenated 5.27.
Pallas transform kernels (ex/sht.py): several fields as separate arguments, radix-2 Fourier, one Legendre product per m for all fields, triangle padding avoided, 6-pass; `inverse` is the transpose of `forward`. Compile for v5e; values never checked, never run. Estimated cost of the rest of the step around ideal zero-cost kernels, by modal layout: K,m,l 4.54; l,K,m 2.81; K,l,m 3.17; m,K,l 4.23. Against 3.78 for the best plain-JAX step, that leaves 0.97 ms for 45 transforms = 21 us each, and 10 us each if 0.5 ms is to be saved; the matmuls alone need ~16 us at peak [C]. The estimates of the rest may be pessimistic about HBM traffic.
Ready for a chip: ex/k1.json (parts for shtchip.py, tchip.py, errstep.py, prof.py).

## GPU gather with the limiter (25 Dec, branch claude/pallas-explore dfdf63e; jobs h1-h10, scripts O/ex/{lb2,stepb,split,lchk,gd}.py)

Replaces b87838f above (custom_vjp, unlimited only). T4, JAX 0.11.1, TL127 L32, cubic, RK2, 5 tracers; main and branch compiled first, then timed in turn in one process [M]:
| case | main step / value+grad ms | branch | temp memory grad, MiB | compile step / grad, s |
|---|---|---|---|---|
| monotone_tracers | 50.9 / 352.8 | 45.9 / 162.8 | 7621 -> 1398 | 23.9, 47.9 -> 24.4, 43.4 |
| unlimited | 48.7 / 318.2 | 45.4 / 163.3 | 6221 -> 1378 | 19.4, 42.3 -> 23.7, 41.3 |
| monotone_tracers + monotone_dynamics | 61.6 / 426.8 | 56.3 / 206.6 | 10498 -> 2669 | 21.3, 53.1 -> 26.5, 47.6 |
One transport of 9 channels, forward / value+grad ms: limiter on 5 channels 14.4 / 212 -> 13.3 / 64.5; none 11.1 / 176 -> 10.3 / 55.4; all 13.2 / 236 -> 12.4 / 66.7.
Split of b87838f's compile time (5 channels, forward / grad; main 1.4-1.9 / 3.6-4.0 s): unrolled search alone 2.5 / 6.4 s and 10.2 / 102.5 ms; no scan alone 2.2 / 11.5 s and 10.2 / 98.5 ms; both 3.6 / 12.0 s and 8.3 / 96 ms.
Linear part of the JVP, value+grad with limiter: scan over levels 64 ms; unrolled levels 76; weights one direction at a time 81; one gather of 4-level windows 98 (3.0 GB).
Search: comparing with all nodes compiles as fast as main but 136 latitudes cost 1.2 ms per transport on the T4 and 157 ms on CPU (binary search 16, unrolled 5).
Accuracy, TL63 L16, CPU, JAX 0.12.2: values, vjp and jvp have the errors of main against float64 (7 combinations of limiter, reference shift, trilinear, linear orders; limiter active on up to 32% of the values). Whole step with monotone_dynamics: float64 branch = float64 main to 1e-14 once ties are broken; with ties (zonally uniform fields) autodiff averages the tied corners and the branch takes the first.
TPU: compiles for v5e, not run; estimate for method='gather', TL63 9 channels, value+grad 160 -> 92 ms [E].
Pitfall: a custom_jvp rule must not close over traced arrays (level nodes, clamp bounds): fails under scan, jit of grad.
T4 test suites (semi_lagrangian, lagrange_interpolation, primitive_equations -k SemiLagrangian): 8 failures, the same 8 on main: 4 bf16 dot on GPU not supported (backend='tpu' cases), 1 TPU memory bound, 3 tolerance checks in primitive_equations.
Profile of value+grad after the change (monotone_tracers, 5 tracers, 174 ms, job h13, command buffers off so that ops are visible): transport 105 ms, spherical transforms 29, wind gather at midpoints 10, explicit terms 9, other transport 7.

### Batching the GPU gather (25 Dec, claude/pallas-explore b2193ce; jobs i1-i10; scripts O/ex/{vb,vb2,vp,veq}.py)

T4, JAX 0.11.1, monotone_tracers, 5 tracers. Under vmap the custom JVP keeps its program: one scatter per level with the member as an extra index component, the same 3 loops, no sort; with shared departure points the indices are computed once. No batching rule needed.
Per member, 4 members, full RK2 step [M]: TL127 branch: forward 43.1 (1 member) / 43.9 (vmap); value+grad 158 / vmap(grad) 161 / grad(vmap) 162 ms; 1.36-1.39 GB. TL63 value+grad: branch 36.0 / 36.3 / 36.7 ms, main 83.8 / 83.4 / 83.8 ms; lax.map branch 37.0 and grad(lax.map) 46.0 ms, main 89.8 and 143.7.
Pitfall when timing: the T4 is power capped, so a short call runs at a higher clock than a 4 times longer one. Compare 4 single calls in a row with one batched call: TL63 step forward 9.00 / 9.06 ms, TL127 transport forward 13.8 / 12.9.
JAX's searchsorted(method='scan_unrolled') looks up the same middle node for all queries; XLA constant-folds that gather for seconds (batched TL127 transport compiled in 5.4 s, main 1.7). An own unrolled search whose first index is a scalar: 1.8 s, same speed on T4, 2x faster on CPU.
Batched = member by member gradients to 2e-3 with JAX 0.12.2; with 0.11 the surface pressure gradient differs by O(10) between vmap and lax.map (the division problem above).
Final before/after with that search (job i10, TL127 step, one member): monotone_tracers step 49.0 -> 43.8 ms (compile 23.2 -> 20.5 s), value+grad 351 -> 158 ms (45.7 -> 42.7 s); unlimited 45.5 -> 41.5 (20.8 -> 22.0 s), 315 -> 153 (42.6 -> 40.3 s). The forward compile excess in the table above is gone.

## Derivatives, batches and 2-D interpolation with the Pallas kernel (Dec 25)

- The kernels (interpolation, tangent, adjoint) are a JAX primitive with rules for JVPs, transposes and vmap. Higher derivatives are sums of calls with derivatives of the weights. All first and second derivatives (forward over forward, forward over reverse, reverse over forward, reverse over reverse) match gathers on CPU with JAX 0.12.2.
- v5e compile (JAX 0.11.2, TL127 L32, 5 channels): the JVP needs 135 MiB; with gathers it needed 3949 MiB.
- `jnp.pad(mode='edge')` by zero elements is not free: its transpose cost about 0.8 Mcycles of the 3-D gradient's reshuffling (6.4 -> 5.6) and most of the 2-D gradient's.
- 2-D, one field, TL127, v5e (JAX 0.11.2): 0.115 ms (matmul 0.175), value+gradient 0.23 (0.235). 32 levels: 1.35 (5.44), 3.2 (37.7).
- Slicing each latitude band separately costs 0.4 Mcycles for one 2-D field; one row gather per array costs 0.09.

## Smooth limiters (1-D prototype, Dec 25)

- `linear + d / (1 + (d / gap)^p)^(1/p)`, with d = cubic - linear and gap the distance from the linear value to the bound, never leaves the bounds and is smooth in d. With p = 8, 500 steps of a Gaussian have 2.5% more error than with the hard limiter; p = 2 has 37% more.
- Learning winds through limited rollouts from 64 random initial fields: after 10 steps all variants recover the winds (63-64 of 64), after 60 steps 24-26 of 64, whatever the limiter. No benefit over the hard limiter there.

## 26 December: scheme study

- **Scheme**: SETTLS, 30 min steps at TL126 (15 min at TL254), 3-D interpolation, cubic vertical. 60 min steps are unstable in long runs.
- **SETTLS from ERA5 needs PR 161**: without it NaN after 12 steps (TL63, T_ref 250 K) or 19 (300 K); with it finite, T_ref 250 to 350 K, TL63 48 steps and TL126 24 h. With `implicit_factor=1` and 250 K at TL126, ps error is 70 hPa after 24 h.
- **RK2**: the predictor took the explicit forcing from the departure point only. Averaging over both ends cuts the time-stepping error 6 times (TL63, 12 h, dt 15/30/60: .887/2.157/4.37 to .142/.327/.750 m/s; SETTLS .147/.363/1.248). Branch `claude/sl-rk2-predictor`.
- **Transposed transforms**: `FastSphericalHarmonics(transpose_levels=True)`, branch `claude/transposed-transforms`. 8 x v5e, y split, compiler estimate without kernels or communication waits: TL126 SETTLS 2.96 to 1.01 ms, TL254 10.65 to 6.35. Not efficient if both x and y are split.
- **0.7 degrees on a T4 (13 GB host)**: compile only with `basis_as_jax_arrays=True`. Per step fwd/grad: Eulerian Q254 522/1122 ms, SETTLS TL254 linear 111/578, cubic 162/out of memory.
- **Vertical finite elements, layer-wise remap, quasi-cubic, reduced grids**: no gain that pays at 32 levels. Prototype and benchmark scripts are in `schemes/`; they run on PRs 161 and 163 merged.
- **Mass**: SL gains 3 to 6 % of mass per year in Held-Suarez runs without a fixer.
- **Held-Suarez over a mountain, 800 days, against Eulerian Q126 (8 min)**, T rms K / u rms m/s / eddy energy (84 in the reference): TL126 SETTLS 30 min linear vertical 5.0/2.4/51, cubic 0.6/2.1/76, cubic without mass fixer 2.7/1.5/81; TL63 linear 4.5/4.7/42, cubic 1.1/1.9/54; Eulerian Q62 0.3/0.9/78. Another random start: 0.2 K, 0.4 m/s.

## 26 December, evening: RK2 (30 min) against SIL3 (6 min), both T126 on 384 x 192, 32 levels

RK2 is the corrected scheme of PR 161 (`d9e648f`). Without it, RK2 at 30 min has 24 h wind errors of 5.7 m/s near steep terrain: never test a branch without it (`claude/sl-physical-limits` lacks it).

- **Speed on v5e**, ms per 30 min simulated, forward / with gradient: `tensorfloat32` SIL3 29.8 / 86.1, RK2 28.5 / 79.2, RK2 after `0e8c0ea` (no integer division in the kernel) 25.4 / 71.8. Default precision, before `0e8c0ea`: SIL3 41.5 / 105.6, RK2 29.9 / 81.1. 256 x 128, `tensorfloat32`: SIL3 16.0, RK2 9.0. The earlier factor of 6.4 compared SETTLS on 256 x 128 with SIL3 on 379 x 190 at default precision.
- **Remaining polar cost**: capping longitude displacements at 12 / 5 / 2 cells took 26.2 / 23.5 / 20.1 ms before `0e8c0ea` (28.5 without a cap). Latitude limit 1 instead of 3 rows: -0.4 ms.
- **24 h against ERA5**, wind m/s / T K / ps hPa, dates a; b (T4, default precision). Surface pressure adjusted to the orography of the model: SIL3 4.24/1.31/2.71; 4.77/1.51/3.56, RK2 4.27/1.30/2.54; 4.77/1.50/3.40. Raw surface pressure: SIL3 4.30/1.33/4.13; 4.80/1.53/4.88, RK2 5.72/1.51/2.75; 6.26/1.72/3.81. RK2 at 15 min from raw: 4.10/1.27/2.58 (a). NeuralGCM's encoder adjusts the pressure, the ERA5 notebooks do not.
- **24 h against SIL3 at T254**, dates a; b, starts with T126 detail: SIL3 1.52; 1.74 m/s, RK2 2.35; 2.52, off-centering 0.05 2.16; 2.33, 0.1 2.07; 2.25 (but worse ps), 15 min 1.64; 1.94.
- **`tensorfloat32`**, same test from T84 starts, date a: SIL3 1.213 to 1.230 m/s, .33 to .40 hPa; RK2 1.506 to 1.513 m/s, .56 to .59 hPa.
- **Vertical limit**: 2 levels per step changes no error on either date (at most 4e-7 of points clamped, every 3 h), 1 level clamps up to 3e-5 with almost no effect. Limits 3, 6 to 2, 2 save 1.5% of the time on one chip. 800 days of Held-Suarez over a mountain are bit-identical with limits 3, 6 and 2, 2.
- **Digital filter (6 h)**, 256 x 128, RK2, date a: mean |dps/dt| at 2 h from raw 35 to 1.6 hPa / 3 h, adjusted 3.8 to 1.3; largest vertical displacement 12 to 1 levels, and 2 to 1. It barely changes 24 h errors and does not help RK2 from raw pressure.
- **Remat**: v5e, no variant is faster. T4 (default precision) RK2 with each vertical level of the gather rematerialized: gradient 363 to 345 ms, 256 x 128 155 to 147 ms (alternating in one job, repeats within 1%), same memory.
- **Octahedral transforms**, T126 on v5e, us per field of 32 levels and round trip, `tensorfloat32`: full quadratic 85, octahedral quadratic 107 with 54% of the points.
- **Transposed transforms** use the `tensorfloat32` matmuls (test in `0d3d866`). Not yet run on 8 chips.
- **Drift with `tensorfloat32`** (Held-Suarez, T126, 120 days, no fixer; moisture and mass % per year, global mean T error in the upper levels against SIL3): SIL3 0.00/0.00; RK2 default precision +1.2/+3.7, -0.1 to -0.3 K; RK2 `tensorfloat32` -19/+3.1, +1.1 K. Transforming only the changes by transport (PR 161): +0.5/+3.3, -0.1 K, 2% more time (26.0 ms), 9% more gradient memory, same 24 h accuracy. Moisture stored on the grid (`nodal_tracers`) instead: +0.5/+3.4, but still +1.0 K. Rates from 100 days are uncertain by about 1% per year.
- **Vertical limits from raw ERA5, 6 h** (date a): 2 levels clamps 2e-5 of points, errors within 0.3%; 1 level 2e-4, T 3% and ps 4% worse.
- **ERA5 notebooks** (PR 161): surface pressure adjusted to the orography of the model; at T42 mean |dps/dt| over 6 h falls from about 90 to 12 hPa / 3 h.
- **64 levels**, ms per 30 min simulated on v5e, forward / with gradient: SIL3 75.6 / 211.8, RK2 with vertical limit 2 64.9 / 200.9, 5 63.5 / 194.7, 13 99.5 / 331.5.
- **Slow compilation of gradients**: the kernels unrolled their loop over registers (8 levels x 128 longitudes), so their code grew with the number of levels. With `lax.fori_loop` instead (PR 163), RK2 at 32 levels compiles in 22 s forward and 61 s with gradient (before 54 and 173), at 64 levels 22 and 43 s (67 and 207). Time per 30 min: 32 levels 26.0 / 72.7 ms (25.3 / 71.4), 64 levels 65.2 / 198.2 (63.5 / 194.7). Unrolling only the longitudes: 28 and 83 s, 25.45 / 71.7 ms.

## Model parallelism, T126 on 384 x 192, 32 levels, `tensorfloat32`

Compiled ahead of time for 4 x v5e; not measured on chips yet. `est` is the compiler's estimate of one step without the Pallas kernels and without waiting for communication. On one chip it is far above the measured time (SIL3: 10.4 against 6.0 ms), so only compare estimates. MiB: output of all collectives per step and chip (a gather that XLA spreads over several fusions, all with the same `chain_id`, counts once; loops count by their trips: `scripts/traffic.py`).

| scheme, step | mesh | variant | est, ms | MiB |
|---|---|---|---|---|
| RK2, 30 min | 1 chip | | 13.1 | 0 |
| | y4 | ring transforms (main) | 4.45 | 102 |
| | y4 | transposed transforms | 4.01 | 115 |
| | y8 | ring transforms (main) | 5.61 | 118 |
| | y8 | transposed transforms | 2.30 | 63 |
| | z4 | latitude layout | 3.64 | 147 |
| | z4 | latitude layout, fewer gathers | 3.73 | 133 |
| | x4 | latitude layout, transposed transforms | 5.85 | 202 |
| | z2 x2 | PR 163 as it is | 16.37 | 217 |
| | z2 x2 | latitude layout | 6.26 | 251 |
| | z2 x2 | latitude layout, transposed transforms | 7.13 | 315 |
| SIL3, 6 min | 1 chip | | 10.4 | 0 |
| | y4 | ring transforms (main) | 6.31 | 219 |
| | y4 | transposed transforms | 4.70 | 238 |
| | z2 x2 | ring transforms (main) | 3.32 | 131 |

- **Latitude layout**: `all_to_all` moves fields and departure points from blocks in z and x to bands of latitude over all chips; the kernel then sees whole longitudes and levels and exchanges only latitude halos. The values are moved back afterwards. Same answers as one device on fake CPU devices, gradients too.
- **PR 163 with split levels** interpolates the vertical velocity at the midpoint with 'matmul': its 33 levels are not divisible among chips, so everything is gathered. This is most of the 16.37 ms. The latitude layout does not move less data than PR 163, it computes less.
- **Implicit solve with split levels**: gathering temperature and divergence once before the products, and sending the last boundary of the vertical velocity on its own, saves 15 of 147 MiB on z4.
- The devices of the two meshes must have the same order in JAX, so the latitude layout as prototyped needs a mesh with axes ('y', 'z', 'x').
- **y4 with gradient** (estimate): ring transforms 8.75 ms and 213 MiB, transposed 8.25 ms and 242 MiB. y2 forward, ring: 6.42 ms and 71 MiB.

- **Before the 8-chip job**: all its gradient layouts compile for v5e with JAX 0.11.2 (loop of 8 steps, T126, 32 levels). The SIL3 gradients also run at T21 on 8 fake CPU devices with JAX 0.10.2, with the same surface pressure as one device.
- **Compiler crash on CPU**: JAX 0.11.2 crashes (segmentation fault in `backend_compile_and_load`) on the gradient of ring transforms if x or y is split in exactly two, also on main and for one round trip of the transforms (`scripts/ring_gradient_crash.py`). JAX 0.10.2 is fine, and so is compiling for v5e. With two devices the loops in `_allgather_matmul_twoway` and `_matmul_reducescatter_twoway` run zero times; skipping them (`if axis_size > 2:`) avoids the crash. Not reproduced in pure JAX yet.

## 64 levels, stability

Held-Suarez, 60 days, T126, `tensorfloat32`, no fixer: SIL3 and RK2 with vertical limits 5 and 2 are finite; against SIL3 the RK2 runs differ by 0.46 and 0.35 m/s, 0.25 and 0.27 K (rms); mass +0.01 and +0.05 % per year.

## Compiling the Pallas kernels faster (27 December, one v5e chip)

RK2 (30 min), T126 on 384 x 192, 32 levels, vertical limit 2, `tensorfloat32`.
Compile times are of the gradient and include lowering.

| loops over registers | forward ms | gradient ms | compile s |
|---|---|---|---|
| none (unrolled) | 25.28 | 71.42 | 173 |
| all, of traced length (f6e5d4c) | 26.00 | 72.74 | 68 |
| all, of fixed length | 26.00 | 72.74 | 60 |
| fixed length, stencils unrolled over `p` (5fedd19) | 25.51 | 71.83 | 61 |
| fixed length, nested over levels and `p`, stencils unrolled over `p` | 25.54 | 71.92 | 61 |
| over levels only | 25.46 | 71.74 | 82 |
| all, of fixed length, 4 instead of 6 kinds of columns | 26.39 | 74.46 | 58 |

A nested `jit` does not help: Pallas inlines it at every call, and does not cache
its lowering (`_uncacheable_primitives` in JAX 0.11.2).

Loop structure of 5fedd19 at other sizes, against fully unrolled: 384 x 192 with
64 levels (vertical limit 5) 64.1 / 195.9 ms against 63.5 / 194.7, gradient
compiled in 45 s against 207; 256 x 128 with 32 levels 9.18 / 25.5 ms against
8.97 / 25.2, 41 s against 110.

## Tracing the stages of a step once (27 December, one v5e chip)

`scripts/loop_over_stages.patch` (prototype on a tree that merges several
branches, chosen by the environment variable `SCAN`). T126 on 384 x 192,
`tensorfloat32`, equal to the unrolled steps up to rounding (T21, CPU). SIL3
steps are 6 min, RK2 steps 30 min. The last stage of SIL3 is the new state, so
that a step is 3 equal stages.

| scheme, levels | `SCAN` | forward ms | gradient ms | compile s, gradient | MiB, gradient |
|---|---|---|---|---|---|
| SIL3, 32 | none (now) | 5.94 | 17.21 | 23 | 1212 |
| | stack: 6 running sums | 7.79 | 23.59 | 13 | 2399 |
| | switch: `lax.switch` over the implicit solves | 7.92 | 23.76 | 13 | 2331 |
| | short: 2 right-hand sides | 6.03 | 21.86 | 13 | 2385 |
| | remat: short, with `jax.checkpoint` | 6.03 | 20.02 | 15 | 763 |
| | flat: no loop, last stage is the new state | 5.91 | 17.82 | 22 | 1182 |
| SIL3, 64 | none (now) | 15.13 | 42.35 | 20 | 2500 |
| | stack | 18.62 | 57.95 | 12 | 4888 |
| | short | 16.56 | 53.78 | 11 | 4817 |
| | flat | 15.11 | 42.52 | 20 | 2570 |
| RK2, 32 | none (now) | 25.50 | 71.83 | 61 | 1598 |
| | all | 29.76 | 132.18 | 36 | 5385 |
| | split: passive tracers after the loop | 32.39 | 130.90 | 44 | 5299 |
| | allremat | 29.77 | 130.76 | 60 | 2791 |

Profiles: matrix multiplications take as long in a loop (3.3 against 3.4 ms per
SIL3 step); the rest is copies and fusions lost between stages.

## Lost precision on several TPUs, 27 December

- **What**: with JAX 0.10.2 to 0.11.2 (libtpu 0.0.42 to 0.0.48), XLA:TPU drops `DotAlgorithmPreset` from a plain matrix product (no batch dimension left on the chip) in a program for several devices, and uses one bfloat16 pass. `Precision.HIGH` and `HIGHEST` are kept. Fixed in JAX 0.12.0 (libtpu 0.0.50). Older releases not checked. `scripts/lost_precision.py` shows it without a TPU [C].
- **In Dinosaur**: the inverse Fourier transform of fields with one level per chip, when a mesh is set (then the arguments are reversed). 9 of 280 products in a SIL3 step at T126 on z2 y2. Only since `'tensorfloat32'` means an explicit algorithm (`fa55e45`, 10 August).
- **Size** [M split4f]: a field with mean 44.8 comes out up to 0.2 wrong (0.08 on average) instead of 8e-4. The same for y4, z4, x4, z2; none with full precision, transposed transforms, arguments not reversed, or two levels.
- **Effect** [M realf], T126, 32 levels, from ERA5 with a digital filter: after 24 h all ring layouts are 12 to 14 K rms from one chip (RK2) or NaN (SIL3); transposed transforms 0.10 and 0.16 K. Ring timings of that run with RK2 are not valid either.
- **Workaround**: `claude/tpu-dot-precision` uses the enums on TPU. 0 of 280 products lose precision.
- The CPU compiler crash above (gradients of ring transforms) does not happen in JAX 0.12.2.

## Four v5e chips from ERA5, 27 December [M fixf, JAX 0.12.2]

T126 on 384 x 192, 32 levels, `tensorfloat32`, ERA5 with adjusted surface pressure and a 6 h digital filter. ms per 30 min simulated: one RK2 step or five SIL3 steps. "lat" is the latitude layout of the advection. All splits stay within 0.10 K (RK2) and 0.17 K (SIL3) rms of one chip after 24 h. These replace the numbers from idealised winds (1 chip RK2 19.5, best 6.4).

| split | RK2 forward | RK2 gradient | SIL3 forward | SIL3 gradient |
|---|---|---|---|---|
| 1 chip | 25.3 | 68.9 | 29.2 | 91.0 |
| y2, ring | 13.2 | 38.0 | 28.9 | 64.5 |
| z2 (lat) | 13.9 | 40.2 | 18.0 | 53.9 |
| y4, ring | 10.5 | 29.9 | | |
| y4, transposed | 9.7 | 27.5 | 22.2 | 44.0 |
| z4 (lat) | 9.8 | 28.7 | 13.4 | 37.9 |
| z2 y2 (lat) | 9.9 | 28.9 | 16.0 | 38.2 |
| z2 x2 (lat) | 11.7 | 32.8 | 16.8 | 43.4 |
| z2 y2, PR 163 | 13.3 | 47.6 | | |

- The precision workaround (`f6a8cad`, PR 161) is checked on 4 chips with JAX 0.11.2: surface fields have the error of one chip for y4, z4, x4.

## Where the time goes on four chips, and sharing the polar rows, 28 December [M varf, polef, regf, JAX 0.12.2]

Same setup as above. ms per step.

- **Polar imbalance**: with RK2, the kernel takes 6.19, 2.50, 2.51 and 4.28 ms from south to north, for bands of 48 rows. The mean is 3.87. The other chips wait in the next transfer. All 4-way layouts profiled are alike since each chip interpolates one band.
- **Sharing**: every chip interpolates part of the k rows next to each pole. The split has to be by whole registers (8 levels x 128 longitudes): a register is as slow as its slowest point, and it holds levels m, M + m, 2 M + m, ... A split into contiguous levels leaves slow points in all registers and is slower than not sharing (y4, k = 2: 11.5 ms forward, 32.0 gradient).

| split | k | forward | gradient |
|---|---|---|---|
| y4, transposed | 0 | 9.67 | 27.5 (fixf) |
| | 1 | 9.67 | 26.4 |
| | 2 | 9.58 | 25.7 |
| | 3 | 9.75 | |
| | 4 | 9.71 | 25.5 |
| | 6 | 10.33 | |
| z4 (lat, fewer gathers) | 0 | 9.60 (varf) | 28.6 (varf) |
| | 2 | 9.77 | 27.1 |
| | 4 | 9.88 | |
| z2 y2 (lat) | 0 | 9.79 (varf) | 28.9 (fixf) |
| | 2 | | 26.9 |

- For y4 and k = 2 the slowest chip's kernel falls from 6.19 to 4.96 ms, but copies (+0.38), transfers (about +0.4), and fusions and reshapes (+0.24) use up nearly all of it in the forward step. One chip takes 25.2 and 68.8 ms.
- **Fewer gathers** (`w`; a last level boundary travels on its own): z4 RK2 9.78 to 9.60, SIL3 2.685 to 2.644.
- **One-shot collectives instead of rings** (`o`): y4 RK2 10.48 to 10.09, SIL3 7.55 to 5.57, still behind transposed transforms (9.66, 4.43). Slower for z2 y2 (10.25 against 9.79; 4.08 against 3.20).
- SIL3 on z4: transfers are about 0.95 of 2.65 ms, in 93 permutes, 16 asynchronous collectives, 10 gathers and 6 reductions, all short. All-to-alls of RK2 on y4 are 71 but only about 0.4 ms.

## Eight v5e chips from ERA5, 28 December [M eigf, JAX 0.12.2]

Same setup. ms per step; `k` polar rows per pole shared.

| split | RK2 forward | RK2 gradient | SIL3 forward | SIL3 gradient |
|---|---|---|---|---|
| 1 chip | 25.3 | 68.8 | 5.87 | 18.2 |
| y4, transposed, k = 2 | 9.85 | 25.7 | | |
| y8, transposed, k = 0 | 8.33 | | 5.48 | 10.4 |
| y8, k = 1 | 8.20 | 21.7 | | |
| y8, k = 2 | 7.99 | 20.7 | | |
| y8, k = 3 | 8.12 | | | |
| z2 y4 (lat), k = 2 | 8.57 | 22.8 | 5.27 (transposed) | |
| z4 y2 (lat), k = 2 | 8.55 | 22.9 | 3.44 | 7.68 |

- From 4 to 8 chips RK2 gains 1.2 times, SIL3 nothing (on z4: 2.64 and 7.52). For y8 and k = 2 the slowest chip's kernel is 3.37 of 7.9 ms, copies 1.26, fusions 0.78, the rest mostly transfers.
- After 24 h all splits are within 0.10 K (RK2) and 0.16 K (SIL3) rms of one chip.

## ERA5 forecasts on coarser grids, filters and splines, 27-28 December [M, four dates]

Dry adiabatic runs against a T254 SIL3 run. Wind error (m/s, rms) after 1 and 5 days, and ms per 30 min simulated on one v5e chip. "ngcm*n" is NeuralGCM's exponential filter with the attenuation divided by n in time.

| scheme, grid, filter | day 1 | day 5 | ms |
|---|---|---|---|
| SIL3 TQ126 (384 x 192), ngcm*4 | 1.46 | 5.00 | 21 |
| SIL3 TQ126, ngcm | 1.62 | 5.31 | |
| SIL3 T106 (320 x 160), ngcm*4 | 1.80 | 5.67 | 13.4 |
| SIL3 T84 (256 x 128), ngcm*4 | 2.25 | 6.55 | 4.2 |
| RK2 TQ126, cubic, ngcm*4 | 2.01 | 6.46 | 24.3 |
| RK2 TQ126, cubic, ngcm*16 | 1.97 | 6.40 | |
| RK2 TL126 (256 x 128), cubic | 2.28 | 7.41 | 15.2 |
| RK2 TL126, horizontal spline, ngcm*4 | 2.04 | 6.42 | 20.6 |
| RK2 TL126, horizontal spline, ngcm*16 | 2.08 | 6.41 | |
| RK2 TQ126, horizontal spline, ngcm*16 | 1.93 | 6.05 | 32.5 |
| splines in all three directions | | 7.28 | |

- 60 days of Held-Suarez with horizontal splines and the limiter are stable without pile-up on both grids, for all filters including none. Splines in the vertical too pile up noise, and moisture without the limiter grew without bound.
- Decision: keep cubic Lagrange interpolation.

## Fewer Legendre transforms per scalar, 28 December [M finb, fina; JAX 0.12.2, `tensorfloat32`, 3 tracers, 32 levels]

ms per SIL3 step, before -> after, two runs each agree to 1.5 %:

| grid, v5e | forward | gradient |
|---|---|---|
| T126, 384 x 192 | 6.13 -> 5.62 | 18.28 -> 17.70 |
| T126, full precision | 8.20 -> 7.62 | 21.52 -> 20.79 |
| T62, 192 x 96 | 1.352 -> 1.226 | 3.67 -> 3.54 |
| T62, full precision | 1.737 -> 1.595 | 4.34 -> 4.16 |

On 1 / 2 / 4 chips (split by level), after: 5.59 / 3.55 / 2.61 forward, 17.7 / 10.9 / 7.4 gradient. Before: 5.84 / 3.60 / 2.68 and 18.2 / 10.8 / 7.6.

Difference of the explicit tendencies, new against old formula, relative rms: 3e-16 in float64, 1.5e-7 in float32, where both are 2e-6 from float64.

NeuralGCM's released 2.8 degree model on a T4, 5 days from the demo state: 134 -> 130 ms per simulated hour. New against old code differs like two runs of the old code: 1.3 mm in 500 hPa height at day 5.

## GPU: gradients of gathers, and RK2 against SIL3 on an A100, 28 December [M, Colab, JAX 0.12.2]

One step, 32 levels, 3 tracers, idealized state. ms forward / with gradient, and MiB with gradient:

| | A100 | T4 |
|---|---|---|
| RK2 T126 on 256 x 128, main | 21.7 / 107, 6790 | 194 / 573, 6915 |
| same, custom JVP (`b2193ce`) | 19.8 / 44.7, 1513 | 183 / 310, 1634 |
| same, binary search for all axes (`04691ec`) | 20.1 / 45.1, 1514 | |
| SIL3 T126 on 384 x 192, main | 12.0 / 22.6 | 48.3 / 116 |
| same, fewer transforms | 11.0 / 22.5 | 46.7 / 119 |
| SIL3 T62 on 192 x 96, main | 4.72 / 10.2 | 14.4 / 25.5 |
| same, fewer transforms | 4.35 / 10.1 | 14.8 / 25.2 |

T126 on 384 x 192, ms per 30 min (one RK2 step or five SIL3 steps, scan over 8 steps), everything merged, ERA5 at 32 levels and an idealized state at 64:

| A100 | RK2 | SIL3 | ratio |
|---|---|---|---|
| 32 levels, forward | 39.9 | 41.7 | 1.05 |
| 32 levels, gradient | 94.5 | 102.6 | 1.09 |
| 64 levels, forward | 78.7 | 73.9 | 0.94 |
| 64 levels, gradient | 189.7 | 221.9 | 1.17 |

Full precision instead of `tensorfloat32`: RK2 40.1 / 95.0, SIL3 43.9 / 106.8.

These A100 numbers are out of date: JAX 0.12.2 transposed everything the stencil loop read. See the next section.

## GPU: layouts, H100 and A100, 28 December [M, Modal, JAX 0.12.2 unless noted]

One 30 min RK2 step, T126 on 384 x 192, 32 levels, ms forward / with gradient:

| | H100 | A100 |
|---|---|---|
| `main` | 21.2 / 110.6 | 45.7 / 235.9 |
| `main`, JAX 0.11.1 | 9.9 / 56.9 | 18.8 / 115.9 |
| PR 165, scatters only | 7.1 / 28.2 | 12.9 / 55.3 |
| PR 165, owner per cell | 7.1 / 24.1 | 12.9 / 45.9 |

ERA5, `tensorfloat32`, PRs 161, 163, 164, 165 merged, ms per 30 min: H100 RK2 6.5 / 22.9, SIL3 24.3 / 56.7; A100 12.1 / 44.4 and 40.7 / 100.3. 64 levels: H100 13.4 / 46.3 and 39.0 / 108.1; A100 24.3 / 91.0 and 70.9 / 215.1. With scatters only, RK2 with gradient took 27.1, 54.6, 53.9 and 110.8. The same code differs by up to 4% between machines.

- Compute stencils from flat queries: otherwise XLA:GPU transposes every index and weight, and in JAX 0.12 also all that the loop reads.
- Reverse mode: checkpoint the body of the scan over levels, or the indices of all levels are stored. Compute the products of weights once, outside: inside, the scatter recomputes them for each channel.
- With scatters only, about a third of the gradient step on an H100 is `scatter-add`. The atomics are not the main cost, see below. The interpolation costs 1.7 ms forward and about 15 with gradient; the rest of the step 6 and 15.
- A Warp prototype of a GPU kernel took 6.1 / 31.4 (H100): no CUDA kernel needed.
- XLA:GPU rounds products that are no matrix products to bfloat16 with the bfloat16 algorithms (issue 147), also `x * d_sigma` written as an einsum. Fixed in PR 161.

### Scatters: atomics or not [M, H100, JAX 0.12.2]

Adjoint of one transport alone, T126 on 384 x 192, 32 levels, departure points of an RK2 step from ERA5, ms for 7 / 4 channels:

| | 7 channels | 4 channels |
|---|---|---|
| forward sum | 1.64 | 1.18 |
| scatter with atomics (PR 165) | 8.35 | 3.55 |
| without atomics (`unique_indices`, wrong results) | 6.88 | 3.75 |
| owner per cell, other additions skipped in place | 8.84 | 3.20 |
| owner per cell, other additions packed, 4 parts | 4.73 | 2.50 |
| same, 16 parts | 4.42 | 2.70 |

- The cost is per addition, not the atomics. Skipping an addition saves little, not visiting it does.
- Owner per cell: `at[cell].max(query)` picks one query per base cell (80% of the queries). Their part is a sum over 64 regular shifts, which reads like the forward pass. The rest is packed with a cumulative sum and scattered in parts, each under `lax.cond`. Exact for any flow (1e-7), and 2.3 times faster on CPU too.
- At most 8 queries share a base cell from ERA5 (more than 4 only in the clamped top and bottom levels).
- 7 channels scattered as 4 + 3: 7.6 ms. Two owners per cell: slower than one.
- In PR 165: `_transpose_sums`. Scripts: scratch repository, gk/at.
- Pad the packed queries with different stencils, not with point 0: additions to one point wait for each other, and the step took 73 instead of 24 ms.
- Write the sum over the shifts by hand. The automatic transpose of the shifted slices took 81 ms.
- One interpolation with gradient, 7 channels, artificial flows, scatters only / owner per cell: constant shift 14.4 / 13.3, random shifts of up to 3 cells 15.5 / 16.6, all points in 1/16 of the grid 13.3 / 18.2.
- JAX before 0.12.1: `lax.custom_linear_solve` fails if only part of a pytree of unknowns has a tangent, so they are in one array. It is the only way to set a transpose that supports `vmap` (`linear_call` has no batching rule).

## Batching, dropped

`sequential` and the checkpoint policy only help with several members per device. For one member on a v5e: 17.4 ms with gradient, 18.5 with the policy, and no less memory (1088 MiB per step). Training uses one member per device, so there is no PR.

## Limits in cells, and all levels in one kernel [G, v5e, JAX 0.12.2]

- Limits are numbers of cells again. Defaults: 2 latitude cells, and the levels in 0.18 of sigma (180 hPa, 10 Pa/s for 30 minutes): 6 of 32, 13 of 64. Clamping at physical speeds hid how many cells the kernel has to hold.
- From ERA5 at T126, 30 minutes are at most 1.07 rows (99.9%: 0.75, median 0.06). 2 rows allow 2 cells per step, 115 m/s here, but only 52 m/s for 31 km with steps of 20 minutes: use `semi_lagrangian_limits` for relatively long steps.
- Slowdown at 64 levels: the kernel split levels at 56, and the ring had 16 rows for a window of 10. RK2 from ERA5, forward / with gradient: two slabs 90.5 / 304.7, one slab 58.6 / 181.6, exact ring 50.5 / 151.8.
- With one slab the vertical limit hardly matters: 5, 13 and 31 levels take 50.0, 50.5 and 52.7 ms forward, 153, 152 and 181 with gradient.
- The ring uses `step - n * ((step * (2**20 // n + 1)) >> 20)` for `step % n`, exact for up to 4096 steps and 250 rows.
- The layout has the least levels x calls, and rings of 1 block of longitudes count 3 times. Memory: 80% of what `get_tpu_info` reports. Compiled offline for v5p, v6e and tpu7x, not timed there.
- With #161, XLA stored nodal fields with levels contiguous (padded from 64 to 128): 61.9 instead of 49.7 ms forward, from the change-only transport alone, not from the predictor. `optimization_barrier` does not help. Pinning the results of the kernel does: 49.1. The gradient was not affected.
- libtpu 0.0.50 now compiles forward steps and gradients with pinned results, at 32 and 64 levels.
- Final timings from ERA5 with #161, forward / with gradient, ms per RK2 step on 1, 2, 4 and 8 chips. 32 levels: 23.6 / 68.3, 14.3 / 38.8, 9.4 / 25.2, 7.9 / 20.2. 64 levels: 49.1 / 148.8, 29.1 / 81.6, 17.6 / 51.0, 14.0 / 39.7. Five SIL3 steps at 64 levels on 1, 2 and 4 chips: 68.6 / 209.8, 41.2 / 119.1, 21.9 / 64.5.
