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
- [ ] TODO at the end (coordinator, for the owner): half-page SparseCore design note (4x4x4 rows vs 4-lon rows; bytes, lookups, build cost, adjoint scatter-add, v6e/7x), plus AOT compile check for v6e/7x if cheap.
- streamed kernel with queries transposed outside the scan: no gain, 22.10 / 15.65 ms [M mm-str2]; reverted (dead end; the layouts XLA picks aren't fixed this way).
- **Pallas kernel + batched polar caps: full step TL127 L32 w2 = 10.38 (cubic) / 9.05 ms (linear)**, TL63 2.31 / 2.01 ms [M pl-k2c]; matmul was 27.3 / 25.1 and 4.19 / 3.66. One 5-channel transport 3.90 ms (cap 10 rows per pole), 2.60 with 4 cap rows, 2.15 without, vs 10.25 matmul. (Caps use 3-pass bf16 with zonal mean removed: max err 1.1e-4 vs 2e-5.)
- Module `semi_lagrangian_pallas.py`, `method='pallas'`, branch claude/sl-tpu-pallas (on top of claude/sl-tpu-matmul), with limiter, reference, trilinear, chunks, custom VJP (backward = matmul), interpreter tests on CPU [14 pass].
- Semantic difference of 'pallas': zonal displacement clamped to 8 cells outside the dense polar rows (always >= the meridional clamp distance).
- [ ] NEXT (coordinator, owner's idea): reduced Gaussian grid inside the transport, ahead of sharding. Plan: tier k source rows are subsampled x[::q] and tiled q times back to nlon; queries of a row are permuted into q families (t = r*n + i', i = q*i' + r) that are each aligned with the thinned row. The kernel is then unchanged, all rows go through it (n <= 2*Slon rows can never exceed the window), arrival points stay full (no spectral padding). Greedy tiers TL127 S=2: n=16 rows 0-2, n=64 rows 3-9, full from row 10. Check accuracy (smooth, nodal+limiter), poles, time vs caps, and what it means for sharding and TL255.
