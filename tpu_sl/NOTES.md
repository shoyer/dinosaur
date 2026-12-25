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
