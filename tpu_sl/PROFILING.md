# Profiling Dinosaur steps on the Colab TPU with xprof

It works in full through the Colab CLI: capture on the VM, download, analyse here. No TensorBoard needed.

1. **Capture.** `jax.profiler.trace('out/NAME')` around a compiled `lax.scan` of steps, after a warm-up call, ending with a `device_get`. Next to it save `compiled.as_text()` as `module.hlo.txt` and `{"steps": N}` as `meta.json`. `matmul/common.py:capture` does this. Full steps, from `opt/matmul`:

       python ../tpurun.py LABEL /home/user/src/dinosaur-lonwin 600 'python prof_steps.py TL127 32 4 eul:eul cub2:sl,v=cubic,w=2' common.py prof_steps.py

   Config is `name:kind,key=value...`: `v` vertical order, `w`/`wz` latitude and vertical windows, `stepper=settls`, or any equation field.
2. **Analyse.** `python prof.py jobs/LABEL/out/TL127_cub2 --by group,cat,line,op --top 40`; also `--match REGEX`, `--raw OUT.json`. Uses xprof's `hlo_stats`, joined to Python call stacks from the HLO text, so fusions map to source lines. Ready-made tables: `profiles/*.txt`.
3. **Reading it.** Times are self times per model step. TFLOP/s is xprof's *normalised* rate: a float32 product at `HIGHEST` counts as 6 bf16 passes, so raw rate = shown / 6. "bound" is xprof's limiting resource. `(unattributed)` is copies and async starts with no source.
   Peaks xprof reports for this chip: 202.7 TFLOP/s (bf16), HBM 763 GiB/s, VMEM read 17.2 TiB/s, write 5.7 TiB/s.
4. **Not available** on this VM: hardware performance counters and the utilisation viewer. The overview page's MXU percentage is always 0, so use the per-op rates.
5. **Without a TPU.** `aotrun.sh WORKTREE aotstep.py GRID K CONFIG...` compiles for v5e here and splits XLA's own cycle estimate the same way. Good for Eulerian steps (within 5%), but 2-3x too high for semi-Lagrangian ones: use it to inspect HLO, not to rank variants.
