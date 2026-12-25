**Bottom line**
- Semi-Lagrangian (SL) advection is slow on TPU because of its algorithm. The longitude contraction is dense, so work grows as N³ per level.
- Fix that in plain JAX first. A Pallas kernel is plausible as a third step, but it rests on an undocumented gather speed.

Labels: **[M]** measured on TPU earlier, **[C]** computed or checked on CPU, **[G]** guess. Nothing new was run on a TPU.

## 1. Where the time goes

**Dense work.** Each arrival row computes `[Wz·C·Wlat, nlon] × [nlon, nx]` (`semi_lagrangian_matmul.py:2625`; midpoint solve at `:3353`). The windows cover latitude and vertical only; longitude is always full.

**Interpolations per step.** There are two transports (4 and 5 channels) and one linear midpoint solve. The predictor's first departure iteration needs no interpolation. (`time_integration.py:383-425`, `semi_lagrangian.py:1027`)

**Cost, cubic vertical, window 6 [C]** (jaxpr walk with a mocked TPU, agrees with the planner arithmetic):

| | TL63 | TL127 |
|---|---|---|
| Total matmul work | 93 GMAC | 780 GMAC |
| of which longitude products | 87 | 726 |
| Transport work vs the 4×4×4 stencil | 512× | 1,088× |
| Implied rate from your timings | 15.3 TFLOP/s | 14.1 TFLOP/s |

- **The 9.5× growth:** 8.4× more FLOPs, times about 1.1 for a lower rate.
- **Chunking:** at TL127 with window 6 the planner falls to 1 channel per chunk, so the weights are rebuilt 9 times per step. Window 2 restores 4-5 channels per chunk.
- **Distance from peak:** about 7-8% of v5e's 197 TFLOP/s bf16 peak ([v5e](https://docs.cloud.google.com/tpu/docs/v5e)). Float32 products need several bf16 passes, and v5e's pass count is undocumented. At 6 passes, TL127's transport and midpoint products alone take 45 ms.
- **Not the cause:** transport HBM traffic is about 6 GB, or 8 ms at 819 GB/s. Lane padding is zero at 128 or 256 longitudes, and sharing windows across level blocks adds about 6%.

**Break-even at TL127** (Eulerian 4.43 ms), if SL uses 30 min steps:

| Eulerian step | SL must be under | Speedup needed from 110.6 ms |
|---|---|---|
| 5 min | 26.6 ms | 4.2× |
| 10 min | 13.3 ms | 8.3× |

At TL63 the same limits are 5.3 and 2.7 ms, or 2.3× and 4.5×.

## 2. Pallas

- **No SparseCore on v5e** ([hardware table](https://docs.jax.dev/en/latest/pallas/tpu/hardware.html)). v5p, v6e and 7x have it.
- **TensorCore gather exists but is narrow.** The installed JAX 0.12.2 lowers only `take_along_axis`-style gathers on the last two axes (`jax/_src/pallas/mosaic/lowering.py:3793`). JAX's [own test](https://raw.githubusercontent.com/jax-ml/jax/main/tests/pallas/tpu_ops_test.py) says "Only a single vreg along the gather axis is supported", i.e. 8 rows or 128 lanes. It covers integer dtypes only. I found no throughput figure, and the [kernel guide](https://docs.jax.dev/en/latest/pallas/tpu/details.html) doesn't cover gather.
- **The shapes fit.** A window of 2 is exactly 8 latitude rows, and 128 longitudes is one register (two at TL127). It needs about 4.7M register gathers per TL127 step [C]. That is about 3 ms at one per cycle and 1.5 GHz [G], and it handles the poles exactly.
- **Autodiff:** `pallas_call` has a JVP rule, but I found no transpose rule. [MaxText](https://maxtext.readthedocs.io/en/latest/guides/optimization/pallas_kernels_performance.html) says rules must be written by hand. The backward pass could reuse the matmul code.
- **Sharding:** it should fit inside the existing `shard_map` local functions (untested).
- **Maintenance:** the API still changes, with removals in most recent releases ([changelog](https://docs.jax.dev/en/latest/_sources/pallas/CHANGELOG.md)).

## 3. Options (TL127, cubic; now 110.6 ms)

| Option | Expected step | Behaviour change | Effort | Levels / limiter / autodiff / sharding |
|---|---|---|---|---|
| Window 2 | ~31 ms [C, at today's rate]. PR #153 got 3.7× at T63 [M] | Clamps large displacements | None | All work today |
| Separate latitude and vertical windows, e.g. 2 and 1 | ~25% fewer transport MACs than window 2 [C] | Tighter vertical clamp | None (separate arguments) | All work |
| SETTLS stepper (`time_integration.py:429`) | ~1.6× fewer longitude MACs [C] | Different scheme; extrapolation noise risk | None | All work |
| 3-pass bf16 after removing each row's zonal mean | Another 1.3-1.8× [G] | RMS error 6e-6, vs 1.3e-4 without removal and 1.5e-6 for float32 [C] | Small | Fine; keep limiter bounds in float32 |
| **Longitude window too, elementwise, no matmul; dense polar rows** | 10-17 ms [G] | New longitude clamp off the poles | Medium | Autodiff checked on CPU; limiter and sharding need work |
| Longitude tiles with halo | ≤1.6× at TL127, none at TL63, ~3× at TL255 [C] | As above | Medium | Fine |
| Pallas lane gather | ~5-15 ms [G] | None | High | Custom VJP |
| `jnp.take` / `method='gather'` | Probably ≥36 ms [G] | None | None | Works; sharding unverified |
| Cascade of 1-D passes | Fewest operations | Splitting error, new limiter, awkward poles | High | Rewrite |

**Poor fits**
- **Quasi-cubic:** the dense product still loads every window row and needs a second longitude weight matrix.
- **Mean-displacement roll:** longitude is already full-width, and I expect mean latitude and vertical shifts near zero.
- **Fourier shifts:** exact only for a uniform shift per row.
- **Lower-precision selectors:** already in place. A comment in `resolve_dot_precision` says asymmetric precision gains nothing on v5e.

**Why the elementwise window looks good [C]**
- It costs 8×8×12 = 768 MACs per point per channel, against 16,384-17,408 dense at window 2 and TL127. It grows 4× per resolution doubling, not 8×.
- These run on the much slower vector unit: 14.5 Gop per step, or 2.4 ms at an assumed 6 Tops. That assumes v5e has [TPU 7x's documented 4 ALUs per lane](https://jax-ml.github.io/scaling-book/tpus/), at 1.5 GHz.
- The 10-17 ms estimate is 2.4-9.4 ms for this, about 5 ms for dense polar rows and about 3 ms for everything else.
- My CPU prototype matches `gather` to 8e-5 on values of about 120. Gradients match to 5e-5 on a scale of 5.
- At 100 m/s and 30 min, 24 of 128 rows exceed 4 cells of longitude shift, all poleward of 73°.

## 4. Recommended experiments

1. **Window 2 plus 3-pass bf16 with row-mean removal.**
   - Benchmark: time the einsum at `:2625` alone with `[128, 256, 256] × [128, 256, 256]`, `HIGHEST` against `BF16_BF16_F32_X3`.
   - Kill it if the gain is under 1.3×. Expected full step: 17-24 ms, which beats Eulerian steps of about 5 min.
2. **Elementwise 3-D window.**
   - Benchmark: one 4-channel TL127×32 transport, longitude on a major axis and latitude in lanes, against the window-2 matmul (~12 ms [C]).
   - Continue below 4 ms; kill above 8 ms. Success is a full step under 13.3 ms, which beats 10 min Eulerian steps.
3. **Pallas, only if 2 fails or the poles dominate.**
   - Benchmark: a kernel doing only `take_along_axis` on `(8, 128)` float32 blocks, 4.7M per run.
   - Kill it above about 8 ms, or if float32 is rejected.

Also time `method='gather'` once at TL63. I found no TPU timing for it in PR #153's commits or the plan. The JAX SparseCore docs time 4.2M random lookups of 512-byte rows at 4.05 ms on SparseCore and 18.1 ms for `jnp.take` on the TensorCore ([source](https://docs.jax.dev/en/latest/pallas/tpu/sparsecore.html)), apparently on a TPU 7x. (Corrected: an earlier version gave 18.1 ms as the SparseCore time.)

## Gaps
- GitHub API access to `neuralgcm/dinosaur` was denied, so I did not read issues #55 and #145 or the PR discussion. They may contain TPU gather timings.
- Documentation quotes come from an automated page reader, so check them before citing.
- The repo is unchanged. Scripts are `$SCRATCH`, `$SCRATCH` and `$SCRATCH`.

## Update: SparseCore measured on a v6e [M]
Details and tables: "SparseCore measured on v6e" in NOTES.md. TL127 L32, 4 channels: a whole transport through a duplicated table and SparseCore gathers takes 5.03 ms whatever the wind, against 2.12 ms for the windowed Pallas kernel at window 2 and 6.0-8.9 ms at window 6. The gather alone is 1.9-2.4 ms (24.3 ms on the TensorCore), so the kernel does the whole transport in the time of the gather. Scatter-add into HBM is refused in Pallas; XLA's own needs two undocumented flags and takes 13.6 ms. XLA already moves `jnp.take` to the SparseCore on v6e, so a label "TensorCore" on a default `jnp.take` timing is wrong there.
