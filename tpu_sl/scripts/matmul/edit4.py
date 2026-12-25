p='dinosaur/semi_lagrangian_matmul.py'; s=open(p).read()
def rep(a,b,n=1):
  global s
  assert s.count(a)==n,(s.count(a),a); s=s.replace(a,b)
rep("""# TPU (8, 128) tiling of 32-bit arrays: the minor""","""# Whether the level scans on TPU carry the vertical window along (`_LevelRing`),
# reading only the levels that enter it, instead of slicing the whole window
# out of the projected field for every block of query levels.
_TPU_RING_WINDOW = False

# TPU (8, 128) tiling of 32-bit arrays: the minor""")
rep("""def _z_window_starts(
""","""def _ring_window(x: jax.Array, start: jax.Array, size: int) -> jax.Array:
  \"\"\"Levels `start ... start + size - 1` of `x`, level `l` in slot `l % size`.

  `x` is [ny_loc, level, ...]. Moving the window down the column then replaces
  the levels that leave it by those that enter (`_advance_ring_window`) and
  leaves the others in place.
  \"\"\"
  window = lax.dynamic_slice_in_dim(x, start, size, axis=1)
  return jnp.roll(window, start % size, axis=1)


def _advance_ring_window(
    ring: jax.Array, x: jax.Array, start: jax.Array, num_new: int
) -> jax.Array:
  \"\"\"Moves a `_ring_window` to `start`, at most `num_new` levels further.\"\"\"
  size = ring.shape[1]
  for n in range(min(num_new, size)):
    level = start + size - 1 - n
    ring = lax.dynamic_update_slice_in_dim(
        ring,
        lax.dynamic_slice_in_dim(x, level, 1, axis=1),
        level % size,
        axis=1,
    )
  return ring


def _z_window_starts(
""")
# scan with carry
rep("""    z_bounds: Sequence[jax.Array],
    b_len: int,
):
""","""    z_bounds: Sequence[jax.Array],
    b_len: int,
    init=None,
):
""")
rep("""    z_bounds: [l] σ clamp bounds, one array per stencil.
    b_len: levels per block.
""","""    z_bounds: [l] σ clamp bounds, one array per stencil.
    b_len: levels per block.
    init: optional initial carry. If given, `block_fn` is a scan body,
      mapping `(carry, inputs)` to `(carry, result)`.
""")
rep("""  num_levels, ny_loc, nx_loc = lon_q_t.shape
  if b_len == 1:
    _, scan_res = lax.scan(
        lambda _, inp: (None, block_fn(inp)),
        None,
""","""  num_levels, ny_loc, nx_loc = lon_q_t.shape
  body = block_fn if init is not None else lambda _, inp: (None, block_fn(inp))
  if b_len == 1:
    _, scan_res = lax.scan(
        body,
        init,
""")
rep("""  _, scan_res = lax.scan(
      lambda _, inp: (None, block_fn(inp)),
      None,
      (k_in""","""  _, scan_res = lax.scan(
      body,
      init,
      (k_in""")
# eval block: window provided
rep("""    f_mean: jax.Array | None = None,
    lon_precision: jax.lax.PrecisionLike = None,
):
""","""    f_mean: jax.Array | None = None,
    lon_precision: jax.lax.PrecisionLike = None,
    ring: tuple[jax.Array, jax.Array | None] | None = None,
):
""")
rep("""    lon_precision: precision of the longitude product.

  Returns:
    `(values, trilinear)`. `values`""","""    lon_precision: precision of the longitude product.
    ring: optional `_ring_window`s of `f_lat` and `f_mean` at this block's
      vertical window, used in their place.

  Returns:
    `(values, trilinear)`. `values`""")
rep("""  f_win = lax.dynamic_slice_in_dim(
      f_lat, buf_z_start, block.w_z_blk_size, axis=1
  )
  mean_win = (
      None
      if f_mean is None
      else lax.dynamic_slice_in_dim(
          f_mean, buf_z_start, block.w_z_blk_size, axis=1
      )
  )
""","""  if ring is not None:
    f_win, mean_win = ring
  else:
    f_win = lax.dynamic_slice_in_dim(
        f_lat, buf_z_start, block.w_z_blk_size, axis=1
    )
    mean_win = (
        None
        if f_mean is None
        else lax.dynamic_slice_in_dim(
            f_mean, buf_z_start, block.w_z_blk_size, axis=1
        )
    )
""")
rep("""  w_z_mat = _weighted_window_one_hot(
      lvl_idx, lvl_w, block.z_blk_arange, dtype, win_z_start
  )
""","""  if ring is not None:
    w_z_mat = _weighted_window_one_hot(
        tuple(
            (idx - ops.buf_z_origin) % block.w_z_blk_size for idx in lvl_idx
        ),
        lvl_w,
        block.z_blk_arange,
        dtype,
    )
  else:
    w_z_mat = _weighted_window_one_hot(
        lvl_idx, lvl_w, block.z_blk_arange, dtype, win_z_start
    )
""")
rep("""  scan_res = _scan_level_blocks(
      functools.partial(
          _eval_level_block,
          ops=ops,
          chunk=chunk,
          block=block,
          f_lat=f_lat,
          b_lat=b_lat,
          f_mean=f_mean,
          lon_precision=lon_precision,
      ),
      ops.k_arr,""","""  eval_block = functools.partial(
      _eval_level_block,
      ops=ops,
      chunk=chunk,
      block=block,
      f_lat=f_lat,
      b_lat=b_lat,
      f_mean=f_mean,
      lon_precision=lon_precision,
  )
  init = None
  block_fn = eval_block
  # The limiter and the separate trilinear output address the window by its
  # start level.
  if _TPU_RING_WINDOW and plan.is_tpu and chunk.c_lim == 0 and (
      chunk.c_tri == 0 or not plan.need_separate_trilinear
  ):

    def buf_start(k0):
      return _z_window_starts(
          jnp.minimum(ops.k_offset + k0, plan.l_src - 1) + plan.z_start_offset,
          plan.l_src,
          block.w_z_blk_size,
          ops.buf_z_origin,
          plan.l_buf,
      )[1]

    init = jax.tree_util.tree_map(
        lambda x: _ring_window(x, buf_start(0), block.w_z_blk_size),
        (f_lat, f_mean),
    )

    def block_fn(ring, inputs):
      k0 = inputs[0] if b_len == 1 else inputs[0][0]
      ring = jax.tree_util.tree_map(
          lambda r, x: _advance_ring_window(r, x, buf_start(k0), b_len),
          ring,
          (f_lat, f_mean),
      )
      return ring, eval_block(inputs, ring=ring)

  scan_res = _scan_level_blocks(
      block_fn,
      ops.k_arr,""")
rep("""      (ops.sig_lo_arr, ops.sig_hi_arr),
      b_len,
  )
""","""      (ops.sig_lo_arr, ops.sig_hi_arr),
      b_len,
      init,
  )
""")
open(p,'w').write(s)
