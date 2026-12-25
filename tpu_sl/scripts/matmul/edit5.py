p='dinosaur/semi_lagrangian_matmul.py'; s=open(p).read()
def rep(a,b,n=1):
  global s
  assert s.count(a)==n,(s.count(a),a); s=s.replace(a,b)
rep("""  def _add_mean(x, mean, start):
    if mean is None:
      return x
    return x + lax.dynamic_slice_in_dim(mean, start, x.shape[1], axis=1)
""","")
rep("""  def _scan_block(inputs):
    k_b""","""  # The wind and sigma_dot rows with their zonal means, and window sizes.
  sources = ((wind_lat, wind_mean), (sd_lat, sd_mean))
  w_z_blks = (w_z_c_blk, w_z_b_blk)
  use_ring = _TPU_RING_WINDOW and is_tpu and l_q_loc > 1

  def _window_starts(k0):
    # Neither buffer is z-sharded, so both hold their whole column.
    first = jnp.minimum(k0, l_src_c - 1) - eff_z_shift
    return tuple(
        _z_window_starts(first, n_src, w_z)[0]
        for n_src, w_z in zip((l_src_c, l_src_b), w_z_blks)
    )

  def _scan_block(inputs, windows=None):
    k_b""")
rep("""    k_glob_c = jnp.minimum(k0_s, l_src_c - 1)
    # Neither buffer is z-sharded, so both hold their whole column.
    win_z_c_start, _ = _z_window_starts(
        k_glob_c - eff_z_shift, l_src_c, w_z_c_blk
    )
    win_z_b_start, _ = _z_window_starts(
        k_glob_c - eff_z_shift, l_src_b, w_z_b_blk
    )
""","""    win_z_starts = _window_starts(k0_s)
    if windows is None:
      windows = [
          jax.tree_util.tree_map(
              lambda x: lax.dynamic_slice_in_dim(x, start, w_z, axis=1), source  # pylint: disable=cell-var-from-loop
          )
          for source, start, w_z in zip(sources, win_z_starts, w_z_blks)
      ]
    else:
      # Levels are at slot `level % size` of a ring window.
      lvl_c_idx = tuple(idx % w_z_c_blk for idx in lvl_c_idx)
      lvl_b_idx = tuple(idx % w_z_b_blk for idx in lvl_b_idx)
      win_z_starts = (None, None)
    (wind_win, wind_mean_win), (sd_win, sd_mean_win) = windows

    def _add_mean(x, mean):
      return x if mean is None else x + mean
""")
rep("""        lvl_c_idx, lvl_c_w, z_c_arange, dtype, win_z_c_start
""","""        lvl_c_idx, lvl_c_w, z_c_arange, dtype, win_z_starts[0]
""")
rep("""        lvl_b_idx, lvl_b_w, z_b_arange, dtype, win_z_b_start
""","""        lvl_b_idx, lvl_b_w, z_b_arange, dtype, win_z_starts[1]
""")
rep("""    wind_win = lax.dynamic_slice_in_dim(
        wind_lat, win_z_c_start, w_z_c_blk, axis=1
    )
""","")
rep("""    sd_win = lax.dynamic_slice_in_dim(sd_lat, win_z_b_start, w_z_b_blk, axis=1)
""","")
rep("""            wind_mean,
            win_z_c_start,
""","""            wind_mean_win,
""")
rep("""            sd_mean,
            win_z_b_start,
""","""            sd_mean_win,
""")
rep("""    out_4d = _scan_level_blocks(
        _scan_block, k_arr, lon_q_t, sin_lat_q_t, sigma_q_t, z_bounds, b_len
    ).transpose(1, 0, 3, 2)
""","""    init = None
    block_fn = _scan_block
    if use_ring:
      init = [
          jax.tree_util.tree_map(
              lambda x: _ring_window(x, start, w_z), source  # pylint: disable=cell-var-from-loop
          )
          for source, start, w_z in zip(sources, _window_starts(0), w_z_blks)
      ]

      def block_fn(rings, inputs):
        k0 = inputs[0] if b_len == 1 else inputs[0][0]
        rings = [
            jax.tree_util.tree_map(
                lambda r, x: _advance_ring_window(r, x, start, b_len),  # pylint: disable=cell-var-from-loop
                ring,
                source,
            )
            for ring, source, start in zip(rings, sources, _window_starts(k0))
        ]
        return rings, _scan_block(inputs, rings)

    out_4d = _scan_level_blocks(
        block_fn,
        k_arr,
        lon_q_t,
        sin_lat_q_t,
        sigma_q_t,
        z_bounds,
        b_len,
        init,
    ).transpose(1, 0, 3, 2)
""")
rep("# Whether the level scans on TPU carry the vertical window along (`_LevelRing`),","# Whether the level scans on TPU carry the vertical window along (`_ring_window`),")
open(p,'w').write(s)
