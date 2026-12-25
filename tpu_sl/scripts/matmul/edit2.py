p='dinosaur/semi_lagrangian_matmul.py'; s=open(p).read()
def rep(a,b,n=1):
  global s
  assert s.count(a)==n,(s.count(a),a); s=s.replace(a,b)
# --- constants
rep("""# TPU (8, 128) tiling of 32-bit arrays: the minor""","""# Precision of the longitude products on TPU. None: full float32 (six bfloat16
# passes). Otherwise a cheaper precision, e.g. `lax.Precision.HIGH` (three
# passes), applied to the deviations of each source row from its zonal mean,
# which are small enough to need fewer significant bits.
_TPU_LON_PRECISION: jax.lax.PrecisionLike = None

# TPU (8, 128) tiling of 32-bit arrays: the minor""")
rep("""def _gather_lat_with_halo(
    ""","""def _lon_product_inputs(
    f_lat: jax.Array, is_tpu: bool
) -> tuple[jax.Array, jax.Array | None, jax.lax.PrecisionLike]:
  \"\"\"Prepares latitude-projected rows for the longitude product.

  Longitude weights sum to one, so interpolating the deviations from the zonal
  mean and adding the mean back gives the same value; with
  `_TPU_LON_PRECISION` the deviations are contracted at lower precision.

  Args:
    f_lat: [ny_loc, level, K_pad, n_lon] from `_project_lat_window`.
    is_tpu: whether the computation targets TPUs.

  Returns:
    `(rows, mean, precision)`: the operand of the longitude product, the
    [ny_loc, level, K_pad, 1] mean to add to its result (None if nothing was
    removed), and the precision of the product.
  \"\"\"
  if (
      _TPU_LON_PRECISION is None
      or not is_tpu
      or f_lat.dtype != jnp.float32
  ):
    return (
        f_lat,
        None,
        jax_numpy_utils.resolve_dot_precision(None, f_lat, f_lat),
    )
  mean = f_lat.mean(axis=-1, keepdims=True)
  return f_lat - mean, mean, _TPU_LON_PRECISION


def _gather_lat_with_halo(
    """)
# --- main kernel
rep("""    f_lat: jax.Array,
    b_lat: jax.Array | None,
):
""","""    f_lat: jax.Array,
    b_lat: jax.Array | None,
    f_mean: jax.Array | None = None,
    lon_precision: jax.lax.PrecisionLike = None,
):
""")
rep("""      bounds of the limited channels (None without them).

  Returns:
    `(values, trilinear)`. `values`""","""      bounds of the limited channels (None without them).
    f_mean: [ny_loc, l_buf, k_pad, 1] zonal means that were removed from
      `f_lat` (`_lon_product_inputs`), or None.
    lon_precision: precision of the longitude product.

  Returns:
    `(values, trilinear)`. `values`""")
rep("""      f_lat, buf_z_start, block.w_z_blk_size, axis=1
  )

  val_lin""","""      f_lat, buf_z_start, block.w_z_blk_size, axis=1
  )
  mean_win = (
      None
      if f_mean is None
      else lax.dynamic_slice_in_dim(
          f_mean, buf_z_start, block.w_z_blk_size, axis=1
      )
  )

  def _add_mean(x: jax.Array) -> jax.Array:
    return x if mean_win is None else x + mean_win

  val_lin""")
rep("""        'jkm,jmi->jki', f_patch, w_lon_mat, precision=ops.dot_prec_f32
    )
    after_z = (
        gathered_lon.reshape(ny_loc, block.w_z_blk_size, chunk.k_pad, nx_blk)
        * w_z_mat""","""        'jkm,jmi->jki', f_patch, w_lon_mat, precision=lon_precision
    )
    after_z = (
        _add_mean(
            gathered_lon.reshape(
                ny_loc, block.w_z_blk_size, chunk.k_pad, nx_blk
            )
        )
        * w_z_mat""")
rep("""          w_lon_mat[:, :, s0:s1],
          precision=ops.dot_prec_f32,
      )
      az_b = (
          g_b.reshape(ny_loc, block.w_z_blk_size, chunk.k_pad, nx_loc)
          * w""","""          w_lon_mat[:, :, s0:s1],
          precision=lon_precision,
      )
      az_b = (
          _add_mean(
              g_b.reshape(ny_loc, block.w_z_blk_size, chunk.k_pad, nx_loc)
          )
          * w""")
rep("""  b_lat = None
  if chunk.c_lim > 0:
    assert ops.m_lat_cell_2d""","""  # The separate trilinear output reads the projected field itself.
  f_mean, lon_precision = None, ops.dot_prec_f32
  if chunk.c_tri == 0 or not plan.need_separate_trilinear:
    f_lat, f_mean, lon_precision = _lon_product_inputs(f_lat, plan.is_tpu)

  b_lat = None
  if chunk.c_lim > 0:
    assert ops.m_lat_cell_2d""")
rep("""        f_lat,
        b_lat,
    )
    return (""","""        f_lat,
        b_lat,
        f_mean,
        lon_precision,
    )
    return (""")
rep("""          f_lat=f_lat,
          b_lat=b_lat,
      ),""","""          f_lat=f_lat,
          b_lat=b_lat,
          f_mean=f_mean,
          lon_precision=lon_precision,
      ),""")
# --- fused wind kernel
rep("""  dot_prec_f32 = jax_numpy_utils.resolve_dot_precision(None, wind_buf, wind_buf)

""","")
rep("""  sd_lat = _project_lat_window(sd_buf, m_lat_2d, w_lat_size, is_tpu)
""","""  sd_lat = _project_lat_window(sd_buf, m_lat_2d, w_lat_size, is_tpu)
  wind_lat, wind_mean, lon_precision = _lon_product_inputs(wind_lat, is_tpu)
  sd_lat, sd_mean, _ = _lon_product_inputs(sd_lat, is_tpu)

  def _add_mean(x, mean, start):
    if mean is None:
      return x
    return x + lax.dynamic_slice_in_dim(mean, start, x.shape[1], axis=1)
""")
rep("""        'jkm,jmi->jki', both_patch, w_lon_mat, precision=dot_prec_f32
""","""        'jkm,jmi->jki', both_patch, w_lon_mat, precision=lon_precision
""")
rep("""        gathered[:, :k_wind_flat, :].reshape(ny_loc, w_z_c_blk, k_w_pad, nx_blk)
        * w""","""        _add_mean(
            gathered[:, :k_wind_flat, :].reshape(
                ny_loc, w_z_c_blk, k_w_pad, nx_blk
            ),
            wind_mean,
            win_z_c_start,
        )
        * w""")
rep("""        gathered[:, k_wind_flat:, :].reshape(
            ny_loc, w_z_b_blk, k_sd_pad, nx_blk
        )
        * w""","""        _add_mean(
            gathered[:, k_wind_flat:, :].reshape(
                ny_loc, w_z_b_blk, k_sd_pad, nx_blk
            ),
            sd_mean,
            win_z_b_start,
        )
        * w""")
open(p,'w').write(s)
