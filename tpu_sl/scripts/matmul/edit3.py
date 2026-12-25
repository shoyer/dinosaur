p='dinosaur/lagrange_interpolation.py'; s=open(p).read()
def rep(a,b,n=1):
  global s
  assert s.count(a)==n,(s.count(a),a); s=s.replace(a,b)
rep("""class HorizontalStencil(NamedTuple):""","""class CellWindow(NamedTuple):
  \"\"\"Lookup of per-cell constants among the few cells a window allows.

  A clamped query can only lie in the `2S + 1` cells around its arrival point,
  so on TPU its cell is found by comparing it with those cells' edges, and the
  cell's constants by selecting among theirs, instead of with a one-hot matrix
  over every cell of the axis.

  Attributes:
    edges: lower edges of candidate cells `1 ... n - 1`, each broadcastable
      against the queries.
    constants: per candidate cell, the row of the lookup table that belongs to
      it: one array per table column, broadcastable against the queries.
  \"\"\"

  edges: tuple[jax.Array, ...]
  constants: tuple[tuple[jax.Array, ...], ...]


def _lookup_cells(x: jax.Array, window: CellWindow) -> tuple[jax.Array, ...]:
  \"\"\"Table columns of the cell each `x` lies in, among those of `window`.\"\"\"
  values = window.constants[0]
  for edge, constants in zip(window.edges, window.constants[1:]):
    above = x >= edge
    values = tuple(jnp.where(above, c, v) for c, v in zip(constants, values))
  return values


def _latitude_cell_table(
    phi_extended: np.ndarray,
    order: str,
    include_linear_fractions: bool,
    dtype: jnp.dtype,
) -> np.ndarray:
  \"\"\"Constants of the latitude stencil, one row per usable bracketing cell.

  The columns are (node, 1 / cell width, cell index) for 'linear' and (four
  nodes, four reciprocal Lagrange denominators, cell index[, 1 / cell width])
  for 'cubic' order.
  \"\"\"
  offsets = _stencil_offsets(order)
  c_min = -int(offsets[0])
  c_max = phi_extended.size - 1 - int(offsets[-1])
  n_starts = c_max - c_min + 1
  # Round nodes to `dtype` before computing denominators so the precomputed
  # reciprocals match `phi - node` (partition of unity).
  nodes = phi_extended.astype(dtype).astype(np.float64)
  cell = np.arange(c_min, c_max + 1, dtype=np.float64)
  if order == 'linear':
    columns = [nodes[:-1], 1.0 / np.diff(nodes), cell]
  else:
    stencil = [nodes[a : a + n_starts] for a in range(4)]
    inv_den = [
        1.0 / math.prod(stencil[i] - stencil[j] for j in range(4) if j != i)
        for i in range(4)
    ]
    columns = [*stencil, *inv_den, cell]
    if include_linear_fractions:
      columns.append(1.0 / (stencil[2] - stencil[1]))
  return np.stack(columns, axis=-1)


def latitude_cell_window(
    grid: spherical_harmonic.Grid,
    order: str,
    first_cell: jax.Array,
    num_cells: int,
    dtype: jnp.dtype,
    *,
    include_linear_fractions: bool = False,
) -> CellWindow:
  \"\"\"`CellWindow` of queries laid out [rows, ...] with one window per row.

  Args:
    grid: the horizontal grid.
    order: horizontal interpolation order.
    first_cell: [rows] first allowed cell of the halo-extended latitude axis.
    num_cells: number of allowed cells; all must be usable by the stencil.
    dtype: dtype of the query latitudes.
    include_linear_fractions: as for `horizontal_stencil`.
  \"\"\"
  phi_extended = latitude_halo_axis(grid)
  table = jnp.asarray(
      _latitude_cell_table(phi_extended, order, include_linear_fractions, dtype),
      dtype=dtype,
  )
  c_min = -int(_stencil_offsets(order)[0])
  edges = jnp.asarray(phi_extended, dtype=dtype)
  return CellWindow(
      edges=tuple(
          edges[first_cell + n][:, jnp.newaxis] for n in range(1, num_cells)
      ),
      constants=tuple(
          tuple(
              table[first_cell - c_min + n, col][:, jnp.newaxis]
              for col in range(table.shape[1])
          )
          for n in range(num_cells)
      ),
  )


class HorizontalStencil(NamedTuple):""")
rep("""    lat_bounds: tuple[Array, Array] | None = None,
) -> HorizontalStencil:""","""    lat_bounds: tuple[Array, Array] | None = None,
    lat_window: CellWindow | None = None,
) -> HorizontalStencil:""")
rep("""  (indices, weights, cells, fractions) belongs to the clamped query.
  \"\"\"
  offsets""","""  (indices, weights, cells, fractions) belongs to the clamped query.
  `lat_window` (from `latitude_cell_window`) optionally restricts the TPU cell
  lookup to the cells the clamp allows, which gives the same result.
  \"\"\"
  offsets""")
a=s.index("  if is_tpu and phi_extended.size <= ONE_HOT_LOOKUP_MAX_NODES:\n    n_starts"); b=s.index("  else:\n    phi_ext_jax = jnp.asarray(phi_extended, dtype=phi.dtype)")
s=s[:a]+"""  if is_tpu and (
      lat_window is not None or phi_extended.size <= ONE_HOT_LOOKUP_MAX_NODES
  ):
    if lat_window is not None:
      packed = _lookup_cells(phi, lat_window)
    else:
      thresholds = jnp.asarray(
          phi_extended[c_min + 1 : c_max + 1], dtype=phi.dtype
      )
      oh_lat = _tpu_step_diff_one_hot(phi, thresholds, phi.dtype)
      table = _latitude_cell_table(
          phi_extended, order, include_linear_fractions, phi.dtype
      )
      packed = jnp.moveaxis(
          jnp.dot(
              oh_lat,
              jnp.asarray(table, dtype=phi.dtype),
              precision=jax_numpy_utils.resolve_dot_precision(
                  None, oh_lat, oh_lat, lhs_exact_in_bf16=True
              ),
          ),
          -1,
          0,
      )
    if order == 'linear':
      frac = (phi - packed[0]) * packed[1]
      lat_cell = jnp.rint(packed[2]).astype(jnp.int32)
      lat_indices = (lat_cell, lat_cell + 1)
      lat_weights = (1.0 - frac, frac)
      if include_linear_fractions:
        alpha_lat = frac
    else:
      d0 = phi - packed[0]
      d1 = phi - packed[1]
      d2 = phi - packed[2]
      d3 = phi - packed[3]
      lat_weights = (
          d1 * d2 * d3 * packed[4],
          d0 * d2 * d3 * packed[5],
          d0 * d1 * d3 * packed[6],
          d0 * d1 * d2 * packed[7],
      )
      lat_cell = jnp.rint(packed[8]).astype(jnp.int32)
      lat_indices = tuple(lat_cell + int(off) for off in offsets)
      if include_linear_fractions:
        alpha_lat = d1 * packed[9]
"""+s[b:]
# vertical
rep("""def vertical_stencil(
""","""def _vertical_cell_table(
    sigma_nodes: jax.Array, vertical_order: Literal['linear', 'cubic']
) -> jax.Array:
  \"\"\"Constants of the vertical stencil, one row per cell.

  The columns are (lower node, 1 / cell width, cell index) for 'linear' and
  (four nodes, four reciprocal Lagrange denominators, cell index, lower node,
  1 / cell width) for 'cubic' order, whose stencil is shifted to stay on the
  axis in the first and last cell.
  \"\"\"
  num_levels = sigma_nodes.shape[0]
  cell_f = jnp.arange(num_levels - 1, dtype=sigma_nodes.dtype)
  inv_w = 1.0 / (sigma_nodes[1:] - sigma_nodes[:-1])
  if vertical_order == 'linear':
    return jnp.stack([sigma_nodes[:-1], inv_w, cell_f], axis=-1)
  nodes_cols = [
      jnp.concatenate(
          [
              sigma_nodes[a : a + 1],
              sigma_nodes[a : num_levels - 3 + a],
              sigma_nodes[num_levels - 4 + a : num_levels - 3 + a],
          ],
          axis=0,
      )
      for a in range(4)
  ]
  inv_denoms = [
      1.0 / math.prod(nodes_cols[i] - nodes_cols[j] for j in range(4) if j != i)
      for i in range(4)
  ]
  return jnp.stack(
      [*nodes_cols, *inv_denoms, cell_f, sigma_nodes[:-1], inv_w], axis=-1
  )


def level_cell_windows(
    sigma_nodes: Array,
    vertical_order: Literal['linear', 'cubic'],
    query_levels: jax.Array,
    max_vertical_shift: int,
    dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array] | None:
  \"\"\"Edges and table rows of the cells each query level may reach.

  Args:
    sigma_nodes: increasing nodes.
    vertical_order: vertical interpolation order.
    query_levels: [q] arrival levels.
    max_vertical_shift: half-width S of the window (`level_clamp_bounds`).
    dtype: dtype of the query σ.

  Returns:
    `(edges, constants)` of shapes [q, n] and [q, n, columns] for the
    `n = min(2S + 1, cells)` candidate cells, to be sliced per query level
    into a `CellWindow` with `level_cell_window`; None where the one-hot
    lookup does not apply either.
  \"\"\"
  nodes = jnp.asarray(sigma_nodes, dtype=dtype)
  n_cells = nodes.shape[0] - 1
  if n_cells < 1 or (vertical_order == 'cubic' and n_cells < 3):
    return None
  shift = effective_window_shift(max_vertical_shift)
  num = min(2 * shift + 1, n_cells)
  first = jnp.clip(query_levels - shift, 0, n_cells - num)
  cells = first[:, jnp.newaxis] + jnp.arange(num, dtype=jnp.int32)
  return nodes[cells], _vertical_cell_table(nodes, vertical_order)[cells]


def level_cell_window(
    edges: jax.Array, constants: jax.Array, num_queries: int
) -> CellWindow:
  \"\"\"`CellWindow` of queries laid out [..., level * num_queries].

  Args:
    edges: [level, n] from `level_cell_windows`, for the levels of a block.
    constants: [level, n, columns], likewise.
    num_queries: queries per level on the last axis.
  \"\"\"
  levels, num, num_columns = constants.shape

  def expand(x: jax.Array) -> jax.Array:
    if levels == 1:
      return x[0]
    return jnp.broadcast_to(
        x[:, jnp.newaxis], (levels, num_queries)
    ).reshape(1, levels * num_queries)

  return CellWindow(
      edges=tuple(expand(edges[:, n]) for n in range(1, num)),
      constants=tuple(
          tuple(expand(constants[:, n, col]) for col in range(num_columns))
          for n in range(num)
      ),
  )


def vertical_stencil(
""")
rep("""    sigma_bounds: tuple[Array, Array] | None = None,
) -> VerticalStencil:""","""    sigma_bounds: tuple[Array, Array] | None = None,
    level_window: CellWindow | None = None,
) -> VerticalStencil:""")
rep("""  `is_tpu` selects the one-hot table lookup used on TPU (`targets_tpu`).
  \"\"\"""","""  `is_tpu` selects the one-hot table lookup used on TPU (`targets_tpu`);
  `level_window` (from `level_cell_window`) optionally restricts it to the
  cells the clamp allows, which gives the same result.
  \"\"\"""")
a=s.index("  if (\n      is_tpu\n      and (vertical_order == 'linear' or num_levels >= 4)"); b=s.index("    level_cell = jnp.rint(packed[..., 8]).astype(jnp.int32)")
s=s[:a]+"""  if (
      is_tpu
      and (vertical_order == 'linear' or num_levels >= 4)
      and (level_window is not None or num_levels <= ONE_HOT_LOOKUP_MAX_NODES)
  ):
    if level_window is not None:
      packed = _lookup_cells(sigma, level_window)
    else:
      oh_cell = _tpu_step_diff_one_hot(sigma, sigma_nodes[1:-1], sigma.dtype)
      table = _vertical_cell_table(sigma_nodes, vertical_order)
      packed = jnp.moveaxis(
          jnp.dot(
              oh_cell,
              table,
              precision=jax_numpy_utils.resolve_dot_precision(
                  None, oh_cell, table, lhs_exact_in_bf16=True
              ),
          ),
          -1,
          0,
      )
    if vertical_order == 'linear':
      fraction = (sigma - packed[0]) * packed[1]
      level_cell = jnp.rint(packed[2]).astype(jnp.int32)
      return VerticalStencil(
          indices=(level_cell, level_cell + 1),
          weights=(1.0 - fraction, fraction),
          bracket_offset=jnp.zeros_like(level_cell),
          cell=level_cell,
          linear_fraction=fraction if include_linear_fractions else None,
      )
    d0 = sigma - packed[0]
    d1 = sigma - packed[1]
    d2 = sigma - packed[2]
    d3 = sigma - packed[3]
    cubic_weights = (
        d1 * d2 * d3 * packed[4],
        d0 * d2 * d3 * packed[5],
        d0 * d1 * d3 * packed[6],
        d0 * d1 * d2 * packed[7],
    )
"""+s[b:]
rep("packed[..., 8]","packed[8]"); rep("fraction = (sigma - packed[..., 9]) * packed[..., 10]","fraction = (sigma - packed[9]) * packed[10]")
assert 'packed[...' not in s
open(p,'w').write(s)

p='dinosaur/semi_lagrangian_matmul.py'; s=open(p).read()
rep("""# TPU (8, 128) tiling of 32-bit arrays: the minor""","""# Whether the windowed kernels look up a query's cell on TPU among the few cells
# its window allows (`lagrange_interpolation.CellWindow`) instead of with
# one-hot products over every latitude row and level.
_TPU_WINDOW_LOOKUP = False

# TPU (8, 128) tiling of 32-bit arrays: the minor""")
rep("""def _gather_lat_with_halo(
    ""","""def _query_cell_windows(
    grid: spherical_harmonic.Grid,
    order: str,
    win_lat_start: jax.Array,
    w_lat_size: int,
    dtype: jnp.dtype,
    include_linear_fractions: bool = False,
) -> lagrange_interpolation.CellWindow:
  \"\"\"Latitude cells whose stencils lie in each arrival row's window.\"\"\"
  halo = 0 if order == 'linear' else 1  # stencil rows below the cell
  return lagrange_interpolation.latitude_cell_window(
      grid,
      order,
      win_lat_start + halo,
      w_lat_size - 1 - 2 * halo,
      dtype,
      include_linear_fractions=include_linear_fractions,
  )


def _gather_lat_with_halo(
    """)
rep("""      lat_bounds=ops.lat_bounds_t,
  )
""","""      lat_bounds=ops.lat_bounds_t,
      lat_window=ops.lat_cells,
  )
""")
rep("""      include_linear_fractions=separate_trilinear,
      sigma_bounds=sigma_bounds_s,
  )

  k_glob""","""      include_linear_fractions=separate_trilinear,
      sigma_bounds=sigma_bounds_s,
      level_window=(
          None
          if ops.level_cells is None
          else lagrange_interpolation.level_cell_window(
              *(
                  lax.dynamic_slice_in_dim(x, k0_s, b_len, axis=0)
                  for x in ops.level_cells
              ),
              nx_loc,
          )
      ),
  )

  k_glob""")
rep("""    dot_prec_rhs_binary: dot precision for products whose right""","""    lat_cells: candidate latitude cells per arrival row, or None to look the
      cells up among all rows.
    level_cells: candidate cells per query level (padded to whole blocks), as
      returned by `level_cell_windows`, or None.
    dot_prec_rhs_binary: dot precision for products whose right""")
rep("""  dot_prec_rhs_binary: jax.lax.PrecisionLike
  dot_prec_f32""","""  lat_cells: lagrange_interpolation.CellWindow | None
  level_cells: tuple[jax.Array, jax.Array] | None
  dot_prec_rhs_binary: jax.lax.PrecisionLike
  dot_prec_f32""")
rep("""  # Queries are pre-transposed once, outside every `lax.scan`, and laid out
""","""  lat_cells = None
  level_cells = None
  if _TPU_WINDOW_LOOKUP and plan.is_tpu:
    lat_cells = _query_cell_windows(
        grid,
        plan.order,
        win_lat_start,
        plan.w_lat_size,
        sin_lat_q.dtype,
        plan.need_separate_trilinear,
    )
    level_cells = lagrange_interpolation.level_cell_windows(
        sigma_nodes,
        plan.vertical_order,
        k_offset + _padded_levels(plan.l_q_loc, plan.block_levels),
        spec.max_vertical_shift,
        sigma_q.dtype,
    )

  # Queries are pre-transposed once, outside every `lax.scan`, and laid out
""")
rep("""      dot_prec_rhs_binary=_resolve_rhs_binary_dot_precision(
          f_buf""","""      lat_cells=lat_cells,
      level_cells=level_cells,
      dot_prec_rhs_binary=_resolve_rhs_binary_dot_precision(
          f_buf""")
rep("""def _scan_level_blocks(
""","""def _padded_levels(num_levels: int, b_len: int) -> np.ndarray:
  \"\"\"Query levels as `_scan_level_blocks` pads them, repeating the last.\"\"\"
  return np.minimum(
      np.arange(_round_to_multiple(num_levels, b_len), dtype=np.int32),
      num_levels - 1,
  )


def _scan_level_blocks(
""")
# fused kernel
rep("""  wind_lat, wind_mean, lon_precision =""","""  lat_cells = None
  c_cells = None
  b_cells = None
  if _TPU_WINDOW_LOOKUP and is_tpu:
    lat_cells = _query_cell_windows(
        grid, 'linear', win_lat_start, w_lat_size, sin_lat_q.dtype
    )
  wind_lat, wind_mean, lon_precision =""")
rep("""  w_z_c_blk = min(l_buf_c, min(l_src_c, w_z_c_size + b_len - 1))
""","""  if _TPU_WINDOW_LOOKUP and is_tpu:
    q_levels = _padded_levels(l_q_loc, b_len)
    c_cells, b_cells = (
        lagrange_interpolation.level_cell_windows(
            nodes, 'linear', q_levels, max_vertical_shift, sigma_q.dtype
        )
        for nodes in (centers, boundaries)
    )

  def _level_window(cells, k0):
    if cells is None:
      return None
    return lagrange_interpolation.level_cell_window(
        *(lax.dynamic_slice_in_dim(x, k0, b_len, axis=0) for x in cells),
        nx_loc,
    )

  w_z_c_blk = min(l_buf_c, min(l_src_c, w_z_c_size + b_len - 1))
""")
rep("""        grid, lon_s, sin_lat_s, 'linear', lat_bounds=lat_bounds_t
    )""","""        grid,
        lon_s,
        sin_lat_s,
        'linear',
        lat_bounds=lat_bounds_t,
        lat_window=lat_cells,
    )""")
rep("""        sigma_bounds=tuple(z_bounds_s[:2]),
""","""        sigma_bounds=tuple(z_bounds_s[:2]),
        level_window=_level_window(c_cells, k0_s),
""")
rep("""        sigma_bounds=tuple(z_bounds_s[2:]),
""","""        sigma_bounds=tuple(z_bounds_s[2:]),
        level_window=_level_window(b_cells, k0_s),
""")
open(p,'w').write(s)
