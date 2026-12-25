import sys
p=sys.argv[1]; s=open(p).read()
def rep(a,b,n=1):
  global s
  assert s.count(a)==n,(s.count(a),a); s=s.replace(a,b)
i=s.index("  def write_stencil(refs, start"); j=s.index("  def kernel(*refs):")
s=s[:i]+'''  num_axes = 2 + len(sources)  # Longitude, latitude, and levels per source.

  def store_stencil(stencils, ranges, index, start, weights, cell):
    """Stores a stencil and the range of its first position in the register."""
    index *= _STENCIL_REGISTERS
    values = [start, cell, *weights]
    for n, value in enumerate(values):
      value = jnp.broadcast_to(value, _REGISTER).astype(jnp.float32)
      stencils[pl.ds((index + n) * _SUBLANES, _SUBLANES), :] = value
    # Going through memory spares a wait for every number the vector unit gives.
    start = start.astype(jnp.float32)
    for n, value in enumerate([-start, start]):
      value = jnp.max(value, axis=0, keepdims=True)
      value = jnp.max(value, axis=1, keepdims=True)
      at = pl.ds(index // _STENCIL_REGISTERS * 2 + n, 1)
      ranges[at, :] = jnp.broadcast_to(value, (1, _LANES))

  def load_range(ranges, index, size):
    """First position of the stencils of a register, and number of positions."""
    first = -ranges[index * 2, 0].astype(jnp.int32)
    return first, ranges[index * 2 + 1, 0].astype(jnp.int32) - first + size

  def spread_stencil(refs, stencils, index, first, count, size, is_limited):
    index *= _STENCIL_REGISTERS
    start, cell = [_load(stencils, index + n) for n in range(2)]
    put_weights(
        refs[0],
        start - first.astype(jnp.float32),
        [_load(stencils, index + 2 + n) for n in range(size)],
        count,
        cell,
        refs[1] if is_limited else None,
    )

  def compute_stencils(refs, v, index):
    """Computes the stencils of the queries of register `v`."""
    queries, lat_table, vertical, _, _, _, stencils, ranges = refs
    store = functools.partial(store_stencil, stencils, ranges)
    lon, lat, sigma = [_load(x, v) for x in queries]
    below = _below(order)

    # Clamped to the cells [-lon_shift, lon_shift - 1].
    limit = float(layout.lon_shift)
    lon = jnp.minimum(jnp.maximum(lon, -limit), limit)
    cell = jnp.minimum(jnp.floor(lon), limit - 1)
    weights = lagrange_interpolation.uniform_lagrange_weights(lon - cell, order)
    store(index, cell - below, weights, below)

    columns = [lat_table[0, n] for n in range(layout.lat_table_columns)]
    cell, weights = lagrange_interpolation.windowed_latitude_stencil(
        lat, _unpack_window(columns, _num_constants(order)), order
    )
    store(index + 1, cell - below, weights, below)

    for g, source in enumerate(sources):
      level_table, _ = vertical[g]
      columns = [
          _load(level_table, v // num_p * source.table_columns + n)
          for n in range(source.table_columns)
      ]
      lower, upper, *columns, level = columns
      stencil = lagrange_interpolation.windowed_vertical_stencil(
          jnp.minimum(jnp.maximum(sigma, lower), upper),
          _unpack_window(columns, _num_constants(source.order, vertical=True)),
          source.num_nodes,
          source.order,
      )
      store(
          index + 2 + g,
          stencil.indices[0] - level.astype(jnp.int32),
          stencil.weights,
          stencil.bracket_offset,
      )

  def interpolate_register(step, refs, v, index):
    """Interpolates the queries of register `v` in all channels."""
    _, _, vertical, ring, out, scratch, stencils, ranges = refs
    lon_w, lat_w, level_w, lon_c, lat_c, level_c = scratch
    any_limited = any(s.limited_start < s.channels for s in sources)
    m, p = divmod(v, num_p)

    lon0, num_lon = load_range(ranges, index, size)
    # Columns are taken `counts[case]` at a time, within the ring's.
    case, count = 0, counts[0]
    if len(counts) > 1:
      above = [num_lon > n for n in counts[:-1]]
      case = _sum([a.astype(jnp.int32) for a in above])
      count = counts[0] + _sum(
          [
              jnp.where(a, high - low, 0)
              for a, low, high in zip(above, counts, counts[1:])
          ]
      )
    lon0 = jnp.minimum(lon0, first_column + layout.window_columns - count)
    spread_stencil(
        (lon_w, lon_c), stencils, index, lon0, count, size, any_limited
    )
    lat0, num_lat = load_range(ranges, index + 1, size)
    spread_stencil(
        (lat_w, lat_c), stencils, index + 1, lat0, num_lat, size, any_limited
    )

    first_row = step - (layout.window_rows - 1)  # Of the window, in the ring.
    for g, source in enumerate(sources):
      level_size = _stencil_size(source.order)
      level0, num_level = load_range(ranges, index + 2 + g, level_size)
      spread_stencil(
          (level_w, level_c),
          stencils,
          index + 2 + g,
          level0,
          num_level,
          level_size,
          source.limited_start < source.channels,
      )
      interpolate_source(
          g,
          vertical[g][1],
          ring,
          out,
          scratch,
          v,
          m,
          p,
          # Ring row of stencil row 0 of an arrival row.
          first_row + layout.lat_shift + _below(order),
          (lat0, num_lat),
          (level0, num_level),
          lon0,
          case,
      )

'''+s[j:]
rep("""    scratch = take(6)
    step = pl""","""    scratch = take(6)
    (stencils, ranges) = take(2)
    step = pl""")
rep("""      refs = (queries, lat_table, vertical, ring, out, scratch)
      for m in range(num_m):
        for p in range(num_p):
          interpolate_register(step, refs, m, p)
""","""      refs = (
          queries,
          lat_table,
          vertical,
          ring,
          out,
          scratch,
          stencils,
          ranges,
      )
      for first in range(0, lift.registers, _BATCH):
        batch = range(first, min(first + _BATCH, lift.registers))
        for v in batch:
          compute_stencils(refs, v, (v - first) * num_axes)
        for v in batch:
          interpolate_register(step, refs, v, (v - first) * num_axes)
""")
rep("""      + [scratch(n) for n in (columns, window_rows, levels)] * 2,
""","""      + [scratch(n) for n in (columns, window_rows, levels)] * 2
      + [
          scratch(num_stencils * _STENCIL_REGISTERS),
          pltpu.VMEM((num_stencils * 2, _LANES), jnp.float32),
      ],
""")
rep("""  levels = 2 * layout.level_shift + 1 + 4 + 2
""","""  levels = 2 * layout.level_shift + 1 + 4 + 2
  num_stencils = min(registers, _BATCH) * (2 + len(layout.sources))
""")
rep("""_SCRATCH_BYTES = 14 * 2**20
""","""_SCRATCH_BYTES = 14 * 2**20

# Number of registers of queries for which stencils are computed at a time.
_BATCH = 16

# Registers to store a stencil: first position, cell and up to 4 weights.
_STENCIL_REGISTERS = 6
""")
rep("limit = max(1, _SCRATCH_BYTES // (layout.ring_registers(1) * register))","""stencils = _BATCH * (2 + len(sources)) * _STENCIL_REGISTERS * register
  limit = max(
      1,
      (_SCRATCH_BYTES - stencils) // (layout.ring_registers(1) * register),
  )""")
open(p,'w').write(s)
