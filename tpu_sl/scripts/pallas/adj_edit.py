import sys
p=sys.argv[1]; s=open(p).read()
def rep(a,b,n=1):
  global s
  assert s.count(a)==n,(s.count(a),a); s=s.replace(a,b)
def cut(a,b,new):
  global s
  i=s.index(a); j=s.index(b,i); s=s[:i]+new+s[j:]
# --- static sources
rep('''  def channels(self, start: int, stop: int) -> _Source:
    return dataclasses.replace(
        self,
        values=self.values[start:stop],
        limited_start=min(max(self.limited_start - start, 0), stop - start),
    )

''','')
rep('''  table_columns: int
  order: str

''','''  table_columns: int
  order: str

  def slice_channels(self, start: int, stop: int) -> _KernelSource:
    limited_start = min(max(self.limited_start - start, 0), stop - start)
    return dataclasses.replace(
        self,
        channels=stop - start,
        limited_start=limited_start,
        has_reference=self.has_reference and limited_start < stop - start,
    )

''')
rep('''def _make_kernel(layout: _KernelLayout):
  """Returns the kernel body.
''','''def _make_kernels(layout: _KernelLayout):
  """Returns the bodies of the kernel and of its adjoint.
''')
rep('''  one arrival row, whose window is complete by then.
  """
''','''  one arrival row, whose window is complete by then.

  The adjoint kernel does the same steps. It has a second ring, for the
  cotangents of the source rows, to which every arrival row adds its part. A row
  is complete, and written, when it leaves the window.
  """
''')
cut("  def interpolate_source(\n","  num_axes = 2 + len(sources)",'''  def closest(value, count, other, other_count, choose):
    """Combined extremum, and the number of points where it is attained."""
    result = choose(value, other)
    count = jnp.where(value == result, count, 0.0) + jnp.where(
        other == result, other_count, 0.0
    )
    return result, count

  def loop_over_levels(g, scratch, m0, lat0, levels, num_lon):
    """Returns a function that sums over levels, rows and columns.

    Args:
      g: index of the source.
      scratch: references to the stencils.
      m0: level in the sublanes of the register.
      lat0: first row.
      levels: first level and number of levels.
      num_lon: number of columns.
    """

  def interpolate(g, refs, v, position, num_lon, channels, count_ties=False):
    """Interpolates a register of queries in some channels of a source.

    Returns:
      Per channel `(value,)`, or `(value, lower, upper)` if it is limited, with
      the number of points that attain either bound added if `count_ties`; then
      the bound reference at the departure level, and its derivative.
    """
    ring, reference, scratch = refs
    source = sources[g]
    limited = {c: c >= source.limited_start for c in channels}
    any_limited = any(limited.values())
    lon_w, lat_w, level_w, lon_c, lat_c, level_c = scratch[:6]
    zero = jnp.zeros(_REGISTER, jnp.float32)
    inf = jnp.full(_REGISTER, jnp.inf, jnp.float32)
    bounds = (inf, -inf) + ((zero, zero) if count_ties else ())
    initial = tuple(
        (zero,) + bounds if limited[c] else (zero,) for c in channels
    ) + ((zero, zero),)

    def update_bounds(old, new, inside):
      """Includes the bounds `new` where `inside`."""
      if not count_ties:
        return (
            jnp.where(inside, jnp.minimum(old[0], new[0]), old[0]),
            jnp.where(inside, jnp.maximum(old[1], new[1]), old[1]),
        )
      lo, num_lo = closest(old[0], old[2], new[0], new[2], jnp.minimum)
      hi, num_hi = closest(old[1], old[3], new[1], new[3], jnp.maximum)
      return tuple(
          jnp.where(inside, x, y) for x, y in zip((lo, hi, num_lo, num_hi), old)
      )

    def level_body(iz, acc):
      slot, there, back = source_level(source, position, iz)
      w_lon = [there(_load(lon_w, n)) for n in range(num_lon)]
      if any_limited:
        c_lon = [there(_load(lon_c, n)) > 0 for n in range(num_lon)]

      def row_body(ir, inner):
        w = there(_load(lat_w, ir))
        if any_limited:
          c_row = there(_load(lat_c, ir)) > 0
        result = []
        for i, c in enumerate(channels):
          base = source_register(g, position, ir, c, slot)
          ys = [_load(ring, base + n) for n in range(num_lon)]
          value = inner[i][0] + w * _sum([a * y for a, y in zip(w_lon, ys)])
          extrema = inner[i][1:]
          if limited[c]:
            for inside, y in zip(c_lon, ys):
              new = (y, y) + ((1.0, 1.0) if count_ties else ())
              extrema = update_bounds(extrema, new, inside & c_row)
          result.append((value,) + extrema)
        return tuple(result) + inner[-1:]

      inner = lax.fori_loop(0, position.num_lat, row_body, initial)
      w = _load(level_w, iz)
      shift = zero
      if any_limited:
        c_level = _load(level_c, iz) > 0
        if source.has_reference:
          shift = back(_load(reference, slot))
      result = []
      for i, c in enumerate(channels):
        value = acc[i][0] + w * back(inner[i][0])
        extrema = acc[i][1:]
        if limited[c]:
          new = [back(x) for x in inner[i][1:]]
          new[:2] = [x + shift for x in new[:2]]
          extrema = update_bounds(extrema, new, c_level)
        result.append((value,) + extrema)
      departure_shift, derivative = acc[-1]
      if source.has_reference:
        departure_shift = departure_shift + w * shift
        if count_ties:
          derivative = derivative + _load(scratch[8], iz) * shift
      return tuple(result) + ((departure_shift, derivative),)

    return lax.fori_loop(0, position.num_level, level_body, initial)

  def interpolate_source(g, refs, out, v, position):
    channels = range(sources[g].channels)

    def nest(num_lon):
      def run():
        *acc, (shift, _) = interpolate(g, refs, v, position, num_lon, channels)
        for c in channels:
          value, *bounds = acc[c]
          if bounds:
            value = jnp.minimum(jnp.maximum(value + shift, bounds[0]), bounds[1])
            value = value - shift
          _store(out, (offsets[g] + c) * lift.registers + v, value)

      return run

    switch_columns(position.case, nest)

  def pull_back_source(g, refs, ring_ct, out_ct, query_cts, v, position):
    """Adds the cotangents of a register of outputs to those of the inputs."""
    ring, _, scratch = refs
    source = sources[g]
    channels = range(source.channels)
    lon_w, lat_w, level_w, lon_c, lat_c, level_c = scratch[:6]
    lon_d, lat_d, level_d = scratch[6:]
    limited = range(source.limited_start, source.channels)
    zero = jnp.zeros(_REGISTER, jnp.float32)

    def nest(num_lon):
      def run():
        cts = [
            _load(out_ct, (offsets[g] + c) * lift.registers + v)
            for c in channels
        ]
        d_level = zero
        bounds = {}
        if limited:
          # Clipped values are those of the points that attain the bound.
          *acc, (shift, d_shift) = interpolate(
              g, refs, v, position, num_lon, limited, count_ties=True
          )
          for i, c in enumerate(limited):
            value, lo, hi, num_lo, num_hi = acc[i]
            below = value + shift < lo
            above = value + shift > hi
            bounds[c] = [
                (lo, jnp.where(below, cts[c] / jnp.maximum(num_lo, 1.0), 0.0)),
                (hi, jnp.where(above, cts[c] / jnp.maximum(num_hi, 1.0), 0.0)),
            ]
            d_level = d_level - jnp.where(below | above, cts[c] * d_shift, 0.0)
            cts[c] = jnp.where(below | above, 0.0, cts[c])

        def level_body(iz, acc):
          slot, there, back = source_level(source, position, iz)
          w_lon = [there(_load(lon_w, n)) for n in range(num_lon)]
          d_lon = [there(_load(lon_d, n)) for n in range(num_lon)]
          w_level = _load(level_w, iz)
          source_cts = [there(ct) for ct in cts]
          weighted_cts = [there(w_level * ct) for ct in cts]
          if limited:
            c_lon = [there(_load(lon_c, n)) > 0 for n in range(num_lon)]
            c_level = _load(level_c, iz) > 0
            shift = 0.0
            if source.has_reference:
              shift = _load(refs[1], slot)
            source_bounds = {
                c: [
                    (there(x), there(jnp.where(c_level, ct, 0.0)))
                    for x, ct in bounds[c]
                ]
                for c in limited
            }

          def row_body(ir, inner):
            w = there(_load(lat_w, ir))
            d = there(_load(lat_d, ir))
            if limited:
              c_row = there(_load(lat_c, ir)) > 0
            products = [zero] * num_lon
            for c in channels:
              base = source_register(g, position, ir, c, slot)
              for n in range(num_lon):
                y = _load(ring, base + n)
                products[n] = products[n] + source_cts[c] * y
                ct = w * w_lon[n] * weighted_cts[c]
                if c in limited:
                  inside = c_lon[n] & c_row
                  for x, bound_ct in source_bounds[c]:
                    ct = ct + jnp.where(inside & (y + shift == x), bound_ct, 0.0)
                _store(ring_ct, base + n, _load(ring_ct, base + n) + ct)
            along = _sum([a * y for a, y in zip(w_lon, products)])
            across = _sum([a * y for a, y in zip(d_lon, products)])
            return (
                inner[0] + w * across,
                inner[1] + d * along,
                inner[2] + w * along,
            )

          inner = lax.fori_loop(
              0, position.num_lat, row_body, (zero, zero, zero)
          )
          by_lon, by_lat, total = [back(x) for x in inner]
          return (
              acc[0] + w_level * by_lon,
              acc[1] + w_level * by_lat,
              acc[2] + _load(level_d, iz) * total,
          )

        acc = lax.fori_loop(
            0, position.num_level, level_body, (zero, zero, d_level)
        )
        for ref, x in zip(query_cts, acc):
          _store(ref, v, x if g == 0 else _load(ref, v) + x)

      return run

    switch_columns(position.case, nest)

  def switch_columns(case, nest):
    if len(counts) == 1:
      nest(counts[0])()
    else:
      lax.switch(case, [nest(n) for n in counts])

  def source_register(g, position, ir, channel, slot):
    """Ring register of the first column of a row, channel and level."""
    row = (position.row + ir) & (layout.ring_rows - 1)
    return ring_register(row, offsets[g] + channel, slot, position.column)

  def source_level(source, position, iz):
    """Where to find the source level `iz` of the window of each sublane.

    Returns:
      The level in the ring, and functions that bring the sublanes of the queries
      into the order of the source, and back.
    """
    # Range of the sublane shifts `(m0 + level offset) // M`.
    reach = layout.level_shift + _stencil_size(source.order) + 1
    low, high = -((reach + num_m - 1) // num_m), (num_m - 1 + reach) // num_m
    m = position.level + iz
    wraps = low + _sum(
        [(m >= num_m * n).astype(jnp.int32) for n in range(low + 1, high + 1)]
    )
    slot = m - num_m * wraps
    if source.extra_level:
      slot = jnp.where((slot == 0) & (wraps > 0), num_m, slot)
    there = lambda x: pltpu.roll(x, wraps & 7, 0)
    back = lambda x: pltpu.roll(x, -wraps & 7, 0)
    return slot, there, back

''')
# remove leftover stub
cut("  def loop_over_levels(","  def interpolate(g, refs",'')
cut("  def store_stencil(","  def load_range(",'''  def store_stencil(refs, index, start, cell, weights, derivatives=()):
    """Stores a stencil and the range of its first position in the register."""
    stencils, ranges = refs
    values = [start, cell, *weights, *derivatives]
    for n, value in enumerate(values):
      value = jnp.broadcast_to(value, _REGISTER).astype(jnp.float32)
      _store(stencils, index * _STENCIL_REGISTERS + n, value)
    # Going through memory spares a wait for every number the vector unit gives.
    start = start.astype(jnp.float32)
    for n, value in enumerate([-start, start]):
      value = jnp.max(value, axis=0, keepdims=True)
      value = jnp.max(value, axis=1, keepdims=True)
      at = pl.ds(index * 2 + n, 1)
      ranges[at, :] = jnp.broadcast_to(value, (1, _LANES))

''')
cut("  def spread_stencil(","  def kernel(*refs):",'''  def spread_stencil(refs, stencils, index, first, count, size, is_limited):
    """Writes the weights (and derivatives) of all positions in the range."""
    weights_ref, cells_ref, *derivatives_ref = refs
    index *= _STENCIL_REGISTERS
    start, cell = [_load(stencils, index + n) for n in range(2)]
    start = start - first.astype(jnp.float32)
    load = lambda k: [_load(stencils, index + k + n) for n in range(size)]
    cells_ref = cells_ref if is_limited else None
    put_weights(weights_ref, start, load(2), count, cell, cells_ref)
    for ref in derivatives_ref:
      put_weights(ref, start, load(2 + size), count)

  def compute_stencils(refs, v, index, with_derivatives):
    """Computes the stencils of the queries of register `v`."""
    queries, lat_table, vertical, _, *stencil_refs = refs
    lon, lat, sigma = [_load(x, v) for x in queries]
    below = _below(order)

    def store(index, function, x):
      if with_derivatives:
        weights, derivatives, (start, cell) = jax.jvp(
            function, (x,), (jnp.ones_like(x),), has_aux=True
        )
      else:
        weights, (start, cell) = function(x)
        derivatives = ()
      store_stencil(stencil_refs, index, start, cell, weights, derivatives)

    def longitude_stencil(lon):
      # Clamped to the cells [-lon_shift, lon_shift - 1].
      limit = float(layout.lon_shift)
      lon = jnp.where(jnp.abs(lon) > limit, jnp.sign(lon) * limit, lon)
      cell = jnp.minimum(jnp.floor(lon), limit - 1)
      weights = lagrange_interpolation.uniform_lagrange_weights(
          lon - cell, order
      )
      return weights, (cell - below, below)

    def latitude_stencil(lat):
      columns = [lat_table[0, n] for n in range(layout.lat_table_columns)]
      cell, weights = lagrange_interpolation.windowed_latitude_stencil(
          lat, _unpack_window(columns, _num_constants(order)), order
      )
      return weights, (cell - below, below)

    store(index, longitude_stencil, lon)
    store(index + 1, latitude_stencil, lat)
    for g, source in enumerate(sources):
      columns = [
          _load(vertical[g][0], v // num_p * source.table_columns + n)
          for n in range(source.table_columns)
      ]
      lower, upper, *columns, level = columns

      def vertical_stencil(sigma):
        stencil = lagrange_interpolation.windowed_vertical_stencil(
            jnp.minimum(jnp.maximum(sigma, lower), upper),  # pylint: disable=cell-var-from-loop
            _unpack_window(  # pylint: disable=cell-var-from-loop
                columns, _num_constants(source.order, vertical=True)
            ),
            source.num_nodes,  # pylint: disable=cell-var-from-loop
            source.order,  # pylint: disable=cell-var-from-loop
        )
        start = stencil.indices[0] - level.astype(jnp.int32)  # pylint: disable=cell-var-from-loop
        return stencil.weights, (start, stencil.bracket_offset)

      store(index + 2 + g, vertical_stencil, sigma)

  def visit_register(step, refs, v, index, visit):
    """Calls `visit(g, refs, position)` for every source of a register."""
    _, _, vertical, (ring, scratch), stencils, ranges = refs
    lon_refs, lat_refs, level_refs = [scratch[n::3] for n in range(3)]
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
    spread_stencil(lon_refs, stencils, index, lon0, count, size, any_limited)
    lat0, num_lat = load_range(ranges, index + 1, size)
    spread_stencil(
        lat_refs, stencils, index + 1, lat0, num_lat, size, any_limited
    )
    # Ring row of stencil row 0 of the arrival row.
    row = step - (layout.window_rows - 1) + layout.lat_shift + _below(order)

    for g, source in enumerate(sources):
      level_size = _stencil_size(source.order)
      level0, num_level = load_range(ranges, index + 2 + g, level_size)
      spread_stencil(
          level_refs,
          stencils,
          index + 2 + g,
          level0,
          num_level,
          level_size,
          source.limited_start < source.channels,
      )
      position = _Position(
          row=row + lat0,
          num_lat=num_lat,
          level=m + level0,
          num_level=num_level,
          column=p + lon0,
          case=case,
      )
      visit(g, (ring, vertical[g][1], scratch), position)

  def visit_registers(step, refs, visit, with_derivatives=False):
    """Calls `visit(v, g, refs, position)` for every register and source."""
    for first in range(0, lift.registers, _BATCH):
      batch = range(first, min(first + _BATCH, lift.registers))
      for v in batch:
        compute_stencils(refs, v, (v - first) * num_axes, with_derivatives)
      for v in batch:
        visit_register(
            step, refs, v, (v - first) * num_axes, functools.partial(visit, v)
        )

  def is_filling(step):
    """Whether the window of an arrival row is still incomplete."""
    ranges = [
        (start, start + layout.window_rows - 1) for start in layout.segment_steps
    ]
    inside = [(step >= start) & (step < stop) for start, stop in ranges]
    return functools.reduce(jnp.logical_or, inside)

  def parse(refs):
    """Splits the references that both kernels have."""
    refs = list(refs)
    take = lambda n: [refs.pop(0) for _ in range(n)]
    fields = take(len(sources))
    queries = take(3)
    (lat_table,) = take(1)
    vertical = []
    for source in sources:
      (level_table,) = take(1)
      (reference,) = take(1) if source.has_reference else (None,)
      vertical.append((level_table, reference))
    return fields, (queries, lat_table, vertical), refs

''')
cut("  def kernel(*refs):","def _run_kernel(",'''  def kernel(*refs):
    fields, inputs, (out, ring, stencils, ranges, *scratch) = parse(refs)
    step = pl.program_id(0)
    ingest(fields, ring, step)

    @pl.when(~is_filling(step))
    def _():
      visit_registers(
          step,
          (*inputs, (ring, scratch), stencils, ranges),
          lambda v, g, refs, position: interpolate_source(
              g, refs, out, v, position
          ),
      )

  def start_row(ring_ct, step):
    row = step & (layout.ring_rows - 1)
    zero = jnp.zeros(_REGISTER, jnp.float32)
    for n in range(layout.ring_registers(total) // layout.ring_rows):
      register = ring_register(row, 0, 0, first_column) + n
      _store(ring_ct, register, zero)

  def finish_row(ring_ct, field_cts, step):
    """The transpose of `ingest`, for the row that leaves the window."""
    row = (step - (layout.window_rows - 1)) & (layout.ring_rows - 1)
    lane = lax.broadcasted_iota(jnp.int32, _REGISTER, 1)
    for g, source in enumerate(sources):
      ms = num_m + source.extra_level
      for c in range(source.channels):
        for m in range(ms):
          for p in range(num_p):
            parts = []
            for column in range(first_column, first_column + num_columns):
              if column % num_p == p:
                y = _load(ring_ct, ring_register(row, offsets[g] + c, m, column))
                shift = (column - p) // num_p
                parts.append(_shift_lanes(y, -shift, lift.lanes))
            ct = _sum(parts)
            if lift.lanes < _LANES:
              ct = jnp.where(lane < lift.lanes, ct, 0.0)
            _store(field_cts[g], (c * ms + m) * num_p + p, ct)

  def adjoint_kernel(*refs):
    fields, inputs, refs = parse(refs)
    out_ct, *refs = refs
    field_cts, refs = refs[: len(sources)], refs[len(sources) :]
    query_cts, refs = refs[:3], refs[3:]
    ring, stencils, ranges, *scratch = refs
    ring_ct = scratch.pop()
    step = pl.program_id(0)
    ingest(fields, ring, step)
    start_row(ring_ct, step)

    @pl.when(~is_filling(step) & (step < layout.num_steps))
    def _():
      visit_registers(
          step,
          (*inputs, (ring, scratch), stencils, ranges),
          lambda v, g, refs, position: pull_back_source(
              g, refs, ring_ct, out_ct, query_cts, v, position
          ),
          with_derivatives=True,
      )

    @pl.when(step >= layout.window_rows - 1)
    def _():
      finish_row(ring_ct, field_cts, step)

  return kernel, adjoint_kernel


def _channel_chunks(
    layout: _KernelLayout, num_rings: int
) -> list[list[tuple[int, int, int]]]:
  """Groups `(source, start, stop)` of channels whose scratch memory fits."""
  register = _SUBLANES * _LANES * 4
  sources = layout.sources
  stencils = _BATCH * (2 + len(sources)) * _STENCIL_REGISTERS * register
  ring = num_rings * layout.ring_registers(1) * register
  limit = max(1, (_SCRATCH_BYTES - stencils) // ring)
  if sum(s.channels for s in sources) <= limit:
    return [[(g, 0, s.channels) for g, s in enumerate(sources)]]
  return [
      [(g, c, min(c + limit, source.channels))]
      for g, source in enumerate(sources)
      for c in range(0, source.channels, limit)
  ]


def _call_kernel(inputs, layout: _KernelLayout, interpret: bool, out_ct=None):
  """Calls the kernel, or its adjoint if given a cotangent `out_ct`."""
  fields, queries, lat_table, vertical = inputs
  lift, window_rows = layout.lift, layout.window_rows
  num_rows = lat_table.shape[0]
  channels = sum(s.channels for s in layout.sources)

  def arrival_row(step):
    filled = [
        jnp.clip(step - start, 0, window_rows - 1)
        for start in layout.segment_steps
    ]
    return jnp.minimum(step - _sum(filled), num_rows - 1)

  source_row = lambda step: jnp.minimum(step, layout.num_steps - 1)
  finished_row = lambda step: jnp.maximum(step - (window_rows - 1), 0)
  constant = lambda step: 0

  def spec(x, index):
    shape = (None,) + x.shape[1:]
    return pl.BlockSpec(shape, lambda step: (index(step), 0, 0))

  args = [(x, source_row) for x in fields]
  args += [(x, arrival_row) for x in (*queries, lat_table)]
  args += [(x, constant) for x in jax.tree.leaves(vertical)]

  scratch = lambda n: pltpu.VMEM((n * _SUBLANES, _LANES), jnp.float32)
  ring = scratch(layout.ring_registers(channels))
  num_stencils = min(lift.registers, _BATCH) * (2 + len(layout.sources))
  scratch_shapes = [
      ring,
      scratch(num_stencils * _STENCIL_REGISTERS),
      pltpu.VMEM((num_stencils * 2, _LANES), jnp.float32),
  ]
  levels = 2 * layout.level_shift + 1 + 4 + 2
  stencil = [scratch(n) for n in (layout.window_columns, window_rows, levels)]

  as_struct = lambda x: jax.ShapeDtypeStruct(x.shape, jnp.float32)
  kernel, adjoint_kernel = _make_kernels(layout)
  if out_ct is None:
    shape = (num_rows, channels * lift.registers * _SUBLANES, _LANES)
    out = jax.ShapeDtypeStruct(shape, jnp.float32)
    out_specs = spec(out, arrival_row)
    num_steps = layout.num_steps
    scratch_shapes += stencil * 2
  else:
    kernel = adjoint_kernel
    args.append((out_ct, arrival_row))
    out = tuple(as_struct(x) for x in (*fields, *queries))
    indices = [finished_row] * len(fields) + [arrival_row] * len(queries)
    out_specs = tuple(spec(x, index) for x, index in zip(out, indices))
    num_steps = layout.num_steps + window_rows - 1
    scratch_shapes += stencil * 3 + [ring]
  return pl.pallas_call(
      kernel,
      grid=(num_steps,),
      in_specs=[spec(x, index) for x, index in args],
      out_specs=out_specs,
      out_shape=out,
      scratch_shapes=scratch_shapes,
      interpret=interpret,
  )(*(x for x, _ in args))


def _interpolate_lifted(
    fields, queries, tables, layout: _KernelLayout, interpret: bool
):
  """The kernel's output, with the adjoint kernel as its derivative.

  Args:
    fields: per source, [step, channel * registers * 8, 128] rows.
    queries: the lifted `_Queries`.
    tables: the `_latitude_table` and per source the lifted `_level_table` and
      bound reference (or None). They are taken as constant.
    layout: static geometry of the kernel.
    interpret: whether to run the Pallas interpreter.

  Returns:
    [row, channel * registers * 8, 128] values.
  """
  ends = np.cumsum([0] + [s.channels for s in layout.sources])

  def chunks(fields, queries, tables, num_rings):
    """Yields channel groups, and the inputs and layout of the kernel."""
    lat_table, vertical = tables
    for chunk in _channel_chunks(layout, num_rings):
      statics = [
          layout.sources[g].slice_channels(start, stop)
          for g, start, stop in chunk
      ]
      slices = []
      for g, start, stop in chunk:
        size = fields[g].shape[1] // layout.sources[g].channels
        slices.append(slice(start * size, stop * size))
      chunk_vertical = [
          (vertical[g][0], vertical[g][1] if s.has_reference else None)
          for (g, _, _), s in zip(chunk, statics)
      ]
      values = [fields[g][:, at] for (g, _, _), at in zip(chunk, slices)]
      yield (
          chunk,
          (values, queries, lat_table, chunk_vertical),
          dataclasses.replace(layout, sources=tuple(statics)),
      )

  @jax.custom_vjp
  def function(*args):
    results = [
        _call_kernel(inputs, chunk_layout, interpret)
        for _, inputs, chunk_layout in chunks(*args, num_rings=1)
    ]
    return jnp.concatenate(results, axis=1)

  def forward(*args):
    return function(*args), args

  def backward(args, out_ct):
    fields, queries, _ = args
    size = layout.lift.registers * _SUBLANES
    field_cts = [[] for _ in fields]
    query_cts = []
    for chunk, inputs, chunk_layout in chunks(*args, num_rings=2):
      first = ends[chunk[0][0]] + chunk[0][1]
      channels = sum(s.channels for s in chunk_layout.sources)
      cts = _call_kernel(
          inputs,
          chunk_layout,
          interpret,
          out_ct[:, first * size : (first + channels) * size],
      )
      for (g, _, _), ct in zip(chunk, cts):
        field_cts[g].append(ct)
      query_cts.append(cts[len(chunk) :])
    return (
        [jnp.concatenate(x, axis=1) for x in field_cts],
        type(queries)(*(_sum(x) for x in zip(*query_cts))),
        None,  # The tables are constant.
    )

  function.defvjp(forward, backward)
  return function(fields, queries, tables)


''')
# --- run kernel: only lifting
rep('''  registers = lift.registers
  window_rows = layout.window_rows
  num_steps = num_rows + len(layout.segments) * (window_rows - 1)

''','')
rep("reshape(num_steps, -1, _LANES)","reshape(\n        layout.num_steps, -1, _LANES\n    )")
cut("  def arrival_row(step):\n    filled = [\n        jnp.clip(step - start, 0, window_rows - 1)\n        for start in layout.segment_steps\n    ]\n    return step - _sum(filled)\n","  ends = np.cumsum([s.channels for s in layout.sources])",'''  vertical = []
  for source, static in zip(sources, layout.sources):
    table = _level_table(source, block.levels, layout.level_shift, jnp.float32)
    reference = None
    if static.has_reference:
      reference = lift_levels(source.reference[block.levels, jnp.newaxis])
    vertical.append((lift_levels(table), reference))
  tables = (lat_table[:, jnp.newaxis], vertical)
  result = _interpolate_lifted(
      [lift_source(s) for s in sources],
      queries,
      jax.tree.map(lax.stop_gradient, tables),
      layout,
      interpret,
  )
  channels = sum(s.channels for s in layout.sources)
  result = lift.inverse(result.reshape(num_rows, channels, -1, _LANES))
  result = result.transpose(2, 0, 1, 3)  # [channel, level, row, lon]
''')
rep('''  @property
  def first_column(self) -> int:''','''  @property
  def num_steps(self) -> int:
    return self.segments[-1].stop + len(self.segments) * (self.window_rows - 1)

  @property
  def first_column(self) -> int:''')
rep('''def _shift_lanes(y''','''def _store(ref, register, value):
  ref[pl.ds(register * _SUBLANES, _SUBLANES), :] = value


def _shift_lanes(y''')
rep('''def _load(ref, register):''','''class _Position(NamedTuple):
  """What the queries of a register reach.

  Attributes:
    row: first row, in the ring.
    num_lat: number of rows.
    level: first level, relative to the sublane's register `m = 0`.
    num_level: number of levels.
    column: first column.
    case: index in `column_counts` of the number of columns.
  """

  row: jax.Array
  num_lat: jax.Array
  level: jax.Array
  num_level: jax.Array
  column: jax.Array
  case: jax.Array


def _load(ref, register):''')
rep('''# Registers to store a stencil: first position, cell and up to 4 weights.
_STENCIL_REGISTERS = 6
''','''# Registers to store a stencil: first position, cell, and up to 4 weights and
# their derivatives.
_STENCIL_REGISTERS = 10
''')
# --- interpolate_block
i=s.index("def _channel_chunks(\n    sources: Seq"); j=s.index("def _interpolate_block("); s=s[:i]+s[j:]
rep('''  layout = functools.partial(
      _KernelLayout,
      lift=lift,
''','''  layout = _KernelLayout(
      sources=tuple(
          _KernelSource(
              channels=s.num_channels,
              limited_start=s.limited_start,
              has_reference=(
                  s.reference is not None and s.limited_start < s.num_channels
              ),
              extra_level=s.values.shape[1] > lift.m * _SUBLANES,
              num_nodes=s.nodes.shape[0],
              table_columns=_num_level_columns(s, level_shift),
              order=s.order,
          )
          for s in sources
      ),
      lift=lift,
''')
cut("  def static(source):\n","  return [\n      _to_thinned_order(",'''  results = _run_kernel(
      sources,
      _Queries(*(lift(x) for x in queries)),
      lat_table,
      layout,
      block,
      interpret=not lagrange_interpolation.targets_tpu(grid),
  )
''')
rep('''      _to_thinned_order(
          jnp.concatenate(p, axis=0), segments, inverse=True
      ).swapaxes(2, 3)
      for p in parts
''','''      _to_thinned_order(x, segments, inverse=True).swapaxes(2, 3)
      for x in results
''')
open(p,'w').write(s)
s=open(p).read()
rep("  num_rows = lat_table.shape[0]\n  def lift_source","  num_rows = lat_table.shape[0]\n\n  def lift_source")
rep("  return _with_matmul_gradient(function, reference_function)(*args)","  return function(*args)",2)
cut("def _with_matmul_gradient(","def _is_supported(","")
cut("def _matmul_arguments(","def _to_thinned_order(","")
s=s.replace("""  def reference_function(fields, lon, *args):
    lon, lon_stride = _matmul_arguments(grid, lon, max_lat_shift)
    return matmul(fields, lon, *args, lon_stride=lon_stride)

""","").replace("""  def reference_function(wind, sigma_dot, lon, *args):
    lon, lon_stride = _matmul_arguments(grid, lon, max_lat_shift)
    return matmul(wind, sigma_dot, lon, *args, lon_stride=lon_stride)

""","")
open(p,'w').write(s)
