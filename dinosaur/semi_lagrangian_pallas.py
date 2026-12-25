# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pallas (TPU) implementation of semi-Lagrangian interpolation.

This is `method='pallas'` of the public API in `semi_lagrangian`: the same
interpolants and the same window clamps as `method='matmul'`, evaluated by a
custom kernel of elementwise multiply-adds instead of matrix products.

Layout. A TPU vector register holds 8 sublanes by 128 lanes. The kernel spreads
two axes over it in strides ("lifted" axes):

    longitude i = p + P * lane      (P = longitude_nodes / lanes in use)
    level     k = m + M * sublane   (M = levels / 8)

so that the register holding the queries `(m, p)` of an arrival row finds
their sources shifted by any number of levels, rows or longitudes in another
whole register, `(m + dk, p + di)`. Shifting never moves data between lanes,
except when a shifted `p` or `m` leaves its range and the register wraps
around by one lane or sublane. The lane wraps are slow, so they are done once
per source row, into columns `p` that extend `_max_lon_shift` cells to either
side; the sublane wraps are cheap and done on the fly.

Stencils. The kernel gets the queries and computes their stencils itself, with the
functions 'matmul' uses, from tables of the constants of the cells in each row's
and level's window.

Adaptive windows. A register's queries depart from nearby cells. The kernel only
loops over the cells between the first and last one they reach along each axis, so its cost follows the displacements that occur and not the size of
the window, which merely limits them.

Polar rows. The displacement in longitude cells is unbounded towards the poles,
so arrival rows near a pole are interpolated from thinned fields, of which only
every q-th longitude is kept (as in a reduced Gaussian grid; the arrival points
are not thinned). The spacing of the kept nodes stays below that at the equator
(`_segments`). A thinned row is repeated q times and its queries are ordered
such that the kernel, which is periodic in longitude, needs no special cases.
Zonal displacements are clamped to `_max_lon_shift` (kept) nodes, which the
other methods don't do; this is at least the distance to which they clamp
meridional displacements.

Reverse-mode derivatives are those of the 'matmul' implementation, which for this
purpose interpolates from the same thinned rows and clamps the longitudes like the
kernel: up to rounding it computes the same function (`_matmul_arguments`).
Forward-mode differentiation is not supported.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import functools
import math
from typing import Literal, NamedTuple

from dinosaur import lagrange_interpolation
from dinosaur import semi_lagrangian_matmul
from dinosaur import spherical_harmonic
from dinosaur import typing
import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np

Array = typing.Array
P = jax.sharding.PartitionSpec

_LANES = 128
_SUBLANES = 8
_REGISTER = (_SUBLANES, _LANES)

# Minimum number of longitudes kept in a thinned row, relative to a row with the
# spacing of the equator.
_THINNED_RESOLUTION = 1.5

# On-chip scratch memory of one kernel call. The default limit for a kernel is
# 16 MiB on TPU v5e; channels that do not fit are interpolated in turn.
_SCRATCH_BYTES = 14 * 2**20

# Number of registers of queries for which stencils are computed at a time.
_BATCH = 16

# Registers to store a stencil: first position, cell and up to 4 weights.
_STENCIL_REGISTERS = 6

# The numbers of longitude columns the innermost loop is unrolled for.
_COLUMN_COUNTS = (4, 5, 6, 8, 12)


@dataclasses.dataclass(frozen=True, eq=False)
class _Source:
  """Channels on one set of vertical nodes.

  Attributes:
    values: [channel, level, longitude, latitude] fields.
    nodes: [level] vertical nodes.
    order: vertical interpolation order.
    limited_start: first channel the quasi-monotone limiter applies to.
    reference: [level] bound reference of the limiter, or None.
  """

  values: jax.Array
  nodes: jax.Array
  order: Literal['linear', 'cubic']
  limited_start: int
  reference: jax.Array | None = None

  @property
  def num_channels(self) -> int:
    return self.values.shape[0]

  def channels(self, start: int, stop: int) -> _Source:
    return dataclasses.replace(
        self,
        values=self.values[start:stop],
        limited_start=min(max(self.limited_start - start, 0), stop - start),
    )


@dataclasses.dataclass(frozen=True, eq=False)
class _Block:
  """The arrival rows and levels to interpolate: all of them, or a shard's.

  Attributes:
    segments: the arrival rows, numbered from the first one of the block.
    rows: [row] global latitude rows of the arrival rows.
    levels: [level] global levels of the arrival levels.
    row_origin: latitude row of the first row of the sources, relative to the
      first arrival row.
  """

  segments: tuple[_Segment, ...]
  rows: Array
  levels: Array
  row_origin: int


class _Queries(NamedTuple):
  """Departure points, arrays of shape [level, row, lon].

  Attributes:
    lon: displacement from the arrival longitude in kept longitudes, or rather
      from the last kept longitude before it.
    lat: latitude.
    sigma: vertical position.
  """

  lon: jax.Array
  lat: jax.Array
  sigma: jax.Array


def _stencil_size(order: str) -> int:
  return 2 if order == 'linear' else 4


def _below(order: str) -> int:
  """Number of stencil nodes below the bracketing cell."""
  return 0 if order == 'linear' else 1


def _round_up(x: int, multiple: int) -> int:
  return -(-x // multiple) * multiple


def _sum(xs):
  return functools.reduce(jnp.add, xs)


def _lon_displacement(
    grid: spherical_harmonic.Grid,
    lon: jax.Array,
    kept_lons: np.ndarray,
    arrival: np.ndarray,
) -> jax.Array:
  """Displacement of `lon`, the shortest way round, in kept longitudes.

  Args:
    grid: the horizontal grid.
    lon: query longitudes.
    kept_lons: number of longitudes kept in the sources of each query's row.
    arrival: last kept longitude before each query's arrival longitude.
  """
  first = float(grid.nodal_axes[0][0])
  per_radian = np.asarray(kept_lons / (2 * np.pi), lon.dtype)
  kept_lons = np.asarray(kept_lons, lon.dtype)
  cells = (lon - first) * per_radian - np.asarray(arrival, lon.dtype)
  return cells - kept_lons * jnp.round(cells / kept_lons)


def _latitude_table(
    grid: spherical_harmonic.Grid,
    order: str,
    rows: Array,
    shift: int,
    dtype: jnp.dtype,
) -> jax.Array:
  """[row, column] constants of the cells in the windows of arrival `rows`.

  The columns are those of a `CellWindow` (`_unpack_window`). Cells are numbered
  relative to the one that starts at the arrival row.
  """
  rows = rows + lagrange_interpolation.HALO_WIDTH
  window = lagrange_interpolation.latitude_cell_window(
      grid, order, rows - shift, 2 * shift + 1, dtype
  )
  columns = list(window.edges)
  for constants in window.constants:
    constants = list(constants)
    index = _cell_column(order)
    constants[index] = constants[index] - rows[:, jnp.newaxis]
    columns += constants
  return jnp.concatenate(columns, axis=1).astype(dtype)


def _level_table(
    source: _Source, levels: Array, shift: int, dtype: jnp.dtype
) -> jax.Array:
  """[level, column] constants of the cells in the windows of arrival `levels`.

  The columns are the clamp bounds, those of a `CellWindow`, and the arrival
  level.
  """
  bounds = lagrange_interpolation.level_clamp_bounds(
      source.nodes, source.nodes.shape[0], shift, dtype
  )
  edges, constants = lagrange_interpolation.level_cell_windows(
      source.nodes, source.order, levels, shift, dtype
  )
  columns = [
      *(x[levels, jnp.newaxis] for x in bounds),
      edges[:, 1:],
      constants.reshape(constants.shape[0], -1),
      levels[:, jnp.newaxis],
  ]
  return jnp.concatenate([x.astype(dtype) for x in columns], axis=1)


def _num_level_columns(source: _Source, shift: int) -> int:
  num_cells = min(2 * shift + 1, source.nodes.shape[0] - 1)
  width = _num_constants(source.order, vertical=True)
  return 2 + num_cells - 1 + num_cells * width + 1


def _cell_column(order: str) -> int:
  """Column of the cell number in the tables of `lagrange_interpolation`."""
  return 2 if order == 'linear' else 8


def _num_constants(order: str, *, vertical: bool = False) -> int:
  """Number of constants per cell in the tables of `lagrange_interpolation`."""
  return 3 if order == 'linear' else 9 + 2 * vertical


def _unpack_window(columns: Sequence[jax.Array], width: int):
  """`CellWindow` with `width` constants per cell from the columns of a table."""
  num_cells = (len(columns) + 1) // (width + 1)
  constants = columns[num_cells - 1 :]
  return lagrange_interpolation.CellWindow(
      edges=tuple(columns[: num_cells - 1]),
      constants=tuple(
          tuple(constants[n * width : (n + 1) * width]) for n in range(num_cells)
      ),
  )


#  =============================================================================
#  The kernel.
#  =============================================================================


@dataclasses.dataclass(frozen=True)
class _Lift:
  """Placement of the level and longitude axes in registers.

  Attributes:
    num_levels: number of levels L.
    num_lons: number of longitudes N.
    m: levels per sublane, `ceil(L / 8)`.
    p: longitudes per lane; the first `N / p` lanes are in use.
  """

  num_levels: int
  num_lons: int
  m: int
  p: int

  @classmethod
  def create(cls, num_levels: int, num_lons: int) -> _Lift:
    p = -(-num_lons // _LANES)
    while num_lons % p:
      p += 1
    return cls(num_levels, num_lons, -(-num_levels // _SUBLANES), p)

  @property
  def lanes(self) -> int:
    return self.num_lons // self.p

  @property
  def registers(self) -> int:
    return self.m * self.p

  def __call__(self, x: jax.Array) -> jax.Array:
    """[level, ..., lon] -> [..., m * p * 8, 128], padded with edge values."""
    middle = x.shape[1:-1]
    n = len(middle)
    pad = self.m * _SUBLANES - x.shape[0]
    x = jnp.pad(x, [(0, pad)] + [(0, 0)] * (n + 1), mode='edge')
    x = x.reshape((_SUBLANES, self.m) + middle + (self.lanes, self.p))
    x = x.transpose(*range(2, n + 2), 1, n + 3, 0, n + 2)
    x = jnp.pad(
        x, [(0, 0)] * (n + 3) + [(0, _LANES - self.lanes)], mode='edge'
    )
    return x.reshape(middle + (self.registers * _SUBLANES, _LANES))

  def inverse(self, x: jax.Array) -> jax.Array:
    """[..., m * p * 8, 128] -> [level, ..., lon]."""
    middle = x.shape[:-2]
    n = len(middle)
    x = x.reshape(middle + (self.m, self.p, _SUBLANES, _LANES))
    x = x[..., : self.lanes].transpose(n + 2, n, *range(n), n + 3, n + 1)
    x = x.reshape((_SUBLANES * self.m,) + middle + (self.num_lons,))
    return x[: self.num_levels]


@dataclasses.dataclass(frozen=True)
class _KernelSource:
  """Static description of a `_Source` in the kernel.

  Attributes:
    channels: number of channels.
    limited_start: first limited channel.
    has_reference: whether the limiter has a bound reference.
    extra_level: whether the source has one level more than the registers. It
      takes sublane 0 of an additional register `m = M`, whose other
      sublanes repeat register `m = 0`.
    num_nodes: number of vertical nodes.
    table_columns: number of columns of the `_level_table`.
    order: vertical order.
  """

  channels: int
  limited_start: int
  has_reference: bool
  extra_level: bool
  num_nodes: int
  table_columns: int
  order: str


@dataclasses.dataclass(frozen=True)
class _Segment:
  """Arrival rows `[start, stop)`, whose sources keep `kept_lons` longitudes."""

  start: int
  stop: int
  kept_lons: int


@dataclasses.dataclass(frozen=True)
class _KernelLayout:
  """Static geometry of the kernel.

  Attributes:
    lift: register layout of the queries.
    sources: the sources.
    order: horizontal interpolation order.
    lat_shift: latitude window half-width.
    level_shift: vertical window half-width.
    lon_shift: displacement limit in longitude cells.
    segments: the arrival rows, by thinning of their sources.
  """

  lift: _Lift
  sources: tuple[_KernelSource, ...]
  order: str
  lat_shift: int
  level_shift: int
  lon_shift: int
  segments: tuple[_Segment, ...]

  @property
  def segment_steps(self) -> tuple[int, ...]:
    """First step of each segment."""
    return tuple(
        s.start + n * (self.window_rows - 1)
        for n, s in enumerate(self.segments)
    )

  @property
  def first_column(self) -> int:
    return -self.lon_shift - _below(self.order)

  @property
  def num_columns(self) -> int:
    """Longitude columns of an extended source row."""
    return self.lift.p + self.window_columns - 1

  @property
  def window_columns(self) -> int:
    """Largest number of columns the queries of a register can reach."""
    return 2 * self.lon_shift - 1 + _stencil_size(self.order)

  @property
  def window_rows(self) -> int:
    return 2 * self.lat_shift + _stencil_size(self.order)

  @property
  def ring_rows(self) -> int:
    """Source rows held in the ring: a power of two."""
    return 2 ** math.ceil(math.log2(self.window_rows))

  @property
  def lat_table_columns(self) -> int:
    num_cells = 2 * self.lat_shift + 1
    return num_cells - 1 + num_cells * _num_constants(self.order)

  @property
  def ring_levels(self) -> int:
    return self.lift.m + max(s.extra_level for s in self.sources)

  @property
  def column_counts(self) -> tuple[int, ...]:
    low, high = _stencil_size(self.order), self.window_columns
    return tuple(sorted({min(max(n, low), high) for n in _COLUMN_COUNTS} | {high}))

  def ring_registers(self, channels: int) -> int:
    return self.ring_rows * channels * self.ring_levels * self.num_columns


def _load(ref, register):
  return ref[pl.ds(register * _SUBLANES, _SUBLANES), :]


def _shift_lanes(y: jax.Array, shift: int, lanes: int) -> jax.Array:
  """`y[:, (lane + shift) % lanes]` for the first `lanes` lanes."""
  if shift == 0:
    return y
  rolled = pltpu.roll(y, -shift % _LANES, 1)
  if lanes == _LANES:
    return rolled
  wrap = -lanes if shift > 0 else lanes
  wrapped = pltpu.roll(y, -(shift + wrap) % _LANES, 1)
  lane = lax.broadcasted_iota(jnp.int32, _REGISTER, 1)
  inside = lane < lanes - shift if shift > 0 else lane >= -shift
  return jnp.where(inside, rolled, wrapped)


def _make_kernel(layout: _KernelLayout):
  """Returns the kernel body.

  The grid is one axis of steps, each of which puts one source row into the ring.
  The source rows of a segment are those of the windows of its arrival rows, in
  order. From step `window_rows - 1` of the segment on, a step then interpolates
  one arrival row, whose window is complete by then.
  """
  lift, order = layout.lift, layout.order
  num_m, num_p = lift.m, lift.p
  size = _stencil_size(order)
  first_column, num_columns = layout.first_column, layout.num_columns
  counts = layout.column_counts
  sources = layout.sources
  offsets = [sum(s.channels for s in sources[:g]) for g in range(len(sources))]
  total = sum(s.channels for s in sources)

  def ring_register(row, channel, m, column):
    index = ((row * total + channel) * layout.ring_levels + m) * num_columns
    return index + (column - first_column)

  def ingest(fields, ring, step):
    row = step & (layout.ring_rows - 1)
    for g, source in enumerate(sources):
      ms = num_m + source.extra_level
      for c in range(source.channels):
        for column in range(first_column, first_column + num_columns):
          p = column % num_p
          for m in range(ms):
            y = _load(fields[g], (c * ms + m) * num_p + p)
            y = _shift_lanes(y, (column - p) // num_p, lift.lanes)
            register = ring_register(row, offsets[g] + c, m, column)
            ring[pl.ds(register * _SUBLANES, _SUBLANES), :] = y

  def put_weights(ref, start, weights, count, cell=None, mask_ref=None):
    """Writes the weight, and cell membership, of each of `count` positions."""

    def body(t, _):
      at = pl.ds(t * _SUBLANES, _SUBLANES)
      ref[at, :] = _sum(
          [jnp.where(start + n == t, w, 0.0) for n, w in enumerate(weights)]
      )
      if mask_ref is not None:
        inside = (start + cell == t) | (start + cell + 1 == t)
        mask_ref[at, :] = jnp.where(inside, 1.0, 0.0)
      return _

    lax.fori_loop(0, count, body, 0)

  def interpolate_source(
      g, reference, ring, out, scratch, v, m0, p0, arrival, lats, levels, lon0, case
  ):
    source = sources[g]
    channels = range(source.channels)
    limited = [c >= source.limited_start for c in channels]
    any_limited = any(limited)
    lon_w, lat_w, level_w, lon_c, lat_c, level_c = scratch
    lat0, num_lat = lats
    level0, num_level = levels
    # Range of the sublane shifts `(m0 + level offset) // M`.
    reach = layout.level_shift + _stencil_size(source.order) + 1
    low, high = -((reach + num_m - 1) // num_m), (num_m - 1 + reach) // num_m
    zero = jnp.zeros(_REGISTER, jnp.float32)
    inf = jnp.full(_REGISTER, jnp.inf, jnp.float32)

    def initial():
      return tuple(
          (zero, inf, -inf) if limited[c] else (zero,) for c in channels
      ) + (zero,)  # The bound reference at the departure level.

    def nest(num_lon):
      def level_body(iz, acc):
        m = m0 + level0 + iz
        wraps = low + _sum(
            [(m >= num_m * n).astype(jnp.int32) for n in range(low + 1, high + 1)]
        )
        slot = m - num_m * wraps
        if source.extra_level:
          slot = jnp.where((slot == 0) & (wraps > 0), num_m, slot)
        # Contract rows and columns in the sublane order of the source.
        there = lambda x: pltpu.roll(x, wraps & 7, 0)  # pylint: disable=cell-var-from-loop
        back = lambda x: pltpu.roll(x, -wraps & 7, 0)  # pylint: disable=cell-var-from-loop
        w_lon = [there(_load(lon_w, n)) for n in range(num_lon)]
        if any_limited:
          c_lon = [there(_load(lon_c, n)) > 0 for n in range(num_lon)]

        def row_body(ir, inner):
          w = there(_load(lat_w, ir))
          if any_limited:
            c_row = there(_load(lat_c, ir)) > 0
          row = (arrival + lat0 + ir) & (layout.ring_rows - 1)
          result = []
          for c in channels:
            base = ring_register(row, offsets[g] + c, slot, p0 + lon0)
            ys = [_load(ring, base + n) for n in range(num_lon)]
            value = inner[c][0] + w * _sum([a * y for a, y in zip(w_lon, ys)])
            if limited[c]:
              lo, hi = inner[c][1:]
              for inside, y in zip(c_lon, ys):
                inside = inside & c_row
                lo = jnp.where(inside, jnp.minimum(lo, y), lo)
                hi = jnp.where(inside, jnp.maximum(hi, y), hi)
              result.append((value, lo, hi))
            else:
              result.append((value,))
          return tuple(result) + (zero,)

        inner = lax.fori_loop(0, num_lat, row_body, initial())
        w = _load(level_w, iz)
        result = []
        if any_limited:
          c_level = _load(level_c, iz) > 0
          shift = back(_load(reference, slot)) if source.has_reference else zero
        for c in channels:
          value = acc[c][0] + w * back(inner[c][0])
          if limited[c]:
            lo, hi = acc[c][1:]
            lo = jnp.where(
                c_level, jnp.minimum(lo, back(inner[c][1]) + shift), lo
            )
            hi = jnp.where(
                c_level, jnp.maximum(hi, back(inner[c][2]) + shift), hi
            )
            result.append((value, lo, hi))
          else:
            result.append((value,))
        if source.has_reference:
          return tuple(result) + (acc[-1] + w * shift,)
        return tuple(result) + (zero,)

      def run():
        acc = lax.fori_loop(0, num_level, level_body, initial())
        for c in channels:
          value = acc[c][0]
          if limited[c]:
            shift = acc[-1]
            value = jnp.minimum(jnp.maximum(value + shift, acc[c][1]), acc[c][2])
            value = value - shift
          register = (offsets[g] + c) * lift.registers + v
          out[pl.ds(register * _SUBLANES, _SUBLANES), :] = value

      return run

    if len(counts) == 1:
      nest(counts[0])()
    else:
      lax.switch(case, [nest(n) for n in counts])

  num_axes = 2 + len(sources)  # Longitude, latitude, and levels per source.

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

  def kernel(*refs):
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
    (out, ring) = take(2)
    scratch = take(6)
    (stencils, ranges) = take(2)
    step = pl.program_id(0)
    ingest(fields, ring, step)
    filling = functools.reduce(
        jnp.logical_or,
        [
            (step >= start) & (step < start + layout.window_rows - 1)
            for start in layout.segment_steps
        ],
    )

    @pl.when(~filling)
    def _():
      refs = (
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

  return kernel


def _run_kernel(
    sources: Sequence[_Source],
    queries: Sequence[jax.Array],
    lat_table: jax.Array,
    layout: _KernelLayout,
    block: _Block,
    interpret: bool,
) -> list[jax.Array]:
  """Interpolates all arrival rows, giving [channel, level, row, lon].

  Args:
    sources: the fields.
    queries: the lifted `_Queries`.
    lat_table: the `_latitude_table`.
    layout: static geometry of the kernel.
    block: the part of the grid to interpolate.
    interpret: whether to run the Pallas interpreter.
  """
  lift = layout.lift
  num_rows = lat_table.shape[0]
  registers = lift.registers
  window_rows = layout.window_rows
  num_steps = num_rows + len(layout.segments) * (window_rows - 1)

  def lift_source(source: _Source) -> jax.Array:
    """[step, channel * M * P * 8, 128]."""
    x = source.values.transpose(1, 0, 3, 2)  # [level, channel, row, lon]
    x = _source_steps(x, layout, block.row_origin)
    y = lift(x[: lift.m * _SUBLANES])
    shape = y.shape[:2]
    if x.shape[0] > lift.m * _SUBLANES:
      y = y.reshape(shape + (lift.m, lift.p, _SUBLANES, _LANES))
      last = x[-1].reshape(shape + (lift.lanes, lift.p, 1))
      last = last.transpose(0, 1, 3, 4, 2)
      last = jnp.pad(last, [(0, 0)] * 4 + [(0, _LANES - lift.lanes)])
      last = jnp.concatenate([last, y[:, :, 0, :, 1:]], axis=-2)
      y = jnp.concatenate([y, last[:, :, jnp.newaxis]], axis=2)
    return y.transpose(1, 0, *range(2, y.ndim)).reshape(num_steps, -1, _LANES)

  def lift_levels(x: jax.Array) -> jax.Array:
    """[level, column] -> [1, M * column * 8, 128], alike in all lanes."""
    level = np.arange(lift.m) + lift.m * np.arange(_SUBLANES)[:, np.newaxis]
    x = x[np.minimum(level, x.shape[0] - 1)]  # [sublane, m, column]
    x = x.transpose(1, 2, 0).reshape(1, -1, 1)
    return jnp.broadcast_to(x, x.shape[:-1] + (_LANES,))

  def arrival_row(step):
    filled = [
        jnp.clip(step - start, 0, window_rows - 1)
        for start in layout.segment_steps
    ]
    return step - _sum(filled)

  source_row = lambda step: step

  def spec(x, index):
    shape = (None,) + x.shape[1:]
    return pl.BlockSpec(shape, lambda step: (index(step), 0, 0))

  args, specs = [], []

  def add(x, index):
    args.append(x)
    specs.append(spec(x, index))

  for source in sources:
    add(lift_source(source), source_row)
  for x in queries:
    add(x, arrival_row)
  add(lat_table[:, jnp.newaxis], arrival_row)
  for source, static in zip(sources, layout.sources):
    table = _level_table(
        source, block.levels, layout.level_shift, jnp.float32
    )
    add(lift_levels(table), lambda step: 0)
    if static.has_reference:
      reference = source.reference[block.levels, jnp.newaxis]
      add(lift_levels(reference), lambda step: 0)

  channels = sum(s.channels for s in layout.sources)
  shape = (num_rows, channels * registers * _SUBLANES, _LANES)
  out = jax.ShapeDtypeStruct(shape, jnp.float32)
  scratch = lambda n: pltpu.VMEM((n * _SUBLANES, _LANES), jnp.float32)
  columns = layout.window_columns
  levels = 2 * layout.level_shift + 1 + 4 + 2
  num_stencils = min(registers, _BATCH) * (2 + len(layout.sources))
  result = pl.pallas_call(
      _make_kernel(layout),
      grid=(num_steps,),
      in_specs=specs,
      out_specs=spec(out, arrival_row),
      out_shape=out,
      scratch_shapes=[scratch(layout.ring_registers(channels))]
      + [scratch(n) for n in (columns, window_rows, levels)] * 2
      + [
          scratch(num_stencils * _STENCIL_REGISTERS),
          pltpu.VMEM((num_stencils * 2, _LANES), jnp.float32),
      ],
      interpret=interpret,
  )(*args)
  result = lift.inverse(result.reshape(num_rows, channels, -1, _LANES))
  result = result.transpose(2, 0, 1, 3)  # [channel, level, row, lon]
  ends = np.cumsum([s.channels for s in layout.sources])
  return [result[end - s.channels : end] for end, s in zip(ends, layout.sources)]


#  =============================================================================
#  Thinned rows.
#  =============================================================================


def _max_lon_shift(lat_shift: int) -> int:
  """Displacement limit in longitude cells, for a limit of `lat_shift` rows."""
  return max(min(4 * lat_shift, 8), 3 * lat_shift)


def _segments(
    grid: spherical_harmonic.Grid, lat_shift: int, lon_shift: int
) -> tuple[_Segment, ...]:
  """Divides the arrival rows by the number of longitudes to keep in sources.

  A displacement by the angle d from colatitude c changes the longitude by up to
  arcsin(sin(d) / sin(c)). Rows where `lon_shift` nodes don't cover that for a
  displacement by `lat_shift` rows are thinned, by powers of two, until they do
  or until the nodes reach all the way round. This much thinning is then also
  used for the following rows, as long as it resolves them well enough.
  """
  n_lon, n_lat = grid.nodal_shape
  sin_colat = np.sqrt(1 - np.square(grid.nodal_axes[1]))
  displacement = np.sin(min(lat_shift * np.pi / n_lat, np.pi / 2))

  def most_lons(row: int) -> int:
    kept = n_lon
    while kept > 2 * lon_shift and kept % 2 == 0:
      # Arrival points between kept nodes are up to a cell nearer to the limit.
      cells = lon_shift if kept == n_lon else lon_shift - 1
      reach = np.sin(min(2 * np.pi * cells / kept, np.pi / 2))
      if sin_colat[row] * reach >= displacement:
        break
      kept //= 2
    return kept

  segments = []
  for row in range(n_lat // 2):
    most = most_lons(row)
    if most == n_lon:
      break
    if segments:
      start, _, kept = dataclasses.astuple(segments[-1])
      if kept == most or kept >= _THINNED_RESOLUTION * n_lon * sin_colat[row]:
        segments[-1] = _Segment(start, row + 1, kept)
        continue
    segments.append(_Segment(row, row + 1, most))
  thinned = segments[-1].stop if segments else 0
  mirrored = [
      _Segment(n_lat - s.stop, n_lat - s.start, s.kept_lons)
      for s in reversed(segments)
  ]
  middle = _Segment(thinned, n_lat - thinned, n_lon)
  if middle.start < middle.stop:
    mirrored = [middle] + mirrored
  return tuple(segments + mirrored)


def _kept_lons(segments: Sequence[_Segment]) -> np.ndarray:
  """Number of longitudes kept in the sources of each arrival row."""
  return np.concatenate(
      [np.full(s.stop - s.start, s.kept_lons) for s in segments]
  )


def _source_steps(
    x: jax.Array, layout: _KernelLayout, row_origin: int
) -> jax.Array:
  """Source rows `[..., row, lon]` in the order the kernel reads them.

  Row 0 of `x` is `row_origin` rows from the first arrival row.
  """
  n_rows, n_lon = x.shape[-2:]
  first = -row_origin - layout.lat_shift - _below(layout.order)
  leading = [(0, 0)] * (x.ndim - 2)
  steps = []
  for segment in layout.segments:
    start = segment.start + first
    stop = segment.stop + first + layout.window_rows - 1
    y = x[..., max(start, 0) : min(stop, n_rows), :]
    # Rows beyond the pole halo belong to windows but to no stencil.
    pad = (max(-start, 0), max(stop - n_rows, 0))
    y = jnp.pad(y, leading + [pad, (0, 0)])
    stride = n_lon // segment.kept_lons
    if stride > 1:
      y = jnp.concatenate([y[..., ::stride]] * stride, axis=-1)
    steps.append(y)
  return jnp.concatenate(steps, axis=-2)


def _matmul_arguments(
    grid: spherical_harmonic.Grid, lon: jax.Array, max_lat_shift: int
) -> tuple[jax.Array, tuple[int, ...]]:
  """Makes 'matmul' compute what the kernel does.

  Args:
    grid: the horizontal grid.
    lon: query longitudes, [level, longitude, latitude].
    max_lat_shift: limit of the displacement in latitude.

  Returns:
    The longitudes, clamped like in the kernel (with zero derivatives where they
    are), and `lon_stride` of `semi_lagrangian_matmul.interpolate_3d_grid`.
  """
  lat_shift = lagrange_interpolation.effective_window_shift(max_lat_shift)
  lon_shift = _max_lon_shift(lat_shift)
  kept_lons = _kept_lons(_segments(grid, lat_shift, lon_shift))
  stride = grid.longitude_nodes // kept_lons
  first_lon = float(grid.nodal_axes[0][0])
  spacing = 2 * np.pi / kept_lons
  arrival = np.arange(grid.longitude_nodes)[:, np.newaxis] // stride
  cells = _lon_displacement(grid, lon, kept_lons, arrival)
  spacing, arrival = (np.asarray(x, lon.dtype) for x in (spacing, arrival))
  limit = jnp.clip(cells, -lon_shift, lon_shift)
  clamped = lax.stop_gradient(first_lon + (arrival + limit) * spacing)
  lon = jnp.where(jnp.abs(cells) > lon_shift, clamped, lon)
  return lon, tuple(int(x) for x in stride)


def _to_thinned_order(
    x: jax.Array, segments: Sequence[_Segment], *, inverse: bool = False
) -> jax.Array:
  """Reorders the longitudes of `x` [..., row, lon] for thinned sources.

  In a row whose sources keep every q-th of n * q longitudes, longitude
  `i * q + r` moves to `r * n + i`, for i < n and r < q.
  """
  parts = []
  for segment in segments:
    y = x[..., segment.start : segment.stop, :]
    shape = (segment.kept_lons, y.shape[-1] // segment.kept_lons)
    if shape[1] > 1:
      shape = shape[::-1] if inverse else shape
      y = y.reshape(y.shape[:-1] + shape).swapaxes(-1, -2).reshape(y.shape)
    parts.append(y)
  return jnp.concatenate(parts, axis=-2)


#  =============================================================================
#  Interpolation.
#  =============================================================================


def _channel_chunks(
    sources: Sequence[_Source], layout: _KernelLayout
) -> list[list[tuple[int, _Source]]]:
  """Splits the channels into groups whose scratch memory fits."""
  register = _SUBLANES * _LANES * 4
  stencils = _BATCH * (2 + len(sources)) * _STENCIL_REGISTERS * register
  limit = max(
      1,
      (_SCRATCH_BYTES - stencils) // (layout.ring_registers(1) * register),
  )
  if sum(s.num_channels for s in sources) <= limit:
    return [list(enumerate(sources))]
  return [
      [(g, source.channels(c, min(c + limit, source.num_channels)))]
      for g, source in enumerate(sources)
      for c in range(0, source.num_channels, limit)
  ]


def _interpolate_block(
    sources: Sequence[_Source],
    grid: spherical_harmonic.Grid,
    lon: jax.Array,
    sin_lat: jax.Array,
    sigma: jax.Array,
    block: _Block,
    *,
    order: str,
    lat_shift: int,
    level_shift: int,
) -> list[jax.Array]:
  """Interpolates every source at queries [level, longitude, latitude].

  Args:
    sources: the fields, with the rows (including the pole halo) and levels that
      the windows of the block's queries reach.
    grid: the horizontal grid.
    lon: query longitudes, at all arrival longitudes.
    sin_lat: sine of the query latitudes.
    sigma: vertical positions of the queries.
    block: the arrival rows and levels.
    order: horizontal interpolation order.
    lat_shift: latitude window half-width.
    level_shift: vertical window half-width.

  Returns:
    Per source, [channel, level, longitude, latitude] values.
  """
  segments = block.segments
  lon_shift = _max_lon_shift(lat_shift)
  num_levels, n_lon, _ = lon.shape
  lon, sin_lat, sigma = [
      _to_thinned_order(jnp.swapaxes(x, 1, 2), segments)
      for x in (lon, sin_lat, sigma)
  ]
  kept_lons = _kept_lons(segments)[:, np.newaxis]
  arrival = np.arange(n_lon, dtype=np.int32) % kept_lons
  lat_bounds = lagrange_interpolation.lat_clamp_bounds(
      grid, lat_shift, order, sin_lat.dtype
  )
  queries = _Queries(
      lon=_lon_displacement(grid, lon, kept_lons, arrival),
      lat=jnp.clip(
          lagrange_interpolation.latitude_from_sin(sin_lat),
          *(jnp.asarray(x)[block.rows, jnp.newaxis] for x in lat_bounds),
      ),
      sigma=sigma,
  )
  lat_table = _latitude_table(
      grid, order, block.rows, lat_shift, sin_lat.dtype
  )
  lift = _Lift.create(num_levels, n_lon)
  layout = functools.partial(
      _KernelLayout,
      lift=lift,
      order=order,
      lat_shift=lat_shift,
      level_shift=level_shift,
      lon_shift=lon_shift,
      segments=segments,
  )

  def static(source):
    return _KernelSource(
        channels=source.num_channels,
        limited_start=source.limited_start,
        has_reference=(
            source.reference is not None
            and source.limited_start < source.num_channels
        ),
        extra_level=source.values.shape[1] > lift.m * _SUBLANES,
        num_nodes=source.nodes.shape[0],
        table_columns=_num_level_columns(source, level_shift),
        order=source.order,
    )

  interpret = not lagrange_interpolation.targets_tpu(grid)
  lifted_queries = [lift(x) for x in queries]
  parts = [[] for _ in sources]
  full = layout(sources=tuple(static(s) for s in sources))
  for chunk in _channel_chunks(sources, full):
    indices, chunk_sources = zip(*chunk)
    results = _run_kernel(
        chunk_sources,
        lifted_queries,
        lat_table,
        layout(sources=tuple(static(s) for s in chunk_sources)),
        block,
        interpret,
    )
    for g, result in zip(indices, results):
      parts[g].append(result)
  return [
      _to_thinned_order(
          jnp.concatenate(p, axis=0), segments, inverse=True
      ).swapaxes(2, 3)
      for p in parts
  ]


def _local_segments(
    segments: Sequence[_Segment], start: int, stop: int
) -> tuple[_Segment, ...]:
  """The part of the segments within rows `[start, stop)`, numbered from there."""
  clipped = [
      _Segment(max(s.start, start) - start, min(s.stop, stop) - start, s.kept_lons)
      for s in segments
  ]
  return tuple(s for s in clipped if s.start < s.stop)


def _slice_with_edges(
    x: jax.Array, axis: int, start: Array, size: int, pad: int
) -> jax.Array:
  """`x[start:start + size]` along `axis`, up to `pad` beyond either end."""
  width = [(0, 0)] * x.ndim
  width[axis] = (pad, pad)
  x = jnp.pad(x, width, mode='edge')
  return lax.dynamic_slice_in_dim(x, start + pad, size, axis)


def _interpolate_shard(
    values: Sequence[jax.Array],
    queries: Sequence[jax.Array],
    make_sources,
    grid: spherical_harmonic.Grid,
    *,
    order: str,
    lat_shift: int,
    level_shift: int,
) -> list[jax.Array]:
  """`_interpolate` of one shard, called inside a `shard_map`.

  Args:
    values: per source, the shard's [channel, level, lon, lat] block.
    queries: the shard's `(lon, sin_lat, sigma)`.
    make_sources: function from `values` with halos to a list of `_Source`.
    grid: the horizontal grid.
    order: horizontal interpolation order.
    lat_shift: latitude window half-width.
    level_shift: vertical window half-width.
  """
  mesh = grid.spmd_mesh
  x_shards, y_shards = mesh.shape['x'], mesh.shape['y']
  z_shards = semi_lagrangian_matmul.mesh_z_shards(mesh)
  num_levels, num_lons, num_rows = queries[0].shape
  if x_shards > 1:
    # The kernel relies on longitude being periodic, so every shard along 'x'
    # interpolates all longitudes.
    queries = [lax.all_gather(q, 'x', axis=1, tiled=True) for q in queries]

  # Latitude rows `first_row - lat_halo` to `first_row + num_rows + lat_halo`.
  lat_halo = lat_shift + lagrange_interpolation.HALO_WIDTH
  # Levels `first_level - level_halo` to `first_level + num_levels + level_halo`.
  level_halo = level_shift + 2 if z_shards > 1 else 0
  first_row, first_level = 0, 0
  extended = []
  for x in values:
    total_levels = x.shape[1] * z_shards
    x, first_row, origin = (
        semi_lagrangian_matmul._gather_longitude_and_lat_halo(  # pylint: disable=protected-access
            x, grid, lat_shift, x_shards
        )
    )
    if isinstance(origin, int):  # All rows: the halo doesn't fit in a shard.
      x = _slice_with_edges(
          x, 3, first_row - lat_shift, num_rows + 2 * lat_halo, lat_shift
      )
    x, first_level, _, halo = semi_lagrangian_matmul._gather_z_with_halo(  # pylint: disable=protected-access
        x,
        z_shards=z_shards,
        n_src=total_levels,
        n_src_padded=total_levels,
        n_query=num_levels * z_shards,
        n_query_loc=num_levels,
        max_vertical_shift=level_shift,
    )
    if level_halo and not halo:  # All levels, likewise.
      x = _slice_with_edges(
          x,
          1,
          first_level - level_halo,
          num_levels + 2 * level_halo,
          level_halo,
      )
    extended.append(x)

  # The halo levels take part in the kernel's register layout, so they are
  # interpolated too, at the departure points of the nearest level.
  pad = [(level_halo, level_halo), (0, 0), (0, 0)]
  queries = [jnp.pad(q, pad, mode='edge') for q in queries]
  all_levels = num_levels * z_shards
  levels = first_level - level_halo + jnp.arange(queries[0].shape[0])
  levels = jnp.clip(levels, 0, all_levels - 1).astype(jnp.int32)
  rows = first_row + jnp.arange(num_rows, dtype=jnp.int32)

  # The kernel's layout is static, but depends on the thinning of the rows.
  segments = _segments(grid, lat_shift, _max_lon_shift(lat_shift))
  shard_segments = [
      _local_segments(segments, n * num_rows, (n + 1) * num_rows)
      for n in range(y_shards)
  ]
  distinct = sorted(set(shard_segments), key=shard_segments.index)

  def branch(segments):
    def run(extended, queries, rows, levels):
      return _interpolate_block(
          make_sources(extended),
          grid,
          *queries,
          _Block(segments, rows, levels, row_origin=-lat_halo),
          order=order,
          lat_shift=lat_shift,
          level_shift=level_shift,
      )

    return run

  operands = (extended, queries, rows, levels)
  if len(distinct) == 1:
    results = branch(distinct[0])(*operands)
  else:
    index = np.array([distinct.index(s) for s in shard_segments])
    results = lax.switch(
        jnp.asarray(index)[lax.axis_index('y')],
        [branch(s) for s in distinct],
        *operands,
    )
  results = [r[:, level_halo : level_halo + num_levels] for r in results]
  if x_shards > 1:
    start = lax.axis_index('x') * num_lons
    results = [
        lax.dynamic_slice_in_dim(r, start, num_lons, axis=2) for r in results
    ]
  return results


def _interpolate(
    sources: Sequence[_Source],
    grid: spherical_harmonic.Grid,
    lon: jax.Array,
    sin_lat: jax.Array,
    sigma: jax.Array,
    *,
    order: str,
    max_lat_shift: int,
    max_vertical_shift: int,
) -> list[jax.Array]:
  """Interpolates every source at queries [level, longitude, latitude].

  Returns, per source, [channel, level, longitude, latitude] values.
  """
  kwargs = dict(
      order=order,
      lat_shift=lagrange_interpolation.effective_window_shift(max_lat_shift),
      level_shift=lagrange_interpolation.effective_window_shift(
          max_vertical_shift
      ),
  )
  mesh = semi_lagrangian_matmul.spatial_mesh(grid)
  if mesh is None:
    segments = _segments(
        grid, kwargs['lat_shift'], _max_lon_shift(kwargs['lat_shift'])
    )
    block = _Block(
        segments,
        rows=np.arange(grid.latitude_nodes, dtype=np.int32),
        levels=np.arange(lon.shape[0], dtype=np.int32),
        row_origin=-lagrange_interpolation.HALO_WIDTH,
    )
    sources = [
        dataclasses.replace(
            s,
            values=lagrange_interpolation.extend_with_pole_halo(s.values, grid),
        )
        for s in sources
    ]
    return _interpolate_block(sources, grid, lon, sin_lat, sigma, block, **kwargs)

  z_axis = 'z' if semi_lagrangian_matmul.mesh_z_shards(mesh) > 1 else None
  query_spec = P(z_axis, 'x', 'y')
  value_spec = P(None, z_axis, 'x', 'y')
  constants = [(s.nodes, s.reference) for s in sources]

  def function(values, queries, constants):
    def make_sources(values):
      return [
          dataclasses.replace(s, values=x, nodes=nodes, reference=reference)
          for s, x, (nodes, reference) in zip(sources, values, constants)
      ]

    return _interpolate_shard(values, queries, make_sources, grid, **kwargs)

  return jax.shard_map(
      function,
      mesh=mesh,
      in_specs=(
          [value_spec] * len(sources),
          [query_spec] * 3,
          jax.tree.map(lambda _: P(), constants),
      ),
      out_specs=[value_spec] * len(sources),
      axis_names=frozenset('zxy') & frozenset(mesh.axis_names),
      # The scratch memory of the Pallas interpreter has no axis types. They only
      # matter for differentiation, which doesn't reach this function.
      check_vma=False,
  )([s.values for s in sources], [lon, sin_lat, sigma], constants)


def _with_matmul_gradient(function, reference):
  """`function` with the reverse-mode derivative of `reference`."""

  @jax.custom_vjp
  def wrapped(*args):
    return function(*args)

  def forward(*args):
    return function(*args), args

  def backward(args, cotangent):
    return jax.vjp(reference, *args)[1](cotangent)

  wrapped.defvjp(forward, backward)
  return wrapped


def _is_supported(
    grid: spherical_harmonic.Grid, lon: jax.Array, *arrays: jax.Array
) -> bool:
  """Whether the kernel applies; otherwise 'matmul' is used."""
  mesh = semi_lagrangian_matmul.spatial_mesh(grid)
  return (
      lon.shape[0] % semi_lagrangian_matmul.mesh_z_shards(mesh) == 0
      and grid.nodal_padding == (0, 0)
      and grid.longitude_nodes >= 32
      and grid.latitude_nodes >= 16
      and lon.shape[0] >= _SUBLANES
      and all(x.dtype == jnp.float32 for x in (lon, *arrays))
  )


def interpolate_3d_grid(
    fields_4d: jax.Array,
    grid: spherical_harmonic.Grid,
    lon: jax.Array,
    sin_lat: jax.Array,
    sigma: jax.Array,
    sigma_nodes: Array,
    *,
    order: str,
    limiter: str | None,
    vertical_order: Literal['linear', 'cubic'],
    limiter_bound_reference: Array | None,
    max_lat_shift: int,
    max_vertical_shift: int,
    limited_channel_start: int = 0,
    trilinear_channel_start: int | None = None,
) -> tuple[jax.Array, jax.Array | None]:
  """As `semi_lagrangian_matmul.interpolate_3d_grid`, with the Pallas kernel.

  Falls back to that function on a grid with nodal padding, for dtypes other than
  float32 and for fewer than 8 levels.
  """
  num_channels = fields_4d.shape[0]
  limited_start = num_channels if limiter is None else limited_channel_start
  if limited_start >= num_channels:
    limiter_bound_reference = None

  def matmul(
      fields, lon, sin_lat, sigma, nodes, reference, lon_stride=None
  ):
    return semi_lagrangian_matmul.interpolate_3d_grid(
        fields,
        grid,
        lon,
        sin_lat,
        sigma,
        nodes,
        order=order,
        limiter=limiter,
        vertical_order=vertical_order,
        limiter_bound_reference=reference,
        max_lat_shift=max_lat_shift,
        max_vertical_shift=max_vertical_shift,
        limited_channel_start=limited_channel_start,
        trilinear_channel_start=trilinear_channel_start,
        lon_stride=lon_stride,
    )

  def reference_function(fields, lon, *args):
    lon, lon_stride = _matmul_arguments(grid, lon, max_lat_shift)
    return matmul(fields, lon, *args, lon_stride=lon_stride)

  args = (fields_4d, lon, sin_lat, sigma, sigma_nodes, limiter_bound_reference)
  if (
      not _is_supported(grid, lon, fields_4d, sin_lat, sigma)
      or lon.shape[0] != fields_4d.shape[1]
  ):
    return matmul(*args)

  def function(fields, lon, sin_lat, sigma, nodes, reference):
    nodes = jnp.asarray(nodes, jnp.float32)
    if reference is not None:
      reference = jnp.asarray(reference, jnp.float32)
      reference = reference - reference.mean()
    run = functools.partial(
        _interpolate,
        grid=grid,
        lon=lon,
        sin_lat=sin_lat,
        sigma=sigma,
        max_lat_shift=max_lat_shift,
        max_vertical_shift=max_vertical_shift,
    )
    (values,) = run(
        [_Source(fields, nodes, vertical_order, limited_start, reference)],
        order=order,
    )
    if trilinear_channel_start is None:
      return values, None
    if (
        order == 'linear'
        and vertical_order == 'linear'
        and limited_start >= num_channels
    ):
      return values, values[trilinear_channel_start:]
    if trilinear_channel_start >= num_channels:
      return values, values[:0]
    fields = fields[trilinear_channel_start:]
    (trilinear,) = run(
        [_Source(fields, nodes, 'linear', fields.shape[0])], order='linear'
    )
    return values, trilinear

  return _with_matmul_gradient(function, reference_function)(*args)


def interpolate_3d_wind_and_sigma_dot(
    wind: jax.Array,
    sigma_dot: jax.Array,
    grid: spherical_harmonic.Grid,
    lon: jax.Array,
    sin_lat: jax.Array,
    sigma: jax.Array,
    centers: Array,
    boundaries: Array,
    *,
    max_lat_shift: int,
    max_vertical_shift: int,
) -> tuple[jax.Array, jax.Array]:
  """As the function of this name in `semi_lagrangian_matmul`."""

  def matmul(
      wind,
      sigma_dot,
      lon,
      sin_lat,
      sigma,
      centers,
      boundaries,
      lon_stride=None,
  ):
    return semi_lagrangian_matmul.interpolate_3d_wind_and_sigma_dot(
        wind,
        sigma_dot,
        grid,
        lon,
        sin_lat,
        sigma,
        centers,
        boundaries,
        max_lat_shift=max_lat_shift,
        max_vertical_shift=max_vertical_shift,
        lon_stride=lon_stride,
    )

  def reference_function(wind, sigma_dot, lon, *args):
    lon, lon_stride = _matmul_arguments(grid, lon, max_lat_shift)
    return matmul(wind, sigma_dot, lon, *args, lon_stride=lon_stride)

  args = (wind, sigma_dot, lon, sin_lat, sigma, centers, boundaries)
  if not _is_supported(grid, lon, wind, sigma_dot, sin_lat, sigma):
    return matmul(*args)

  def function(wind, sigma_dot, lon, sin_lat, sigma, centers, boundaries):
    sources = [
        _Source(
            x,
            jnp.asarray(nodes, jnp.float32),
            'linear',
            x.shape[0],
        )
        for x, nodes in (
            (wind, centers),
            (sigma_dot[jnp.newaxis], boundaries),
        )
    ]
    wind_out, sigma_dot_out = _interpolate(
        sources,
        grid,
        lon,
        sin_lat,
        sigma,
        order='linear',
        max_lat_shift=max_lat_shift,
        max_vertical_shift=max_vertical_shift,
    )
    return wind_out, sigma_dot_out[0]

  return _with_matmul_gradient(function, reference_function)(*args)
