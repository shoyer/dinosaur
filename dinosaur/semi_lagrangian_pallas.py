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

Adaptive windows. A register's queries depart from nearby cells. The kernel is
given the first and last cell they reach along each axis and only loops over
those, so its cost follows the displacements that occur and not the size of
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
from typing import Literal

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

_LANES = 128
_SUBLANES = 8
_REGISTER = (_SUBLANES, _LANES)

# Minimum number of longitudes kept in a thinned row, relative to a row with the
# spacing of the equator.
_THINNED_RESOLUTION = 1.5

# On-chip scratch memory of one kernel call. The default limit for a kernel is
# 16 MiB on TPU v5e; channels that do not fit are interpolated in turn.
_SCRATCH_BYTES = 14 * 2**20

# The numbers of longitude columns the innermost loop is unrolled for.
_COLUMN_COUNTS = (4, 5, 6, 8, 12)


@dataclasses.dataclass(frozen=True, eq=False)
class _Source:
  """Channels on one set of vertical nodes.

  Attributes:
    values: [channel, level, longitude_nodes, n_lat_ext] fields, extended by
      the pole halo.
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
class _VerticalStencil:
  """Vertical stencils of one `_Source`, arrays of shape [level, row, lon].

  Attributes:
    start: first stencil level, relative to the arrival level.
    weights: weight of each stencil level.
    cell: lower level of the bracketing cell, relative to `start`.
    reference: limiter reference at the departure level, or None.
  """

  start: jax.Array
  weights: tuple[jax.Array, ...]
  cell: jax.Array
  reference: jax.Array | None


@dataclasses.dataclass(frozen=True, eq=False)
class _HorizontalStencil:
  """Horizontal stencils, arrays of shape [level, row, lon].

  Attributes:
    lon_start: first stencil longitude, relative to the arrival longitude.
    lon_weights: weight of each stencil longitude.
    lat_start: first stencil row, relative to the arrival row.
    lat_weights: weight of each stencil row.
  """

  lon_start: jax.Array
  lon_weights: tuple[jax.Array, ...]
  lat_start: jax.Array
  lat_weights: tuple[jax.Array, ...]


def _stencil_size(order: str) -> int:
  return 2 if order == 'linear' else 4


def _below(order: str) -> int:
  """Number of stencil nodes below the bracketing cell."""
  return 0 if order == 'linear' else 1


def _round_up(x: int, multiple: int) -> int:
  return -(-x // multiple) * multiple


def _sum(xs):
  return functools.reduce(jnp.add, xs)


def _horizontal_stencil(
    grid: spherical_harmonic.Grid,
    lon: jax.Array,
    sin_lat: jax.Array,
    order: str,
    lat_shift: int,
    lon_shift: int,
    kept_lons: np.ndarray,
) -> _HorizontalStencil:
  """Stencils of queries [level, row, lon], ordered by `_to_thinned_order`.

  Args:
    grid: the horizontal grid.
    lon: query longitudes.
    sin_lat: sine of the query latitudes.
    order: horizontal interpolation order.
    lat_shift: latitude window half-width.
    lon_shift: limit of the displacement in kept longitudes.
    kept_lons: [row] number of longitudes kept in the sources of each row.
  """
  rows = np.arange(grid.latitude_nodes, dtype=np.int32)
  kept_lons = kept_lons[:, np.newaxis].astype(np.int32)
  below = _below(order)
  halo = lagrange_interpolation.HALO_WIDTH
  stencil = lagrange_interpolation.horizontal_stencil(
      grid,
      lon,
      sin_lat,
      order,
      lat_bounds=tuple(
          jnp.asarray(bound)[:, jnp.newaxis]
          for bound in lagrange_interpolation.lat_clamp_bounds(
              grid, lat_shift, order, sin_lat.dtype
          )
      ),
      lat_window=lagrange_interpolation.latitude_cell_window(
          grid, order, rows + halo - lat_shift, 2 * lat_shift + 1, sin_lat.dtype
      ),
      lon_stride=grid.longitude_nodes // kept_lons,
  )
  arrival = np.arange(grid.longitude_nodes, dtype=np.int32) % kept_lons
  # The shortest way round.
  half = kept_lons // 2
  cell = (stencil.lon_cell - arrival + half) % kept_lons - half
  # Clamp to the cells [-lon_shift, lon_shift - 1].
  lower, upper = cell < -lon_shift, cell > lon_shift - 1
  lon_weights = tuple(
      jnp.where(
          lower,
          float(n == below),
          jnp.where(upper, float(n == below + 1), w),
      )
      for n, w in enumerate(stencil.lon_weights)
  )
  return _HorizontalStencil(
      lon_start=jnp.clip(cell, -lon_shift, lon_shift - 1) - below,
      lon_weights=lon_weights,
      lat_start=stencil.lat_cell - below - (rows[:, np.newaxis] + halo),
      lat_weights=stencil.lat_weights,
  )


def _vertical_stencil(
    source: _Source, sigma: jax.Array, shift: int
) -> _VerticalStencil:
  """Stencils of queries `sigma` [level, row, lon] at the nodes of `source`."""
  levels = np.arange(sigma.shape[0], dtype=np.int32)
  column = lambda x: x[:, jnp.newaxis, jnp.newaxis]
  nodes = source.nodes
  window = None
  tables = lagrange_interpolation.level_cell_windows(
      nodes, source.order, levels, shift, sigma.dtype
  )
  if tables is not None:
    edges, constants = tables
    window = lagrange_interpolation.CellWindow(
        edges=tuple(column(edges[:, n]) for n in range(1, edges.shape[1])),
        constants=tuple(
            tuple(
                column(constants[:, n, col]) for col in range(constants.shape[2])
            )
            for n in range(constants.shape[1])
        ),
    )
  stencil = lagrange_interpolation.vertical_stencil(
      sigma,
      nodes,
      source.order,
      is_tpu=True,
      sigma_bounds=tuple(
          column(bound)
          for bound in lagrange_interpolation.level_clamp_bounds(
              nodes, sigma.shape[0], shift, sigma.dtype
          )
      ),
      level_window=window,
  )
  reference = None
  if source.reference is not None:
    reference = _sum(
        [
            w * source.reference[idx]
            for w, idx in zip(stencil.weights, stencil.indices)
        ]
    )
  return _VerticalStencil(
      start=stencil.indices[0] - column(levels),
      weights=stencil.weights,
      cell=stencil.cell - stencil.indices[0],
      reference=reference,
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
    order: vertical order.
  """

  channels: int
  limited_start: int
  has_reference: bool
  extra_level: bool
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
      g, refs, ring, out, scratch, v, m0, p0, arrival, lat0, num_lat, lon0, case
  ):
    source = sources[g]
    channels = range(source.channels)
    limited = [c >= source.limited_start for c in channels]
    any_limited = any(limited)
    level_weights, reference, bounds = refs
    lon_w, lat_w, level_w, lon_c, lat_c, level_c = scratch
    level0 = bounds[0]
    num_level = bounds[1] - level0 + _stencil_size(source.order)
    # Range of the sublane shifts `(m0 + level offset) // M`.
    reach = layout.level_shift + _stencil_size(source.order) + 1
    low, high = -((reach + num_m - 1) // num_m), (num_m - 1 + reach) // num_m
    zero = jnp.zeros(_REGISTER, jnp.float32)
    inf = jnp.full(_REGISTER, jnp.inf, jnp.float32)

    def initial():
      return tuple(
          (zero, inf, -inf) if limited[c] else (zero,) for c in channels
      )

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
          return tuple(result)

        inner = lax.fori_loop(0, num_lat, row_body, initial())
        w = _load(level_w, iz)
        result = []
        if any_limited:
          c_level = _load(level_c, iz) > 0
          shift = (
              back(_load(reference[0], slot)) if source.has_reference else zero
          )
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
        return tuple(result)

      def run():
        acc = lax.fori_loop(0, num_level, level_body, initial())
        for c in channels:
          value = acc[c][0]
          if limited[c]:
            shift = _load(reference[1], v) if source.has_reference else zero
            value = (
                jnp.minimum(jnp.maximum(value + shift, acc[c][1]), acc[c][2])
                - shift
            )
          register = (offsets[g] + c) * lift.registers + v
          out[pl.ds(register * _SUBLANES, _SUBLANES), :] = value

      return run

    if len(counts) == 1:
      nest(counts[0])()
    else:
      lax.switch(case, [nest(n) for n in counts])

  def kernel(*refs):
    refs = list(refs)
    take = lambda n: [refs.pop(0) for _ in range(n)]
    fields = take(len(sources))
    (starts, lon_weights, lat_weights, bounds) = take(4)
    vertical = []
    for source in sources:
      (level_weights,) = take(1)
      reference = take(2) if source.has_reference else None
      vertical.append((level_weights, reference))
    (out, ring) = take(2)
    scratch = take(6)
    lon_w, lat_w, level_w, lon_c, lat_c, level_c = scratch
    any_limited = any(s.limited_start < s.channels for s in sources)
    step = pl.program_id(0)
    ingest(fields, ring, step)

    window_rows = layout.window_rows
    filling = functools.reduce(
        jnp.logical_or,
        [
            (step >= start) & (step < start + window_rows - 1)
            for start in layout.segment_steps
        ],
    )

    @pl.when(~filling)
    def _():
      first_row = step - (window_rows - 1)  # Of the window, in the ring.
      for m in range(num_m):
        for p in range(num_p):
          v = m * num_p + p
          bound = [bounds[0, v * 8 + n] for n in range(4 + 2 * len(sources))]
          num_lon = bound[1] - bound[0] + size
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
          lon0 = jnp.minimum(
              bound[0], first_column + layout.window_columns - count
          )
          lat0 = bound[2]
          num_lat = bound[3] - lat0 + size
          packed = _load(starts, v)
          start = lambda n: ((packed >> (8 * n)) & 255) - 128  # pylint: disable=cell-var-from-loop
          weights = lambda ref, n: [  # pylint: disable=g-long-lambda
              _load(ref, i * lift.registers + v) for i in range(n)  # pylint: disable=cell-var-from-loop
          ]
          cell = _below(order)
          put_weights(
              lon_w,
              start(0) - lon0,
              weights(lon_weights, size),
              count,
              cell,
              lon_c if any_limited else None,
          )
          put_weights(
              lat_w,
              start(1) - lat0,
              weights(lat_weights, size),
              num_lat,
              cell,
              lat_c if any_limited else None,
          )
          for g, source in enumerate(sources):
            level_bounds = bound[4 + 2 * g : 6 + 2 * g]
            vertical_size = _stencil_size(source.order)
            is_limited = source.limited_start < source.channels
            ws = weights(vertical[g][0], vertical_size + is_limited)
            put_weights(
                level_w,
                start(2 + g) - level_bounds[0],
                ws[:vertical_size],
                level_bounds[1] - level_bounds[0] + vertical_size,
                ws[-1].astype(jnp.int32) if is_limited else None,
                level_c if is_limited else None,
            )
            interpolate_source(
                g,
                (vertical[g][0], vertical[g][1], level_bounds),
                ring,
                out,
                scratch,
                v,
                m,
                p,
                # Ring row of stencil row 0 of an arrival row.
                first_row + layout.lat_shift + _below(order),
                lat0,
                num_lat,
                lon0,
                case,
            )

  return kernel


def _run_kernel(
    sources: Sequence[_Source],
    horizontal: _HorizontalStencil,
    vertical: Sequence[_VerticalStencil],
    layout: _KernelLayout,
    interpret: bool,
) -> list[jax.Array]:
  """Interpolates all arrival rows, giving [channel, level, row, lon]."""
  lift = layout.lift
  num_levels, num_rows, _ = horizontal.lon_start.shape
  registers = lift.registers
  window_rows = layout.window_rows
  num_steps = num_rows + len(layout.segments) * (window_rows - 1)

  def lift_source(source: _Source) -> jax.Array:
    """[step, channel * M * P * 8, 128]."""
    x = source.values.transpose(1, 0, 3, 2)  # [level, channel, row, lon]
    x = _source_steps(x, layout)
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

  starts = [horizontal.lon_start, horizontal.lat_start]
  starts += [v.start for v in vertical]
  lifted_starts = [lift(x) for x in starts]
  packed = _sum([(x + 128) << (8 * n) for n, x in enumerate(lifted_starts)])
  bounds = []
  for x in lifted_starts:
    x = x.reshape(num_rows, registers, _SUBLANES * _LANES)
    bounds += [x.min(axis=-1), x.max(axis=-1)]
  bounds += [jnp.zeros_like(bounds[0])] * (8 - len(bounds))
  bounds = jnp.stack(bounds, axis=-1).reshape(num_rows, 1, registers * 8)

  def stack(xs):
    return jnp.concatenate([lift(x) for x in xs], axis=1)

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
  add(packed, arrival_row)
  add(stack(horizontal.lon_weights), arrival_row)
  add(stack(horizontal.lat_weights), arrival_row)
  add(bounds, arrival_row)
  for source, stencil, static in zip(sources, vertical, layout.sources):
    xs = list(stencil.weights)
    if static.limited_start < static.channels:
      xs.append(stencil.cell.astype(xs[0].dtype))
    add(stack(xs), arrival_row)
    if static.has_reference:
      reference = jnp.broadcast_to(
          source.reference[:, jnp.newaxis, jnp.newaxis],
          (source.reference.shape[0], 1, lift.num_lons),
      )
      nodes = jnp.pad(
          reference, [(0, lift.m * _SUBLANES - num_levels), (0, 0), (0, 0)]
      )
      # One register per level slot: lanes and columns are all alike.
      nodes = lift(nodes).reshape(lift.m, lift.p, _SUBLANES, _LANES)[:, 0]
      add(nodes.reshape(1, -1, _LANES), lambda step: 0)
      add(lift(stencil.reference), arrival_row)

  channels = sum(s.channels for s in layout.sources)
  shape = (num_rows, channels * registers * _SUBLANES, _LANES)
  out = jax.ShapeDtypeStruct(shape, jnp.float32)
  scratch = lambda n: pltpu.VMEM((n * _SUBLANES, _LANES), jnp.float32)
  columns = layout.window_columns
  levels = 2 * layout.level_shift + 1 + 4 + 2
  result = pl.pallas_call(
      _make_kernel(layout),
      grid=(num_steps,),
      in_specs=specs,
      out_specs=spec(out, arrival_row),
      out_shape=out,
      scratch_shapes=[scratch(layout.ring_registers(channels))]
      + [scratch(n) for n in (columns, window_rows, levels)] * 2,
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


def _source_steps(x: jax.Array, layout: _KernelLayout) -> jax.Array:
  """Source rows `[..., extended row, lon]` in the order the kernel reads them."""
  n_rows, n_lon = x.shape[-2:]
  halo = lagrange_interpolation.HALO_WIDTH
  first = halo - layout.lat_shift - _below(layout.order)
  leading = [(0, 0)] * (x.ndim - 2)
  steps = []
  for segment in layout.segments:
    start = segment.start + first
    stop = segment.stop + first + layout.window_rows - 1
    y = x[..., max(start, 0) : min(stop, n_rows), :]
    # Rows beyond the extended axis belong to windows but to no stencil.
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
  spacing, kept, arrival = (
      np.asarray(x, lon.dtype) for x in (spacing, kept_lons, arrival)
  )
  cells = (lon - first_lon) / spacing - arrival
  cells = cells - kept * jnp.round(cells / kept)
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
  limit = max(1, _SCRATCH_BYTES // (layout.ring_registers(1) * register))
  if sum(s.num_channels for s in sources) <= limit:
    return [list(enumerate(sources))]
  return [
      [(g, source.channels(c, min(c + limit, source.num_channels)))]
      for g, source in enumerate(sources)
      for c in range(0, source.num_channels, limit)
  ]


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
  lat_shift = lagrange_interpolation.effective_window_shift(max_lat_shift)
  level_shift = lagrange_interpolation.effective_window_shift(max_vertical_shift)
  lon_shift = _max_lon_shift(lat_shift)
  segments = _segments(grid, lat_shift, lon_shift)
  num_levels, n_lon, _ = lon.shape
  lon, sin_lat, sigma = [
      _to_thinned_order(jnp.swapaxes(x, 1, 2), segments)
      for x in (lon, sin_lat, sigma)
  ]
  horizontal = _horizontal_stencil(
      grid, lon, sin_lat, order, lat_shift, lon_shift, _kept_lons(segments)
  )
  vertical = [_vertical_stencil(s, sigma, level_shift) for s in sources]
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
        order=source.order,
    )

  interpret = not lagrange_interpolation.targets_tpu(grid)
  parts = [[] for _ in sources]
  full = layout(sources=tuple(static(s) for s in sources))
  for chunk in _channel_chunks(sources, full):
    indices, chunk_sources = zip(*chunk)
    results = _run_kernel(
        chunk_sources,
        horizontal,
        [vertical[g] for g in indices],
        layout(sources=tuple(static(s) for s in chunk_sources)),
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
  return (
      grid.spmd_mesh is None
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

  Falls back to that function on a sharded grid, for dtypes other than float32
  and for fewer than 8 levels.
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
    extended = lagrange_interpolation.extend_with_pole_halo(fields, grid)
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
        [_Source(extended, nodes, vertical_order, limited_start, reference)],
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
    extended = extended[trilinear_channel_start:]
    (trilinear,) = run(
        [_Source(extended, nodes, 'linear', extended.shape[0])], order='linear'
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
            lagrange_interpolation.extend_with_pole_halo(x, grid),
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
