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

"""Streamed TPU kernel for windowed semi-Lagrangian interpolation.

Evaluates the same interpolants as the 3-D kernels of `semi_lagrangian_matmul`
(one-hot matrix products inside a window around each arrival point) with less
work and memory traffic on TPU:

* The scan over query levels carries the vertical window, so each level of the
  source is read from device memory once per call, and its latitude windows are
  built then rather than stored for the whole column.
* The longitude products contract deviations from the zonal mean, which need
  three bfloat16 passes instead of the six of a float32 product.
* A query's cell is looked up among the few cells its window allows.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import functools
from typing import Literal

from dinosaur import lagrange_interpolation
from dinosaur import spherical_harmonic
from dinosaur import typing
import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

Array = typing.Array

_SUBLANES = 8


@dataclasses.dataclass(frozen=True, eq=False)
class Source:
  """Fields on one set of vertical nodes.

  Attributes:
    values: [channel, level, n_lon, n_lat_ext] fields, extended by the pole
      halo.
    nodes: [level] vertical nodes.
    vertical_order: vertical interpolation order.
  """

  values: jax.Array
  nodes: jax.Array
  vertical_order: Literal['linear', 'cubic']


def _round_up(x: int, multiple: int) -> int:
  return -(-x // multiple) * multiple


def _weights_at(
    slots: tuple[jax.Array, ...], weights: tuple[jax.Array, ...], size: int
) -> jax.Array:
  """[ny, size, nx] with each [ny, nx] stencil weight at its slot."""
  positions = jnp.arange(size, dtype=jnp.int32)[:, jnp.newaxis]
  return sum(
      w[:, jnp.newaxis, :]
      * (slot[:, jnp.newaxis, :] == positions).astype(w.dtype)
      for slot, w in zip(slots, weights)
  )


class _LevelStream:
  """The vertical window of one `Source`, advanced level by level.

  The window holds the latitude windows of the arrival rows, source level `l`
  in slot `l % size`: `rows` is [ny, size, k_pad, n_lon] with `k = channel *
  w_lat + row`, the deviations from the zonal means, and `mean` is
  [ny, size, k_pad, 1].
  """

  def __init__(
      self,
      source: Source,
      ny: int,
      first_row: int,
      w_lat: int,
      shift: int,
      b_len: int,
      remove_mean: bool,
  ):
    c, l, _, n_lat = source.values.shape
    self.c, self.l, self.ny, self.w_lat = c, l, ny, w_lat
    self.source = source
    self.shift = shift
    self.b_len = b_len
    stencil = 2 if source.vertical_order == 'linear' else 4
    self.below = 0 if source.vertical_order == 'linear' else 1
    self.size = min(l, 2 * shift + stencil + b_len - 1)
    # Keep the rows the windows cover, with padding for those that would lie
    # beyond the extended axis: windows may reach there but no stencil does.
    last_row = first_row + ny + w_lat - 1
    pad = (max(0, -first_row), max(0, last_row - n_lat))
    x = source.values[..., max(0, first_row) : min(last_row, n_lat)]
    x = x.transpose(1, 3, 0, 2)  # [level, row, channel, n_lon]
    mean = x.mean(axis=-1, keepdims=True) if remove_mean else None
    if remove_mean:
      x = x - mean
    self.fields = jax.tree_util.tree_map(
        lambda v: jnp.pad(v, [(0, 0), pad, (0, 0), (0, 0)]), (x, mean)
    )
    self.k_raw = c * w_lat
    self.k_pad = _round_up(self.k_raw, _SUBLANES)

  def _start(self, k: jax.Array) -> jax.Array:
    first = jnp.minimum(k, self.l - 1) - self.shift - self.below
    return jnp.clip(first, 0, self.l - self.size)

  def _level(self, x: jax.Array, level: jax.Array) -> jax.Array:
    """Latitude windows of one level: [ny, 1, k_pad, n]."""
    rows = lax.dynamic_index_in_dim(x, level, axis=0, keepdims=False)
    windows = jnp.stack(
        [
            rows[w : w + self.ny]
            for w in range(self.w_lat)
        ],
        axis=2,
    )  # [ny, channel, w_lat, n]
    windows = windows.reshape(self.ny, 1, self.k_raw, -1)
    return jnp.pad(
        windows, [(0, 0), (0, 0), (0, self.k_pad - self.k_raw), (0, 0)]
    )

  def init(self):
    # The first window is [0, size); its last levels are read by `advance`.
    return jax.tree_util.tree_map(
        lambda x: jnp.concatenate(
            [self._level(x, l) for l in range(self.size)], axis=1
        ),
        self.fields,
    )

  def advance(self, window, k: jax.Array):
    """Moves the window to the block of query levels starting at `k`."""
    start = self._start(k)
    for n in range(min(self.b_len, self.size)):
      level = start + self.size - 1 - n
      window = jax.tree_util.tree_map(
          lambda w, x: lax.dynamic_update_slice_in_dim(
              w, self._level(x, level), level % self.size, axis=1  # pylint: disable=cell-var-from-loop
          ),
          window,
          self.fields,
      )
    return window


def interpolate(
    sources: Sequence[Source],
    grid: spherical_harmonic.Grid,
    lon: jax.Array,
    sin_lat: jax.Array,
    sigma: jax.Array,
    *,
    order: Literal['linear', 'cubic'],
    lat_bounds: tuple[Array, Array],
    level_bounds: Sequence[tuple[Array, Array]],
    max_lat_shift: int,
    max_vertical_shift: int,
    first_arrival_row: int = 0,
    b_len: int = 1,
    lon_precision: jax.lax.PrecisionLike = lax.Precision.HIGH,
) -> list[jax.Array]:
  """Interpolates every source at the same grid-aligned queries.

  Args:
    sources: the fields.
    grid: the horizontal grid.
    lon: [level, nx, ny] query longitudes.
    sin_lat: query sin(latitude), like `lon`.
    sigma: query σ, like `lon`.
    order: horizontal interpolation order.
    lat_bounds: latitude clamp per arrival row (`lat_clamp_bounds`).
    level_bounds: per source, σ clamp per query level (`level_clamp_bounds`).
    max_lat_shift: half-width of the latitude window.
    max_vertical_shift: half-width of the vertical window.
    first_arrival_row: latitude row at which the queries' first row arrives.
    b_len: query levels evaluated per scan step.
    lon_precision: precision of the longitude products. The zonal means are
      removed if it isn't `Precision.HIGHEST`.

  Returns:
    Per source, [channel, level, nx, ny] values.
  """
  shift_lat = lagrange_interpolation.effective_window_shift(max_lat_shift)
  shift_z = lagrange_interpolation.effective_window_shift(max_vertical_shift)
  num_levels, nx, ny = lon.shape
  n_lon = grid.longitude_nodes
  below = 0 if order == 'linear' else 1
  w_lat = 2 * shift_lat + (2 if order == 'linear' else 4)
  # First row of the first window, on the halo-extended latitude axis.
  first_row = (
      first_arrival_row + lagrange_interpolation.HALO_WIDTH - shift_lat - below
  )
  streams = [
      _LevelStream(
          s,
          ny,
          first_row,
          w_lat,
          shift_z,
          b_len,
          lon_precision != lax.Precision.HIGHEST,
      )
      for s in sources
  ]
  row_start = first_row + np.arange(ny)
  lat_cells = lagrange_interpolation.latitude_cell_window(
      grid, order, row_start + below, 2 * shift_lat + 1, sin_lat.dtype
  )
  levels = np.minimum(
      np.arange(_round_up(num_levels, b_len), dtype=np.int32), num_levels - 1
  )
  level_cells = [
      lagrange_interpolation.level_cell_windows(
          s.nodes, s.vertical_order, levels, max_vertical_shift, sigma.dtype
      )
      for s in sources
  ]
  lat_bounds = tuple(jnp.asarray(b)[:, jnp.newaxis] for b in lat_bounds)

  def blocks(x):
    x = jnp.asarray(x)[levels] if b_len > 1 and num_levels % b_len else x
    x = jnp.asarray(x)
    return x.reshape((levels.size // b_len, b_len) + x.shape[1:])

  def flat(x):  # [b_len, nx, ny] -> [ny, b_len * nx]
    return x.reshape(b_len * nx, ny).T

  def level_columns(x):  # [b_len] -> [1 or (), b_len * nx]
    if b_len == 1:
      return x[0]
    return jnp.broadcast_to(x[:, jnp.newaxis], (b_len, nx)).reshape(1, -1)

  def body(windows, inputs):
    k, lon_b, sin_lat_b, sigma_b, bounds_b, cells_b = inputs
    k = k[0]
    lon_b, sin_lat_b, sigma_b = map(flat, (lon_b, sin_lat_b, sigma_b))
    windows = [s.advance(w, k) for s, w in zip(streams, windows)]
    stencil = lagrange_interpolation.horizontal_stencil(
        grid,
        lon_b,
        sin_lat_b,
        order,
        lat_bounds=lat_bounds,
        lat_window=lat_cells,
    )
    w_lon = _weights_at(stencil.lon_indices, stencil.lon_weights, n_lon)
    w_rows = _weights_at(
        tuple(
            idx - row_start[:, np.newaxis].astype(np.int32)
            for idx in stencil.lat_indices
        ),
        stencil.lat_weights,
        w_lat,
    )
    patch = jnp.concatenate(
        [w[0].reshape(ny, s.size * s.k_pad, n_lon) for s, w in zip(streams, windows)],
        axis=1,
    )
    product = jnp.einsum('jkm,jmi->jki', patch, w_lon, precision=lon_precision)
    outputs = []
    offset = 0
    for s, window, bounds, cells in zip(streams, windows, bounds_b, cells_b):
      z_stencil = lagrange_interpolation.vertical_stencil(
          sigma_b,
          s.source.nodes,
          s.source.vertical_order,
          is_tpu=True,
          sigma_bounds=tuple(level_columns(b) for b in bounds),
          level_window=(
              None
              if cells is None
              else lagrange_interpolation.level_cell_window(*cells, nx)
          ),
      )
      w_z = _weights_at(
          tuple(idx % s.size for idx in z_stencil.indices),
          z_stencil.weights,
          s.size,
      )
      length = s.size * s.k_pad
      x = product[:, offset : offset + length].reshape(
          ny, s.size, s.k_pad, b_len * nx
      )
      offset += length
      if window[1] is not None:
        x = x + window[1]
      x = (x * w_z[:, :, jnp.newaxis, :]).sum(axis=1)[:, : s.k_raw]
      x = (
          x.reshape(ny, s.c, w_lat, b_len * nx) * w_rows[:, jnp.newaxis]
      ).sum(axis=2)
      outputs.append(x.reshape(ny, s.c, b_len, nx).transpose(2, 1, 0, 3))
    return windows, outputs

  _, outputs = lax.scan(
      body,
      [s.init() for s in streams],
      (
          blocks(jnp.asarray(levels)[:num_levels]),
          blocks(lon),
          blocks(sin_lat),
          blocks(sigma),
          [tuple(blocks(b) for b in bounds) for bounds in level_bounds],
          [
              None
              if cells is None
              else tuple(c.reshape((-1, b_len) + c.shape[1:]) for c in cells)
              for cells in level_cells
          ],
      ),
  )
  return [
      x.reshape((-1,) + x.shape[2:])[:num_levels].transpose(1, 0, 3, 2)
      for x in outputs
  ]
