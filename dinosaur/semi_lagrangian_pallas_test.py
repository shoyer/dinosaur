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

"""Tests of the Pallas interpolation kernel.

Off TPU the kernel runs in the Pallas interpreter, on small grids.
"""

import functools
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from dinosaur import semi_lagrangian
from dinosaur import semi_lagrangian_pallas
from dinosaur import spherical_harmonic
import jax
import jax.numpy as jnp
import numpy as np

_TINY = dict(longitude_wavenumbers=11, total_wavenumbers=12)


def _grid(longitude_nodes, latitude_nodes):
  return spherical_harmonic.Grid(
      longitude_nodes=longitude_nodes, latitude_nodes=latitude_nodes, **_TINY
  )


def _nodes(levels):
  boundaries = np.linspace(0, 1, levels + 1) ** 1.2
  return (boundaries[1:] + boundaries[:-1]) / 2, boundaries


def _setup(grid, levels, channels, *, cells=1.0, zonal=1.0, seed=0):
  """Random fields, and departure points of a smooth flow plus noise.

  Points are displaced by up to `cells` rows, whatever the direction.
  """
  rng = np.random.default_rng(seed)
  centers, _ = _nodes(levels)
  n_lon, n_lat = grid.nodal_shape
  lon, sin_lat = np.meshgrid(*grid.nodal_axes, indexing='ij')
  lat = np.arcsin(sin_lat)
  shape = (levels, n_lon, n_lat)

  def noise(scale):
    return scale * rng.uniform(-1, 1, shape)

  row = np.pi / n_lat
  arrival = np.stack(
      [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
  )
  east = np.stack([-np.sin(lon), np.cos(lon), 0 * lon])
  north = np.stack(
      [-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)]
  )
  distance = np.tan(row * cells * (0.7 * np.sin(2 * lon + lat) + noise(0.3)))
  direction = lon - lat + noise(0.5)
  u = zonal * distance * np.cos(direction)
  v = distance * np.sin(direction)
  point = (
      arrival[:, np.newaxis]
      + east[:, np.newaxis] * u
      + north[:, np.newaxis] * v
  )
  point /= np.linalg.norm(point, axis=0)
  k = np.arange(levels)[:, np.newaxis, np.newaxis]
  level = np.clip(k + cells * np.sin(lon + 2 * lat) + noise(0.5), 0, levels - 1)
  sigma = np.interp(level, np.arange(levels), centers)
  fields = 250 + 30 * rng.standard_normal((channels,) + shape)
  queries = (np.arctan2(point[1], point[0]), point[2], sigma)
  to_jax = lambda x: jnp.asarray(x, jnp.float32)
  return to_jax(fields), jax.tree.map(to_jax, queries), centers


def _reference(interpolate, fields, grid, queries, shift):
  """Interpolates by 'gather' from the thinned rows the kernel uses.

  Args:
    interpolate: function of (fields, grid, queries), for grid-aligned queries.
    fields: pytree of [..., lon, lat] fields.
    grid: the full grid.
    queries: departure points, [level, lon, lat] each.
    shift: latitude window half-width.

  Returns:
    The [..., lon, lat] outputs of `interpolate`.
  """
  segments = semi_lagrangian_pallas._segments(
      grid, shift, semi_lagrangian_pallas._max_lon_shift(shift)
  )
  result = None
  for segment in segments:
    stride = grid.longitude_nodes // segment.kept_lons
    kept = _grid(segment.kept_lons, grid.latitude_nodes)
    for first in range(stride):
      thinned = jax.tree.map(lambda x: x[..., ::stride, :], fields)  # pylint: disable=cell-var-from-loop
      points = jax.tree.map(lambda x: x[..., first::stride, :], queries)  # pylint: disable=cell-var-from-loop
      out = interpolate(thinned, kept, points)
      if result is None:
        result = jax.tree.map(
            lambda x: np.zeros(x.shape[:-2] + grid.nodal_shape), out
        )
      rows = np.s_[segment.start : segment.stop]
      for x, y in zip(jax.tree.leaves(result), jax.tree.leaves(out)):
        x[..., first::stride, rows] = y[..., rows]
  return result


class SemiLagrangianPallasTest(parameterized.TestCase):

  @parameterized.parameters(
      dict(order='cubic', vertical_order='cubic'),
      dict(order='cubic', vertical_order='linear', shift=1),
      dict(order='cubic', vertical_order='cubic', shift=1),
      dict(order='linear', vertical_order='linear'),
      # Partly filled registers, padded levels.
      dict(order='cubic', vertical_order='cubic', n_lon=96, levels=11),
      # Several longitudes per lane, several levels per sublane.
      dict(order='cubic', vertical_order='cubic', n_lon=256, levels=16, shift=1),
      # Displacements beyond the window are clamped.
      dict(order='cubic', vertical_order='cubic', cells=4, zonal=0.2),
  )
  def test_matches_gather(
      self, order, vertical_order, shift=2, n_lon=128, levels=8, cells=1.0, zonal=1.0
  ):
    grid = _grid(n_lon, 32)
    cells = {'cells': cells, 'zonal': zonal}
    fields, queries, nodes = _setup(grid, levels, 2, **cells)

    def interpolate(fields, grid, queries, method='gather'):
      return semi_lagrangian.interpolate_3d(
          fields,
          grid,
          *queries,
          nodes,
          order=order,
          vertical_order=vertical_order,
          method=method,
          max_lat_shift=shift,
          max_vertical_shift=shift,
      )

    expected = _reference(interpolate, fields, grid, queries, shift)
    actual = interpolate(fields, grid, queries, 'pallas')
    if cells['cells'] > shift:
      # Displacements across a pole, too far to represent, may differ.
      expected, actual = expected[..., 6:-6], actual[..., 6:-6]
    np.testing.assert_allclose(actual, expected, atol=2e-3)

  @parameterized.parameters(False, True)
  def test_limiter_and_trilinear(self, with_reference):
    grid = _grid(64, 32)
    fields, queries, nodes = _setup(grid, 9, 3)
    reference = np.linspace(-60, 20, 9) ** 2 / 50 if with_reference else None

    def interpolate(fields, grid, queries, method='gather'):
      return semi_lagrangian._interpolate_3d_mixed(
          fields,
          grid,
          *queries,
          nodes,
          order='cubic',
          vertical_order='cubic',
          limiter='quasi_monotone',
          limited_channel_start=1,
          trilinear_channel_start=2,
          limiter_bound_reference=reference,
          method=method,
          max_lat_shift=2,
          max_vertical_shift=2,
      )

    expected = _reference(interpolate, fields, grid, queries, 2)
    actual = interpolate(fields, grid, queries, 'pallas')
    np.testing.assert_allclose(actual[0], expected[0], atol=2e-3)
    np.testing.assert_allclose(actual[1], expected[1], atol=2e-3)

  @parameterized.parameters(8, 11)
  def test_midpoint_winds(self, levels):
    grid = _grid(128, 32)
    fields, queries, _ = _setup(grid, levels, 3)
    rng = np.random.default_rng(1)
    sigma_dot = rng.standard_normal((levels + 1,) + grid.nodal_shape)
    sigma_dot = jnp.asarray(sigma_dot, jnp.float32)

    def interpolate(module, fields, grid, queries):
      return module.interpolate_3d_wind_and_sigma_dot(
          *fields,
          grid,
          *queries,
          *_nodes(levels),
          max_lat_shift=1,
          max_vertical_shift=1,
      )

    fields = (fields, sigma_dot)
    matmul = functools.partial(
        interpolate, semi_lagrangian.semi_lagrangian_matmul
    )
    expected = _reference(matmul, fields, grid, queries, 1)
    actual = interpolate(semi_lagrangian_pallas, fields, grid, queries)
    np.testing.assert_allclose(actual[0], expected[0], atol=2e-3)
    np.testing.assert_allclose(actual[1], expected[1], atol=2e-5)

  def test_channel_chunks(self):
    grid = _grid(64, 32)
    fields, queries, nodes = _setup(grid, 8, 5)

    def run():
      jax.clear_caches()
      return semi_lagrangian.interpolate_3d(
          fields,
          grid,
          *queries,
          nodes,
          method='pallas',
          limiter='quasi_monotone',
          max_lat_shift=2,
          max_vertical_shift=2,
      )

    expected = run()
    with mock.patch.object(
        semi_lagrangian_pallas, '_SCRATCH_BYTES', 2**21
    ):
      actual = run()
    np.testing.assert_array_equal(actual, expected)

  def test_gradient_matches_matmul(self):
    grid = _grid(64, 32)
    fields, queries, nodes = _setup(grid, 8, 2)

    def loss(fields, queries, method):
      out = semi_lagrangian.interpolate_3d(
          fields,
          grid,
          *queries,
          nodes,
          order='cubic',
          vertical_order='cubic',
          limiter='quasi_monotone',
          limiter_bound_reference=nodes,
          method=method,
          max_lat_shift=2,
          max_vertical_shift=2,
      )
      return (0.5 * out**2).mean()

    expected, actual = [
        jax.grad(loss, argnums=(0, 1))(fields, queries, method)
        for method in ('matmul', 'pallas')
    ]
    # Not exact where sources are thinned.
    inner = np.s_[..., 9:-9]
    for x, y in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
      x, y = x[inner], y[inner]
      np.testing.assert_allclose(x, y, atol=1e-3 * np.abs(y).max())

  def test_unsupported_inputs_fall_back(self):
    grid = _grid(64, 32)
    fields, queries, nodes = _setup(grid, 4, 1)  # Too few levels.
    expected, actual = [
        semi_lagrangian.interpolate_3d(
            fields, grid, *queries, nodes, method=method
        )
        for method in ('matmul', 'pallas')
    ]
    np.testing.assert_array_equal(actual, expected)


if __name__ == '__main__':
  absltest.main()
