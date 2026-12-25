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
from dinosaur import lagrange_interpolation
from dinosaur import semi_lagrangian
from dinosaur import semi_lagrangian_pallas
from dinosaur import spherical_harmonic
import jax
import jax.numpy as jnp
import numpy as np

# Tolerance relative to the standard deviation of the (white noise) fields. A
# float32 longitude is only accurate to about 1e-5 of a grid cell, over which
# such a field changes by a few standard deviations.
_TOLERANCE = 1e-4

_TINY = dict(longitude_wavenumbers=11, total_wavenumbers=12)


def _grid(longitude_nodes, latitude_nodes):
  return spherical_harmonic.Grid(
      longitude_nodes=longitude_nodes, latitude_nodes=latitude_nodes, **_TINY
  )


def _nodes(levels):
  boundaries = np.linspace(0, 1, levels + 1) ** 1.2
  return (boundaries[1:] + boundaries[:-1]) / 2, boundaries


def _setup(grid, levels, channels, *, cells=1.0, seed=0):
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
  u = distance * np.cos(direction)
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


@functools.partial(jax.jit, static_argnums=(0, 2, 4))
def _reference(interpolate, fields, grid, queries, shift):
  """Interpolates by 'gather' what the kernel does.

  That is, from the same thinned rows and at the same clamped longitudes.

  Args:
    interpolate: function of (fields, grid, queries), for grid-aligned queries.
    fields: pytree of [..., lon, lat] fields.
    grid: the full grid.
    queries: departure points, [level, lon, lat] each.
    shift: latitude window half-width.

  Returns:
    The [..., lon, lat] outputs of `interpolate`.
  """
  lon_shift = semi_lagrangian_pallas._max_lon_shift(shift)
  segments = semi_lagrangian_pallas._segments(grid, shift, lon_shift)
  result = None
  for segment in segments:
    stride = grid.longitude_nodes // segment.kept_lons
    kept = _grid(segment.kept_lons, grid.latitude_nodes)
    for first in range(stride):
      thinned = jax.tree.map(lambda x: x[..., ::stride, :], fields)  # pylint: disable=cell-var-from-loop
      lon, *points = [x[..., first::stride, :] for x in queries]
      arrival = kept.nodal_axes[0][:, np.newaxis].astype(np.float32)
      limit = 2 * np.pi * lon_shift / segment.kept_lons
      change = (lon - arrival + np.pi) % (2 * np.pi) - np.pi
      if limit < np.pi:
        lon = arrival + jnp.clip(change, -limit, limit)
      out = interpolate(thinned, kept, (lon, *points))
      if result is None:
        result = jax.tree.map(
            lambda x: jnp.zeros(x.shape[:-2] + grid.nodal_shape), out
        )
      rows = np.s_[segment.start : segment.stop]
      result = jax.tree.map(
          lambda x, y: x.at[..., first::stride, rows].set(y[..., rows]),  # pylint: disable=cell-var-from-loop
          result,
          out,
      )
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
      dict(
          order='cubic', vertical_order='cubic', n_lon=256, levels=16, shift=1
      ),
      # Displacements beyond the window are clamped.
      dict(order='cubic', vertical_order='cubic', cells=4),
      dict(order='linear', vertical_order='linear', n_lon=64, cells=12),
  )
  def test_matches_gather(
      self, order, vertical_order, shift=2, n_lon=128, levels=8, cells=1.0
  ):
    grid = _grid(n_lon, 32)
    fields, queries, nodes = _setup(grid, levels, 2, cells=cells)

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
    np.testing.assert_allclose(actual, expected, atol=30 * _TOLERANCE)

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
    np.testing.assert_allclose(actual[0], expected[0], atol=30 * _TOLERANCE)
    np.testing.assert_allclose(actual[1], expected[1], atol=30 * _TOLERANCE)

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
    np.testing.assert_allclose(actual[0], expected[0], atol=30 * _TOLERANCE)
    np.testing.assert_allclose(actual[1], expected[1], atol=_TOLERANCE)

  @parameterized.parameters(
      dict(scratch_kib=2800, compact=False),  # Several calls.
      dict(scratch_kib=1280, compact=True),  # No space for rotated copies.
      dict(scratch_kib=1280, compact=True, n_lon=96),
  )
  def test_little_scratch_memory(self, scratch_kib, compact, n_lon=64):
    grid = _grid(n_lon, 32)
    fields, queries, nodes = _setup(grid, 8, 5)

    def interpolate(*inputs):
      return semi_lagrangian.interpolate_3d(
          inputs[0],
          grid,
          *inputs[1:],
          nodes,
          method='pallas',
          limiter='quasi_monotone',
          max_lat_shift=2,
          max_vertical_shift=2,
      )

    @jax.jit
    def run(*inputs):
      values, vjp = jax.vjp(interpolate, *inputs)
      return values, vjp(values - 250)

    fit_ring = semi_lagrangian_pallas._fit_ring
    layouts = []

    def record(*args):
      layouts.append(fit_ring(*args))
      return layouts[-1]

    expected = run(fields, *queries)
    jax.clear_caches()
    with (
        mock.patch.object(
            semi_lagrangian_pallas, '_SCRATCH_BYTES', scratch_kib * 1024
        ),
        mock.patch.object(semi_lagrangian_pallas, '_fit_ring', record),
    ):
      actual = run(fields, *queries)
    jax.clear_caches()
    self.assertEqual({layout.compact for layout in layouts}, {compact})
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
      np.testing.assert_allclose(a, b, atol=1e-5 * np.abs(b).max())

  def test_slabs_of_levels(self):
    grid = _grid(64, 32)
    fields, queries, nodes = _setup(grid, 22, 3, cells=1.5)
    sigma_dot = jnp.concatenate([fields[0], fields[0, :1]])

    def interpolate(fields, sigma_dot, *queries):
      values = semi_lagrangian.interpolate_3d(
          fields,
          grid,
          *queries,
          nodes,
          method='pallas',
          max_lat_shift=2,
          max_vertical_shift=2,
      )
      winds = semi_lagrangian_pallas.interpolate_3d_wind_and_sigma_dot(
          fields,
          sigma_dot,
          grid,
          *queries,
          *_nodes(22),
          max_lat_shift=1,
          max_vertical_shift=1,
      )
      return values, winds

    def run():
      jax.clear_caches()
      values, vjp = jax.vjp(jax.jit(interpolate), fields, sigma_dot, *queries)
      return values, vjp(jax.tree.map(lambda x: x - 250, values))

    expected = run()
    with mock.patch.object(semi_lagrangian_pallas, '_SLAB_LEVELS', (16,)):
      actual = run()
    jax.clear_caches()
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
      np.testing.assert_allclose(a, b, atol=1e-5 * np.abs(b).max())

  @parameterized.parameters(
      dict(limiter=None),
      dict(limiter='quasi_monotone'),
      # Many queries are clamped, in every direction.
      dict(limiter=None, cells=4),
  )
  def test_gradient(self, limiter, cells=1.0):
    """The backward pass is the transpose of the derivative of the forward."""
    grid = _grid(64, 32)
    fields, queries, nodes = _setup(grid, 8, 2, cells=cells)
    reference = None if limiter is None else 100 * nodes**2

    def interpolate(fields, grid, queries, method='gather'):
      return semi_lagrangian._interpolate_3d_mixed(
          fields,
          grid,
          *queries,
          nodes,
          order='cubic',
          vertical_order='cubic',
          limiter=limiter,
          limited_channel_start=1,
          trilinear_channel_start=1,
          limiter_bound_reference=reference,
          method=method,
          max_lat_shift=2,
          max_vertical_shift=2,
      )

    def forward(inputs):
      return _reference(interpolate, inputs[0], grid, inputs[1:], 2)

    self._check_transpose(
        forward,
        lambda inputs: interpolate(inputs[0], grid, inputs[1:], 'pallas'),
        (fields, *queries),
    )

  def test_midpoint_winds_gradient(self):
    grid = _grid(64, 32)
    fields, queries, _ = _setup(grid, 8, 3, cells=1.5)
    rng = np.random.default_rng(1)
    sigma_dot = rng.standard_normal((9,) + grid.nodal_shape)
    inputs = (fields, jnp.asarray(sigma_dot, jnp.float32), *queries)

    def interpolate(module, fields, grid, queries):
      return module.interpolate_3d_wind_and_sigma_dot(
          *fields,
          grid,
          *queries,
          *_nodes(8),
          max_lat_shift=1,
          max_vertical_shift=1,
      )

    def gather(fields, grid, queries):
      return lagrange_interpolation.interpolate_3d_wind_and_sigma_dot_gather(
          *fields,
          grid,
          *queries,
          *_nodes(8),
          max_lat_shift=1,
          max_vertical_shift=1,
      )

    self._check_transpose(
        lambda x: _reference(gather, x[:2], grid, x[2:], 1),
        lambda x: interpolate(semi_lagrangian_pallas, x[:2], grid, x[2:]),
        inputs,
    )

  def _check_transpose(self, reference, function, inputs):
    """Compares `<J v, w>`, by `reference`, to `<v, J^T w>`, by `function`."""
    rng = np.random.default_rng(2)
    normal = lambda x: jnp.asarray(rng.standard_normal(x.shape), x.dtype)
    outputs, vjp = jax.vjp(jax.jit(function), inputs)
    w = jax.tree.map(normal, outputs)
    (gradient,) = vjp(w)

    def dot(xs, ys):
      products = jax.tree.map(lambda x, y: np.vdot(x, y), xs, ys)
      return sum(jax.tree.leaves(products))

    jvp = jax.jit(lambda v: jax.jvp(reference, (inputs,), (v,))[1])
    for n, x in enumerate(inputs):
      v = [jnp.zeros_like(y) for y in inputs]
      v[n] = normal(x)
      jv = jvp(tuple(v))
      scale = np.sqrt(dot(jv, jv) * dot(w, w))
      with self.subTest(f"input {n}"):
        np.testing.assert_allclose(
            dot(jv, w), dot(v[n], gradient[n]), atol=2e-5 * scale
        )

  @parameterized.named_parameters(
      ('few_levels', 32, 4, 2, 2, 'levels are too few'),
      ('small_grid', 16, 8, 7, 2, 'grid is too small'),
      ('tall_window', 32, 60, 2, 30, 'scratch memory'),
  )
  def test_unsupported_inputs_fall_back(
      self, num_lat, levels, lat_shift, level_shift, message
  ):
    grid = _grid(2 * num_lat, num_lat)
    fields, queries, nodes = _setup(grid, levels, 1)
    interpolate = functools.partial(
        semi_lagrangian.interpolate_3d,
        fields,
        grid,
        *queries,
        nodes,
        max_lat_shift=lat_shift,
        max_vertical_shift=level_shift,
    )
    with self.assertWarnsRegex(UserWarning, message):
      actual = interpolate(method='pallas')
    np.testing.assert_array_equal(actual, interpolate(method='matmul'))


if __name__ == '__main__':
  absltest.main()
