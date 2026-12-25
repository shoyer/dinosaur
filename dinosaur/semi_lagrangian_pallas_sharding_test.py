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

"""Tests of the Pallas interpolation kernel on sharded grids.

The shards are fake CPU devices, on which the Pallas interpreter runs the
kernel.
"""

import dataclasses
import functools

from absl.testing import absltest
from absl.testing import parameterized
import chex
from dinosaur import semi_lagrangian
from dinosaur import semi_lagrangian_pallas
from dinosaur import semi_lagrangian_pallas_test
from dinosaur import spherical_harmonic
import jax
import jax.numpy as jnp
import numpy as np

_NUM_DEVICES = 8

try:
  chex.set_n_cpu_devices(_NUM_DEVICES)  # at top level for standalone pytest
except RuntimeError:
  pass  # The backend was initialized before; `setUp` checks the devices.


def _sharded(grid, z, x, y):
  devices = np.array(jax.devices()[: z * x * y]).reshape((z, x, y))
  mesh = jax.sharding.Mesh(devices, axis_names=['z', 'x', 'y'])
  return dataclasses.replace(
      grid,
      spmd_mesh=mesh,
      spherical_harmonics_impl=functools.partial(
          spherical_harmonic.FastSphericalHarmonics, nodal_shape_multiple=1
      ),
  )


class SemiLagrangianPallasShardingTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if len(jax.devices()) < _NUM_DEVICES:
      self.skipTest(f"needs {_NUM_DEVICES} devices")

  @parameterized.parameters(
      dict(z=1, x=1, y=2),
      dict(z=1, x=1, y=4),
      # Fewer rows per shard than the halo has.
      dict(z=1, x=1, y=8, latitudes=24),
      dict(z=2, x=1, y=1),
      # Fewer levels per shard than the halo has.
      dict(z=4, x=1, y=1, levels=12),
      dict(z=1, x=2, y=1),
      dict(z=2, x=2, y=2),
  )
  def test_values_and_gradients(self, z, x, y, latitudes=32, levels=16):
    grid = semi_lagrangian_pallas_test._grid(64, latitudes)
    fields, queries, nodes = semi_lagrangian_pallas_test._setup(
        grid, levels, 2, cells=2.5
    )
    weights = jax.tree.map(
        lambda x: jnp.asarray(
            np.random.default_rng(2).standard_normal(x.shape), x.dtype
        ),
        (fields, fields[1:]),
    )

    def run(grid):
      def interpolate(fields, *queries):
        return semi_lagrangian._interpolate_3d_mixed(
            fields,
            grid,
            *queries,
            nodes,
            order='cubic',
            vertical_order='cubic',
            limiter='quasi_monotone',
            limited_channel_start=1,
            trilinear_channel_start=1,
            limiter_bound_reference=100 * nodes**2,
            method='pallas',
            max_lat_shift=2,
            max_vertical_shift=2,
        )

      @jax.jit
      def values_and_gradients(*args):
        values, vjp = jax.vjp(interpolate, *args)
        return values, vjp(weights)

      return values_and_gradients(fields, *queries)

    expected = run(grid)
    actual = run(_sharded(grid, z, x, y))
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
      np.testing.assert_allclose(a, b, atol=1e-5 * np.abs(b).max())

  @parameterized.parameters(dict(x=1, y=2), dict(x=2, y=4))
  def test_midpoint_winds(self, x, y):
    grid = semi_lagrangian_pallas_test._grid(64, 32)
    fields, queries, _ = semi_lagrangian_pallas_test._setup(
        grid, 9, 3, cells=1.5
    )
    sigma_dot = jnp.concatenate([fields[0], fields[0, :1]]) / 30

    def run(grid):
      return jax.jit(
          lambda *args: semi_lagrangian_pallas.interpolate_3d_wind_and_sigma_dot(
              *args[:2],
              grid,
              *args[2:],
              *semi_lagrangian_pallas_test._nodes(9),
              max_lat_shift=1,
              max_vertical_shift=1,
          )
      )(fields, sigma_dot, *queries)

    expected = run(grid)
    actual = run(_sharded(grid, 1, x, y))
    for a, b in zip(actual, expected):
      np.testing.assert_allclose(a, b, atol=1e-5 * np.abs(b).max())


if __name__ == '__main__':
  absltest.main()
