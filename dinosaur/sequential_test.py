# Copyright 2026 Google LLC

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     https://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for sequential."""

from absl.testing import absltest
from absl.testing import parameterized
import chex
from dinosaur import sequential
import jax
import jax.numpy as jnp
import numpy as np


chex.set_n_cpu_devices(8)  # set at top level so it works in pytest


def _function(x, inputs):
  scale = inputs['scale']
  return {'product': jnp.sin(x) * scale**2, 'sum': jnp.cumsum(x * scale)}


_wrapped_function = sequential.sequential(_function)


def _batched(function):
  """Batches both arguments, then only the first one."""
  inner = jax.vmap(function, (0, {'scale': 0}))
  outer = jax.vmap(inner, (0, None))
  return lambda x, scale: outer(x, {'scale': scale})


def _loss(function):
  def loss(x, scale):
    results = _batched(function)(x, scale)
    return (results['product'] ** 2).sum() + 2 * (results['sum'] ** 3).sum()

  return loss


def _member_gradient(function):
  def loss(x, inputs):
    results = function(x, inputs)
    return (results['product'] * results['sum']).sum()

  return _batched(jax.grad(loss, (0, 1)))


def _forward_over_reverse(function):
  def result(x, scale):
    return jax.jvp(jax.grad(_loss(function), (0, 1)), (x, scale), (x, scale))

  return result


def _reverse_over_forward(function):
  def directional(x, scale):
    return jax.jvp(_loss(function), (x, scale), (x, scale))[1]

  return jax.grad(directional, (0, 1))


_TRANSFORMS = {
    'values': _batched,
    'gradient': lambda f: jax.grad(_loss(f), (0, 1)),
    'gradient_of_one': lambda f: jax.grad(_loss(f)),
    'remat': lambda f: jax.grad(jax.checkpoint(_loss(f)), (0, 1)),
    'member_gradient': _member_gradient,
    'hessian': lambda f: jax.hessian(_loss(f), (0, 1)),
    'forward_over_reverse': _forward_over_reverse,
    'reverse_over_forward': _reverse_over_forward,
}


class SequentialTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    rng = np.random.default_rng(0)
    self.x = jnp.asarray(rng.normal(size=(2, 3, 5)), jnp.float32)
    self.scale = jnp.asarray(rng.normal(size=(3, 5)), jnp.float32)

  @parameterized.product(transform=list(_TRANSFORMS), jit=[False, True])
  def test_matches_function(self, transform, jit):
    transform = _TRANSFORMS[transform]
    actual_fn = transform(_wrapped_function)
    if jit:
      actual_fn = jax.jit(actual_fn)
    actual = actual_fn(self.x, self.scale)
    expected = transform(_function)(self.x, self.scale)
    jax.tree.map(
        lambda x, y: np.testing.assert_allclose(x, y, rtol=1e-3, atol=1e-3),
        actual,
        expected,
    )

  def test_loops(self):
    gradient = jax.grad(_loss(_wrapped_function), (0, 1))
    text = jax.jit(gradient).lower(self.x, self.scale).as_text()
    self.assertIn('stablehlo.while', text)

  def test_no_loop_without_batch(self):
    def loss(x):
      return _wrapped_function(x, {'scale': self.scale[0]})['sum'].sum()

    text = jax.jit(jax.grad(loss)).lower(self.x[0, 0]).as_text()
    self.assertNotIn('stablehlo.while', text)

  def test_no_loop_over_named_axis(self):
    batched = jax.vmap(
        _wrapped_function, (0, {'scale': 0}), spmd_axis_name='ensemble'
    )
    inputs = {'scale': self.scale}
    text = jax.jit(batched).lower(self.x[0], inputs).as_text()
    self.assertNotIn('stablehlo.while', text)
    expected = jax.vmap(_function)(self.x[0], inputs)
    actual = batched(self.x[0], inputs)
    np.testing.assert_allclose(actual['sum'], expected['sum'], rtol=1e-5)

  def test_sharded_gradient(self):
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:2]), ['ensemble'])
    spec = jax.sharding.PartitionSpec('ensemble')

    def gradient(function):
      def loss(x):
        return (function(x, {'scale': self.scale[0]})['product'] ** 2).sum()

      return jax.vmap(jax.vmap(jax.grad(loss)))

    sharded = jax.shard_map(
        gradient(_wrapped_function), mesh=mesh, in_specs=spec, out_specs=spec
    )
    actual = jax.jit(sharded)(self.x)
    expected = gradient(_function)(self.x)
    np.testing.assert_allclose(actual, expected, rtol=1e-5)

  @parameterized.parameters(False, True)
  def test_save_expensive(self, batched):
    matrix = np.random.default_rng(1).normal(size=(5, 5)).astype(np.float32)

    def function(x):
      y = jnp.einsum('ij,...j->...i', matrix, jnp.sin(x))
      return jnp.exp(jnp.tanh(y**2)) * jnp.cos(y)

    checkpointed = sequential.sequential(
        jax.checkpoint(function, policy=sequential.save_expensive)
    )

    def gradient(function):
      function = jax.vmap(function) if batched else function
      return jax.grad(lambda x: (function(x) ** 2).sum())

    x = self.x[0]
    actual = jax.jit(gradient(checkpointed))(x)
    expected = jax.jit(gradient(function))(x)
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)

    def residual_size(function):
      _, vjp = jax.vjp(jax.vmap(function), x)
      return sum(y.size for y in jax.tree.leaves(vjp))

    self.assertLess(residual_size(checkpointed), residual_size(function))

  def test_closure(self):
    @jax.vmap
    def loss_gradient(x):
      scaled = sequential.sequential(lambda y: y**2 * x)
      return jax.grad(lambda y: scaled(y).sum())(x)

    np.testing.assert_allclose(loss_gradient(self.x), 2 * self.x**2, rtol=1e-5)


if __name__ == '__main__':
  absltest.main()
