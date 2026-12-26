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

"""Functions that `jax.vmap` evaluates one batch member after the other.

A time step gets slower per member when `vmap` makes its arrays too large for
fast on-chip memory. `sequential(step_fn)` is the same function as `step_fn`,
except that `vmap` turns it into a loop, as if it was written with `lax.map`.
The same holds for its derivatives of any order, in forward and reverse mode.
Unlike with `lax.map`, the code that batches the step doesn't need to change:

  step_fn = sequential.sequential(time_integration.imex_rk_sil3(equation, dt))
  jax.vmap(model_that_uses_step_fn)(states)

Batch axes with an `spmd_axis_name` stay parallel, because their members are on
different devices. A sharded axis needs that name: without it, every device
would loop over all members.

This is a primitive with a jaxpr as its parameter. Its derivatives are two such
primitives: one that also returns the residuals, and a linear one that uses
them.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import functools
from typing import Any

import jax
from jax import lax
from jax.extend import core
from jax.interpreters import ad
from jax.interpreters import batching
from jax.interpreters import mlir
import jax.numpy as jnp


# Operations whose results are expensive to compute, compared to their size.
_EXPENSIVE_PRIMITIVES = (
    'dot_general',
    'semi_lagrangian_pallas',
)


def save_expensive(primitive: core.Primitive, *_, **__) -> bool:
  """Policy for `jax.checkpoint` that fits time steps.

  Reverse mode stores many arrays per step that are cheap functions of a few
  others. With this policy it only stores the results of matrix products, such
  as spherical harmonic transforms, and of the interpolation of semi-Lagrangian
  schemes, and recomputes the rest:

    step_fn = jax.checkpoint(step_fn, policy=sequential.save_expensive)

  Args:
    primitive: operation to decide about.

  Returns:
    Whether to store its results.
  """
  return primitive.name in _EXPENSIVE_PRIMITIVES


def sequential(function: Callable[..., Any]) -> Callable[..., Any]:
  """Returns `function`, but `vmap` evaluates it for one member at a time."""

  @functools.wraps(function)
  def wrapped(*args):
    leaves, structure = jax.tree.flatten(args)
    out_structure = None

    def flat_function(*leaves):
      nonlocal out_structure
      results = function(*jax.tree.unflatten(structure, leaves))
      results, out_structure = jax.tree.flatten(results)
      return results

    leaves = [jnp.asarray(x) for x in leaves]
    results = _bind(flat_function, leaves, linear=[False] * len(leaves))
    return jax.tree.unflatten(out_structure, results)

  return wrapped


def _bind(
    function: Callable[..., list[jax.Array]],
    args: Sequence[jax.Array],
    linear: Sequence[bool],
) -> list[jax.Array]:
  """Applies `function`, which is jointly linear in the arguments `linear`."""
  jaxpr = jax.make_jaxpr(function)(*args)
  return _sequential_p.bind(
      *jaxpr.consts,
      *args,
      jaxpr=jaxpr.jaxpr,
      linear=(False,) * len(jaxpr.consts) + tuple(linear),
  )


def _evaluate(*args, jaxpr, linear=()) -> list[jax.Array]:
  """Evaluates the function; its constants are the first arguments."""
  del linear
  num_consts = len(jaxpr.constvars)
  closed = core.ClosedJaxpr(jaxpr, list(args[:num_consts]))
  return core.jaxpr_as_fun(closed)(*args[num_consts:])


def _abstract_eval(*args, jaxpr, linear):
  del args, linear
  return [v.aval for v in jaxpr.outvars]


def _batching(axis_data, args, dims, *, jaxpr, linear):
  """Loops over the new axis."""
  if all(d is None for d in dims):
    results = _sequential_p.bind(*args, jaxpr=jaxpr, linear=linear)
    return results, [None] * len(results)
  # A named axis is sharded: its members belong to different devices, so they
  # must run at the same time.
  sharded = (
      axis_data.spmd_name is not None
      or getattr(axis_data, 'explicit_mesh_axis', None) is not None
  )
  if sharded:
    results = jax.vmap(
        functools.partial(_evaluate, jaxpr=jaxpr),
        in_axes=dims,
        spmd_axis_name=axis_data.spmd_name,
    )(*args)
    return results, [0] * len(results)

  def body(members):
    members = iter(members)
    member_args = [
        x if d is None else next(members) for x, d in zip(args, dims)
    ]
    return _sequential_p.bind(*member_args, jaxpr=jaxpr, linear=linear)

  results = lax.map(
      body, [jnp.moveaxis(x, d, 0) for x, d in zip(args, dims) if d is not None]
  )
  return results, [0] * len(results)


def _jvp(primals, tangents, *, jaxpr, linear):
  """Linearizes the function."""
  bind = functools.partial(_sequential_p.bind, jaxpr=jaxpr, linear=linear)
  active = [not isinstance(t, ad.Zero) for t in tangents]
  if all(l for l, a in zip(linear, active) if a):
    tangents = [
        ad.instantiate_zeros(t) if l else x
        for x, t, l in zip(primals, tangents, linear)
    ]
    return bind(*primals), bind(*tangents)

  tangent_jaxpr = None

  def forward(*args):
    nonlocal tangent_jaxpr

    def function(*active_args):
      active_args = iter(active_args)
      merged = [next(active_args) if a else x for x, a in zip(args, active)]
      return _evaluate(*merged, jaxpr=jaxpr)

    active_args = [x for x, a in zip(args, active) if a]
    results, tangent_function = jax.linearize(function, *active_args)
    # The constants of this jaxpr are the residuals.
    closed = jax.make_jaxpr(tangent_function)(*active_args)
    tangent_jaxpr = closed.jaxpr
    return [*results, *closed.consts]

  results = _bind(forward, primals, linear=[False] * len(primals))
  num_results = len(jaxpr.outvars)
  results, residuals = results[:num_results], results[num_results:]
  tangents = [t for t, a in zip(tangents, active) if a]
  tangents_out = _sequential_p.bind(
      *residuals,
      *tangents,
      jaxpr=tangent_jaxpr,
      linear=(False,) * len(residuals) + (True,) * len(tangents),
  )
  return results, tangents_out


def _transpose(cotangents, *args, jaxpr, linear):
  """Transposes the function with respect to its undefined arguments."""
  del linear
  undefined = [isinstance(x, ad.UndefinedPrimal) for x in args]
  known = [x for x, u in zip(args, undefined) if not u]
  avals = [x.aval for x, u in zip(args, undefined) if u]
  nonzero = [not isinstance(ct, ad.Zero) for ct in cotangents]
  cotangents = [ct for ct, n in zip(cotangents, nonzero) if n]

  def function(*args):
    known_args, cotangents = args[: len(known)], args[len(known) :]

    def linear_function(*linear_args):
      sources = iter(known_args), iter(linear_args)
      merged = [next(sources[u]) for u in undefined]
      results = _evaluate(*merged, jaxpr=jaxpr)
      return [y for y, n in zip(results, nonzero) if n]

    transposed = jax.linear_transpose(linear_function, *avals)
    return list(transposed(list(cotangents)))

  results = iter(
      _bind(
          function,
          [*known, *cotangents],
          linear=[False] * len(known) + [True] * len(cotangents),
      )
  )
  return [next(results) if u else None for u in undefined]


_sequential_p = core.Primitive('sequential')
_sequential_p.multiple_results = True
_sequential_p.def_impl(_evaluate)
_sequential_p.def_abstract_eval(_abstract_eval)
batching.fancy_primitive_batchers[_sequential_p] = _batching
ad.primitive_jvps[_sequential_p] = _jvp
ad.primitive_transposes[_sequential_p] = _transpose
# JAX >= 0.12 lowers functions with a transposed `jax.checkpoint` this way.
_sequential_p.to_lojax = _evaluate
mlir.register_lowering(_sequential_p, mlir.lower_fun(_evaluate))
