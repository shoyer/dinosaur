"""Remat variants, applied from outside: apply(kind) before the step is built, wrap(step, kind) after."""
import jax, functools
from dinosaur import lagrange_interpolation as LI, semi_lagrangian as SL, primitive_equations as PE
from jax import lax
ORIG = {}
def _set(o, n, v): ORIG.setdefault((o, n), getattr(o, n)); setattr(o, n, v)
def reset():
  for (o, n), v in ORIG.items(): setattr(o, n, v)
def _ck(fn, n):  # checkpoint in the first n positional arguments that are arrays or pytrees; the rest is static
  @functools.wraps(fn)
  def w(*a, **k):
    dyn = {i: x for i, x in enumerate(a[:n]) if _dyn(x)}
    kd = {i: x for i, x in k.items() if isinstance(x, jax.core.Tracer) or (isinstance(x, tuple) and any(isinstance(y, jax.core.Tracer) for y in x))}
    def f(dyn, kd): return fn(*[dyn.get(i, x) if i in dyn else x for i, x in enumerate(a)], **{**k, **kd})
    return jax.checkpoint(f)(dyn, kd)
  return w
def _dyn(x): return any(isinstance(l, jax.core.Tracer) for l in jax.tree.leaves(x))
class _Lax:
  def __getattr__(self, n): return getattr(lax, n)
  def scan(self, f, *a, **k): return lax.scan(jax.checkpoint(f, prevent_cse=False), *a, **k)
def apply(kind):
  reset(); parts = kind.split('+')
  cap = [p for p in parts if p.startswith('cap')]
  if cap:  # timing only, wrong physics: cap the displacement in longitude cells
    import inspect, math, jax.numpy as jnp
    m = SL._windowed_module('pallas'); C = float(cap[0][3:])
    def capped(fn):
      sig = inspect.signature(fn)
      def w(*a, **k):
        b = sig.bind(*a, **k); g = b.arguments['grid']; lon = b.arguments['lon']; x = jnp.asarray(g.nodal_axes[0], jnp.float32)[:, None]; r = C * 2 * math.pi / g.longitude_nodes
        d = lon - x; d = d - 2 * math.pi * jnp.round(d / (2 * math.pi)); b.arguments['lon'] = x + jnp.clip(d, -r, r); return fn(*b.args, **b.kwargs)
      return w
    for n in ('interpolate_3d_grid', 'interpolate_2d_grid_levels', 'interpolate_3d_wind_and_sigma_dot'): _set(m, n, capped(getattr(m, n)))
  if 'lvl' in parts: _set(LI, 'lax', _Lax())  # each vertical stencil level of the gather
  if 'int' in parts:  # each interpolation call
    for n in ('interpolate_3d_gather', 'interpolate_2d_gather', 'interpolate_3d_wind_and_sigma_dot_gather'): _set(LI, n, _ck(getattr(LI, n), 5))
    m = SL._windowed_module('pallas')
    for n in ('interpolate_3d_grid', 'interpolate_2d_grid_levels'): _set(m, n, _ck(getattr(m, n), 5))
  if 'eq' in parts:  # each method of the equations
    for C in (PE.PrimitiveEquationsHybrid, PE.SemiLagrangianPrimitiveEquationsHybrid):
      for n in ('departure_points', 'semi_lagrangian_transport', 'nonadvective_terms_and_velocities', 'explicit_terms', 'implicit_terms', 'implicit_inverse'):
        if n in C.__dict__: _set(C, n, _method(C.__dict__[n]))
def _method(fn):
  @functools.wraps(fn)
  def w(self, *a, **k):
    dyn = {i: x for i, x in enumerate(a) if _dyn(x)}
    return jax.checkpoint(lambda d: fn(self, *[d.get(i, x) for i, x in enumerate(a)], **k))(dyn)
  return w
HEAVY = ('dot_general', 'fft', 'matrix_einsum', 'semi_lagrangian_pallas', 'xla_call')
def wrap(step, kind):
  parts = kind.split('+')
  if 'heavy' in parts: return jax.checkpoint(step, policy=lambda p, *a, **k: p.name in HEAVY)
  if 'step' in parts: return jax.checkpoint(step)
  return step
