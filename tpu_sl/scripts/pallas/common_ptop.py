"""Shared full-step setup (same physics as perf/shift.py)."""
import json, os, sys, time
import jax, numpy as np, jax.numpy as jnp
from dinosaur import coordinate_systems as cs, hybrid_coordinates as hc, spherical_harmonic as sh, primitive_equations as pe
from dinosaur import primitive_equations_states as pes, time_integration as ti, units, scales, xarray_utils as xu
specs = units.SimUnits.from_si()
mn = lambda x: float(specs.nondimensionalize(x * scales.units.minute))
f32 = lambda t: jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), t)

def setup(grid, K):
  g = getattr(sh.Grid, grid)(); v = hc.HybridCoordinates.ecmwf137_interpolated(K, p_top=float(os.environ.get('PTOP','10'))); c = cs.CoordinateSystem(g, v)
  st, aux = pes.steady_state_jw(c, specs); s0 = st(); p = pes.baroclinic_perturbation_jw(c, specs)
  s = f32(s0.replace(vorticity=s0.vorticity + p.vorticity, divergence=s0.divergence + p.divergence))
  s = s.replace(tracers={'q': jnp.zeros_like(s.vorticity)})
  oro = pe.truncated_modal_orography(aux[xu.OROGRAPHY], c)
  return g, c, s, aux, oro

def make_step(c, aux, oro, kind='sl', stepper='rk2', dt_min=30., **kw):
  g = c.horizontal
  if kind == 'eul':
    dt = mn(5. if g.longitude_wavenumbers > 100 else 10.)
    eq = pe.PrimitiveEquationsHybrid(aux[xu.REF_TEMP_KEY], oro, c, specs)
    fs = [ti.exponential_step_filter(g, dt, mn(1.33333), 10, .4)]
    return ti.step_with_filters(ti.imex_rk_sil3(eq, dt), fs), dt
  dt = mn(dt_min)
  eq = pe.SemiLagrangianPrimitiveEquationsHybrid(aux[xu.REF_TEMP_KEY], oro, c, specs, **kw)
  fs = [ti.exponential_step_filter(g, dt, mn(1.33333), 10, .4), ti.exponential_step_filter(g, dt, mn(40.), 3, 0.)]
  if stepper == 'settls':
    fs = [ti.settls_step_filter(f) for f in fs]
    return ti.step_with_filters(ti.semi_lagrangian_settls(eq, dt), fs), dt, jax.jit(ti.semi_lagrangian_settls_init(eq, dt))
  return ti.step_with_filters(ti.semi_lagrangian_crank_nicolson_rk2(eq, dt), fs), dt

def small(x):
  return (x[0] if isinstance(x, tuple) else x).log_surface_pressure

def compiled(step, n, s):
  return jax.jit(ti.repeated(step, n)).lower(s).compile()

def timeit(f, s, n, reps=5):
  jax.device_get(small(f(s))); T = []
  for _ in range(reps):
    t = time.perf_counter(); jax.device_get(small(f(s))); T.append((time.perf_counter() - t) / n * 1e3)
  return dict(ms=round(float(np.median(T)), 3), spread=[round(min(T), 3), round(max(T), 3)])

def capture(f, s, n, name, calls=1):
  """Profiles `calls` runs of the compiled function; writes out/NAME/... and the HLO text."""
  jax.device_get(small(f(s)))
  with jax.profiler.trace(f'out/{name}'):
    for _ in range(calls): x = f(s)
    jax.device_get(small(x))
  open(f'out/{name}/module.hlo.txt', 'w').write(f.as_text())
  json.dump(dict(steps=n * calls), open(f'out/{name}/meta.json', 'w'))
