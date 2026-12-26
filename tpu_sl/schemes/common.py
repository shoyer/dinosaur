"""Shared full-step setup (same physics as perf/shift.py)."""
import json, os, sys, time
import jax, numpy as np, jax.numpy as jnp
from dinosaur import coordinate_systems as cs, hybrid_coordinates as hc, spherical_harmonic as sh, primitive_equations as pe
from dinosaur import primitive_equations_states as pes, time_integration as ti, units, scales, xarray_utils as xu
specs = units.SimUnits.from_si()
def _trunc(M, nlat): return classmethod(lambda cls, **k: cls(longitude_wavenumbers=M, total_wavenumbers=M+1, longitude_nodes=2*nlat, latitude_nodes=nlat, latitude_spacing='gauss', **k))
sh.Grid.TL126 = _trunc(127, 128); sh.Grid.TL254 = _trunc(255, 256); sh.Grid.TL119 = _trunc(120, 128); sh.Grid.Q126 = classmethod(lambda cls, **k: cls.with_wavenumbers(126, dealiasing='quadratic', **k)); sh.Grid.Q254 = classmethod(lambda cls, **k: cls.with_wavenumbers(254, dealiasing='quadratic', **k)); sh.Grid.Q62 = classmethod(lambda cls, **k: cls.with_wavenumbers(62, dealiasing='quadratic', **k))
mn = lambda x: float(specs.nondimensionalize(x * scales.units.minute))
f32 = lambda t: jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), t)

def setup(grid, K):
  g = getattr(sh.Grid, grid)(**(dict(spherical_harmonics_impl=sh.FastSphericalHarmonics) if os.environ.get('IMPL') == 'fast' else {})); g = __import__('dataclasses').replace(g, basis_as_jax_arrays=True) if os.environ.get('BJ') else g; v = hc.HybridCoordinates.ecmwf137_interpolated(K, p_top=10.); c = cs.CoordinateSystem(g, v)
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

_setup_jw = setup
def setup(grid, K):
  """With env ERA=a or b: the ERA5 state in {ERA}_{grid}.npz, as in the notebooks."""
  g, c, s, aux, oro = _setup_jw(grid, K); case = os.environ.get('ERA')
  if not case: return g, c, s, aux, oro
  from dinosaur import filtering
  d = np.load(f'{case}_'+{'TL126':'TL127','TL119':'TL127','TL254':'TL255'}.get(grid,grid)+'.npz'); T = np.asarray(aux[xu.REF_TEMP_KEY]).reshape(-1, 1, 1)
  vor, div = sh.uv_nodal_to_vor_div_modal(g, jnp.asarray(d['u_component_of_wind']), jnp.asarray(d['v_component_of_wind']))
  s = pe.State(vorticity=vor, divergence=div, temperature_variation=g.to_modal(jnp.asarray(d['temperature'] - T, jnp.float32)),
               log_surface_pressure=g.to_modal(jnp.asarray(np.log(d['ps']), jnp.float32)), tracers={k: g.to_modal(jnp.asarray(d[k])) for k in ('specific_humidity', 'specific_cloud_liquid_water_content', 'specific_cloud_ice_water_content')})
  s = g.clip_wavenumbers(s)
  return g, c, f32(s), aux, filtering.exponential_filter(g, order=2)(g.to_modal(jnp.asarray(d['oro'])))
# Test grids at T126 / T62 on denser Gaussian grids, and PREC=tf32 for the precision NeuralGCM trains with.
def _g(M, nlat): return classmethod(lambda cls, **k: cls(longitude_wavenumbers=M, total_wavenumbers=M+1, longitude_nodes=2*nlat, latitude_nodes=nlat, latitude_spacing='gauss', **k))
for _n, _a in dict(TQ126=(127,192), TC126=(127,256), TL62=(63,64), TQ62=(63,96), TC62=(63,128), F84=(85,128), F62=(63,128), TQ254=(255,384)).items(): setattr(sh.Grid, _n, _g(*_a))
if os.environ.get('PREC') == 'tf32': sh.FAST_TRANSFORM_DOT_ALGORITHM = jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3
_setup0 = setup
def setup(grid, K):
  """ERA: the ERA5 state at 0.7 degrees, truncated to any grid."""
  case = os.environ.get('ERA')
  if not case: return _setup0(grid, K)
  from dinosaur import filtering
  g, c, s, aux, _ = _setup_jw(grid, K); big = sh.Grid.TL255(); d = np.load(f'{case}_TL255.npz'); d = {k: (d[k][0] if d[k].ndim == 4 else d[k]) for k in d.files}; T = np.asarray(aux[xu.REF_TEMP_KEY]).reshape(-1, 1, 1)
  if d['temperature'].shape[0] != len(T):  # The data has 32 levels: interpolate linearly in the vertical.
    eta = lambda v: (lambda e: (e[1:] + e[:-1]) / 2)(np.asarray(v.a_boundaries) / 1013.25 + np.asarray(v.b_boundaries)); old, new = eta(_setup_jw('TL31', d['temperature'].shape[0])[1].vertical), eta(c.vertical)
    j = np.clip(np.searchsorted(old, new) - 1, 0, len(old) - 2); w = np.clip((new - old[j]) / (old[j+1] - old[j]), 0, 1)[:, None, None]
    d = {k: (x[j] * (1 - w) + x[j+1] * w if x.ndim == 3 and x.shape[0] == len(old) else x) for k, x in d.items()}
  H = __import__('dataclasses').replace(g, spherical_harmonics_impl=sh.RealSphericalHarmonics); M, L = H.modal_shape
  tr = lambda x: g.to_modal(H.to_nodal(H.clip_wavenumbers(jnp.asarray(np.pad(np.asarray(x)[..., :M, :L], [(0,0)]*(x.ndim-2)+[(0,max(0,M-x.shape[-2])),(0,max(0,L-x.shape[-1]))])))))
  vor, div = sh.uv_nodal_to_vor_div_modal(big, jnp.asarray(d['u_component_of_wind'], jnp.float32), jnp.asarray(d['v_component_of_wind'], jnp.float32)); mod = lambda x: tr(big.to_modal(jnp.asarray(x, jnp.float32)))
  s = pe.State(vorticity=tr(vor), divergence=tr(div), temperature_variation=mod(d['temperature'] - T), log_surface_pressure=mod(np.log(d['ps'])), tracers={k: mod(d[k]) for k in ('specific_humidity', 'specific_cloud_liquid_water_content', 'specific_cloud_ice_water_content')})
  return g, c, f32(g.clip_wavenumbers(s)), aux, filtering.exponential_filter(g, order=2)(mod(d['oro']))
