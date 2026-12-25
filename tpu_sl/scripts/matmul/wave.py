"""9-day baroclinic wave with a tracer: accuracy of kernels in float32. usage: wave.py GRID K DAYS CONFIG... (name:x=...,interpolation_method=...); the first config is the reference.
Reports ps difference (hPa), tracer rms difference and global tracer mass drift; 'pert' perturbs ln(ps) by one float32 rounding (noise floor)."""
import sys, json, jax
from common import *
import opts
GN, K, D = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); g, c, s, aux, oro = setup(GN, K); v = c.vertical
lon, sl = g.nodal_mesh; lat = np.arcsin(sl); q = np.exp(-((lat - .8) / .25) ** 2 - ((np.cos(lon - 1.) - 1) / .5) ** 2) * np.ones((K, 1, 1)) + .1
s = s.replace(tracers={'q': jnp.asarray(g.to_modal(jnp.asarray(q, jnp.float32)))})
W = np.asarray(g.quadrature_weights if hasattr(g, 'quadrature_weights') else np.cos(lat)); W = np.broadcast_to(W, g.nodal_shape) / np.broadcast_to(W, g.nodal_shape).sum()
hpa = float(specs.nondimensionalize(1e2 * scales.units.Pa)); a = np.asarray(v.a_boundaries, float); b = np.asarray(v.b_boundaries, float)
ps = lambda s: np.exp(np.asarray(g.to_nodal(s.log_surface_pressure), float))[0] / hpa
def mass(s):
  p = ps(s); dp = np.diff(a)[:, None, None] + np.diff(b)[:, None, None] * p if a.max() > 1 else np.diff(b)[:, None, None] * p
  return float((W * (dp * np.asarray(g.to_nodal(s.tracers['q']), float)).sum(0)).sum())
n = 48; ref = None; m0 = mass(s)
for cfg in sys.argv[4:]:
  name, rest = cfg.split(':'); kw = dict(kv.split('=') for kv in filter(None, rest.split(','))); w = int(kw.pop('w', 2)); pert = kw.pop('pert', 0)
  opts.apply(kw.pop('x', '')); kw.setdefault('vertical_interpolation_order', 'cubic')
  step, _ = make_step(c, aux, oro, 'sl', max_lat_shift=w, max_vertical_shift=w, **kw); f = compiled(step, n, s); x = s
  if pert: x = s.replace(log_surface_pressure=s.log_surface_pressure * (1 + 1.2e-7))
  days = []
  for d in range(D):
    x = f(x); P = ps(x); Q = np.asarray(g.to_nodal(x.tracers['q']), float); days.append((P, Q, mass(x)))
  ref = ref or days; r = lambda e: round(float(np.sqrt((W * e ** 2).sum(-1).sum(-1).mean())), 7)
  print(json.dumps(dict(name=name, grid=GN, days=[1, 3, 6, D], ps_min=round(float(days[-1][0].min()), 3), ps_rms_vs_ref=[r(days[d - 1][0] - ref[d - 1][0]) for d in (1, 3, 6, D)], q_rms_vs_ref=[r(days[d - 1][1] - ref[d - 1][1]) for d in (1, 3, 6, D)], mass_drift=[round(days[d - 1][2] / m0 - 1, 8) for d in (1, 3, 6, D)])), flush=True)
