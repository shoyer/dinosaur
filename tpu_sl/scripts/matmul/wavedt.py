"""9-day baroclinic wave with a tracer: error of time steppers. wavedt.py GRID K DAYS name:kind,dt[,stepper] ...; the first two are references."""
import sys, json, jax
from common import *
GN, K, D = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); g, c, s, aux, oro = setup(GN, K)
lon, sl = g.nodal_mesh; lat = np.arcsin(sl); q = np.exp(-((lat - .8) / .25) ** 2 - ((np.cos(lon - 1.) - 1) / .5) ** 2) * np.ones((K, 1, 1)) + .1
s = s.replace(tracers={'q': jnp.asarray(g.to_modal(jnp.asarray(q, jnp.float32)))})
W = np.broadcast_to(np.cos(lat), g.nodal_shape); W = W / W.sum()
hpa = float(specs.nondimensionalize(1e2 * scales.units.Pa)); K0 = float(specs.nondimensionalize(1 * scales.units.degK)); ms = float(specs.nondimensionalize(1 * scales.units.m / scales.units.s))
ps = lambda s: np.exp(np.asarray(g.to_nodal(s.log_surface_pressure), float))[0] / hpa
r = lambda e: float(np.sqrt((W * e ** 2).sum((-2, -1)).mean()))
runs = {}
for cfg in sys.argv[4:]:
  name, rest = cfg.split(':'); kind, dt, *st = rest.split(','); dt = float(dt)
  if kind == 'eul':
    dt = 5.; made = make_step(c, aux, oro, 'eul')
  else: made = make_step(c, aux, oro, 'sl', stepper=st[0] if st else 'rk2', dt_min=dt, max_lat_shift=2, max_vertical_shift=2, vertical_interpolation_order='cubic', interpolation_method='pallas')
  x = made[2](s) if len(made) > 2 else s; f = compiled(made[0], round(1440 / dt), x); days = []
  for d in range(D):
    x = f(x); y = x[0] if isinstance(x, tuple) else x
    days.append((ps(y), np.asarray(g.to_nodal(y.temperature_variation), float) / K0, np.asarray(g.to_nodal(y.tracers['q']), float), np.asarray(g.to_nodal(y.vorticity), float)))
  runs[name] = days; at = [d for d in (1, 3, 6, D)]; refs = list(runs)[:2]
  print(json.dumps(dict(name=name, dt=dt, ps_min=[round(float(days[d - 1][0].min()), 2) for d in at], **{f'{v}_vs_{b}': [float(f'{r(days[d - 1][i] - runs[b][d - 1][i]):.3g}') for d in at] for b in refs if b != name for i, v in enumerate(('ps', 'T', 'q', 'vor'))})), flush=True)
