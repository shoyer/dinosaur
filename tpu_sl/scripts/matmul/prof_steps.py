"""Times and profiles full steps. usage: prof_steps.py GRID K N CONFIG...   CONFIG = name:kind[,key=value...]"""
import sys, json, jax
from common import *
import opts
GN, K, N = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
g, c, s, aux, oro = setup(GN, K)
for cfg in sys.argv[4:]:
  name, rest = cfg.split(':'); kind, *kvs = rest.split(',')
  kw = dict(kv.split('=') for kv in kvs); kw = {k: int(v) if v.isdigit() else v for k, v in kw.items()}
  if 'w' in kw: w = kw.pop('w'); kw.update(max_lat_shift=w, max_vertical_shift=kw.pop('wz', w))
  if 'v' in kw: kw['vertical_interpolation_order'] = kw.pop('v')
  prof = kw.pop('prof', 1); s0 = s; x = kw.pop('x', ''); opts.apply(x)
  r = make_step(c, aux, oro, kind, **kw); step = r[0]
  if len(r) == 3: s0 = r[2](s)
  n = N * 8 if kind == 'eul' else N
  t = time.time(); f = compiled(step, n, s0); tc = time.time() - t
  print(json.dumps(dict(name=name, grid=GN, K=K, kind=kind, x=x, kw=kw, compile_s=round(tc, 1), **timeit(f, s0, n))), flush=True)
  if prof: capture(f, s0, n, f'{GN}_{name}')
