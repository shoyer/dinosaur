"""Is the pallas-gather difference float32 rounding? Errors of both against a float64 gather. f64check.py 32|64"""
import sys,os; O='$OPT/pallas'; m=sys.argv[1]
import jax,numpy as np,jax.numpy as jnp
if m=='64': jax.config.update('jax_enable_x64',True)
from dinosaur import semi_lagrangian as sl, semi_lagrangian_pallas_test as t
CASES={'0:cubic S2':dict(),'1:vlinear S1':dict(shift=1,vertical_order='linear'),'2:cubic S1':dict(shift=1),'3:linear':dict(order='linear',vertical_order='linear'),'6:clamped':dict(cells=4)}
res={}
for name,kw in CASES.items():
  kw=dict(dict(order='cubic',vertical_order='cubic',shift=2,cells=1.0),**kw); s=kw['shift']; g=t._grid(128,32)
  f,q,z=t._setup(g,8,2,cells=kw['cells'])
  if m=='64': f,q=jax.tree.map(lambda x: jnp.asarray(x,jnp.float64),(f,q))
  def interp(f,g,q,method='gather'): return sl.interpolate_3d(f,g,*q,z,order=kw['order'],vertical_order=kw['vertical_order'],method=method,max_lat_shift=s,max_vertical_shift=s)
  r=t._reference
  if m=='64':
    import inspect; src=inspect.getsource(t._reference).replace('np.float32','np.float64'); ns=dict(vars(t)); exec(src,ns); r=ns['_reference']
  res[name+'|gather']=np.asarray(r(interp,f,g,q,s)); assert res[name+'|gather'].dtype==(np.float64 if m=='64' else np.float32)
  if m=='32': res[name+'|pallas']=np.asarray(interp(f,g,q,'pallas'))
if m=='32': np.savez(O+'/f32.npz',**res)
else:
  a=np.load(O+'/f32.npz')
  for name in CASES:
    e=res[name+'|gather']
    print(name,*(f"{k}: max {np.abs(a[name+'|'+k]-e).max():.2e} rms {np.sqrt(np.mean((a[name+'|'+k]-e)**2)):.2e};" for k in ('gather','pallas')),f"pallas-gather max {np.abs(a[name+'|pallas']-a[name+'|gather']).max():.2e}")
