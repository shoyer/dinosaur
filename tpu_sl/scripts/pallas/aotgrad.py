"""AOT compile of the gradient of one transport. aotgrad.py GRID L C [lim]"""
import sys,time; O='$OPT'; sys.path[:0]=[O+'/pallas']
import aot,jax,jax.numpy as jnp,numpy as np; from unittest import mock
from dinosaur import semi_lagrangian as sl, spherical_harmonic as sh
g=getattr(sh.Grid,sys.argv[1])(); L,C=int(sys.argv[2]),int(sys.argv[3]); z=(np.arange(L)+.5)/L
kw=dict(order='cubic',vertical_order='cubic',method='pallas',max_lat_shift=2,max_vertical_shift=2)
if 'lim' in sys.argv: kw['limiter']='quasi_monotone'
def f(F,q,ct): return jax.vjp(lambda F,q: sl.interpolate_3d(F,g,*q,z,**kw),F,q)[1](ct)
S=lambda *s: jax.ShapeDtypeStruct(s,jnp.float32,sharding=aot.sh); a=(S(C,L,*g.nodal_shape),(S(L,*g.nodal_shape),)*3,S(C,L,*g.nodal_shape))
with mock.patch.object(jax,'default_backend',return_value='tpu'):
  t=time.time()
  try: c=jax.jit(f).lower(*a).compile(); h=c.as_text(); print('compiled',round(time.time()-t),'s temp MiB',c.memory_analysis().temp_size_in_bytes>>20,'kernels',h.count('custom_call_target="tpu_custom_call"'))
  except Exception as e: print('FAILED',type(e).__name__,str(e)[:1500])
