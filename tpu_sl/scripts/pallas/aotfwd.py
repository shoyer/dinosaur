import sys,time; O='$OPT'; sys.path[:0]=[O+'/pallas']
import aot,jax,jax.numpy as jnp,numpy as np; from unittest import mock
from dinosaur import semi_lagrangian as sl, spherical_harmonic as sh, semi_lagrangian_pallas as sp
g=getattr(sh.Grid,sys.argv[1])(); L,C=int(sys.argv[2]),int(sys.argv[3]); z=(np.arange(L)+.5)/L; S=int(sys.argv[4]) if len(sys.argv)>4 else 2
if len(sys.argv)>5: sp._SCRATCH_BYTES=int(float(sys.argv[5])*2**20)
S_=lambda *s: jax.ShapeDtypeStruct(s,jnp.float32,sharding=aot.sh); a=(S_(C,L,*g.nodal_shape),)+(S_(L,*g.nodal_shape),)*3
f0=sp._make_kernels
def mk(l): print('kernel: channels',[s.channels for s in l.sources],'compact',l.compact,'ring regs',l.ring_registers(sum(s.channels for s in l.sources)),'M,P',l.lift.m,l.lift.p,flush=True); return f0(l)
sp._make_kernels=mk
with mock.patch.object(jax,'default_backend',return_value='tpu'):
  t=time.time()
  try: jax.jit(lambda f,*q: sl.interpolate_3d(f,g,*q,z,order='cubic',vertical_order='cubic',method='pallas',max_lat_shift=S,max_vertical_shift=S)).lower(*a).compile(); print('compiled',round(time.time()-t))
  except Exception as e:
    m=str(e); print('FAILED',m[:200]); i=m.find('Total'); print(m[-3500:])
