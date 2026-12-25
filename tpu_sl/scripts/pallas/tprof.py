import sys,time,contextlib; sys.path.insert(0,'.')
import jax,jax.numpy as jnp,numpy as np
from dinosaur import semi_lagrangian as sl, semi_lagrangian_pallas_test as t, semi_lagrangian_pallas as sp
if hasattr(sp,'_INTERPRET'): sp._INTERPRET=True
def go(name,n,m,L,C,S,Sz,lim=None,scratch=None,slab=None,order='cubic',vo='linear',grad=True):
  jax.clear_caches(); old=sp._SCRATCH_BYTES,sp._SLAB_LEVELS
  if scratch: sp._SCRATCH_BYTES=scratch*1024
  if slab: sp._SLAB_LEVELS=(slab,)
  g=t._grid(n,m); f,q,z=t._setup(g,L,C)
  F=lambda f,*q: sl.interpolate_3d(f,g,*q,z,order=order,vertical_order=vo,method='pallas',limiter=lim,max_lat_shift=S,max_vertical_shift=Sz)
  def run(*a): y,vjp=jax.vjp(F,*a); return y,vjp(y-250)
  h=jax.jit(run if grad else F); t0=time.time(); lo=h.lower(f,*q); t1=time.time(); c=lo.compile(); t2=time.time(); jax.block_until_ready(c(f,*q)); t3=time.time()
  segs=len(sp._segments(g,S,sp._max_lon_shift(S)))
  print(f'{name:28s} {n}x{m} L{L} C{C} S{S} segs {segs} trace {t1-t0:.1f} compile {t2-t1:.1f} run {t3-t2:.1f}',flush=True); sp._SCRATCH_BYTES,sp._SLAB_LEVELS=old
for a in (dict(name='grad',n=64,m=32,L=8,C=2,S=2,Sz=2),dict(name='fwd',n=64,m=32,L=8,C=2,S=2,Sz=2,grad=False),dict(name='grad small',n=32,m=16,L=8,C=2,S=2,Sz=2),dict(name='grad small S1',n=32,m=16,L=8,C=2,S=1,Sz=1),dict(name='grad small linear',n=32,m=16,L=8,C=2,S=1,Sz=1,order='linear'),dict(name='grad small lim',n=32,m=16,L=8,C=2,S=2,Sz=2,lim='quasi_monotone'),dict(name='compact 5ch lim',n=64,m=32,L=8,C=5,S=2,Sz=2,lim='quasi_monotone',scratch=1280),dict(name='compact small 2ch',n=32,m=16,L=8,C=2,S=2,Sz=2,scratch=1280)): go(**a)
