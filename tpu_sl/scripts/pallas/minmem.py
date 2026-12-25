"""Smallest scoped VMEM limit for which a kernel compiles, against the estimate. minmem.py n_lon n_lat L C S Sz adj compact [fails]"""
import sys,time,dataclasses; O='$OPT'; sys.path[:0]=[O+'/pallas']
import aot,plan,jax,jax.numpy as jnp,numpy as np
from dinosaur import semi_lagrangian_pallas as sp
from unittest import mock
v=[int(x) for x in sys.argv[1:9]]; lim=len(sys.argv)<10
l=dataclasses.replace(plan.lay(*v[:6],lim=lim,ref=lim),compact=bool(v[7])); adj=bool(v[6])
with mock.patch.object(sp,'_fit_ring',lambda l,a:l): e=plan.est(l,adj)[1]
F=lambda *s: jax.ShapeDtypeStruct(s,jnp.float32,sharding=aot.sh); s=l.sources[0]; li=l.lift; n=v[1]
fields=(F(l.num_steps,s.channels*l.ring_levels*li.p*8,128),); q=(F(n,li.registers*8,128),)*3
tab=jax.eval_shape(lambda: sp._latitude_table(plan_g,l.order,np.arange(n),l.lat_shift,jnp.float32)) if 0 else None
import inspect
rec={}
class Stop(Exception): pass
orig=sp._call_kernel
def fake(inputs,layout,interpret,out_ct=None):
  rec['i']=jax.tree.map(lambda x: F(*x.shape),inputs); rec['l']=layout; raise Stop
from dinosaur import spherical_harmonic as sh
g=sh.Grid(longitude_wavenumbers=8,total_wavenumbers=9,longitude_nodes=v[0],latitude_nodes=v[1]); L=v[2]; z=(np.arange(L)+.5)/L
from dinosaur import semi_lagrangian as sl
with mock.patch.object(sp,'_call_kernel',fake),mock.patch.object(jax,'default_backend',return_value='tpu'),mock.patch.object(sp,'_SLAB_LEVELS',(999,)),mock.patch.object(sp,'_SCRATCH_BYTES',2**40):
  try: jax.eval_shape(lambda f,*q: sl.interpolate_3d(f,g,*q,z,order='cubic',vertical_order='cubic',limiter='quasi_monotone' if lim else None,limiter_bound_reference=z*50 if lim else None,method='pallas',max_lat_shift=v[4],max_vertical_shift=v[5]),F(v[3],L,*g.nodal_shape),*(F(L,*g.nodal_shape),)*3)
  except Stop: pass
inp=rec['i']; l=dataclasses.replace(rec['l'],compact=bool(v[7]))
ct=F(n,s.channels*li.registers*8,128) if adj else None
low=jax.jit(lambda i,c: orig(i,l,False,c)).lower(inp,ct)
def ok(kib):
  t=time.time()
  try: low.compile(compiler_options={'xla_tpu_scoped_vmem_limit_kib':str(kib)}); r=True
  except Exception as ex:
    r=False
    if 'emOom' not in str(ex): print(str(ex)[:500]); raise
  print(kib//4,r,round(time.time()-t),flush=True); return r
a,b=e-200,e+800
while b-a>30:
  c=(a+b)//2
  if ok(c*4): b=c
  else: a=c
print('RESULT',v,lim,'M,P',li.m,li.p,'estimate',e,'actual <=',b,'>',a,'missing',(a+b)//2-e)
