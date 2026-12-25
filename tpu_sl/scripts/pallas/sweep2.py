"""Does every kernel that the planner builds fit? Compiles each distinct one for v5e. sweep.py [plan]"""
import sys,time,json,warnings; O='$OPT'; sys.path[:0]=[O+'/pallas']
import aot,jax,jax.numpy as jnp,numpy as np; from unittest import mock
from dinosaur import semi_lagrangian as sl, spherical_harmonic as sh, semi_lagrangian_pallas as sp
PLAN='plan' in sys.argv; orig=sp._call_kernel; rec=[]
def fake(inputs,layout,interpret,out_ct=None):
  rec.append((jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape,x.dtype,sharding=aot.sh),(inputs,out_ct)),layout,out_ct is not None))
  if out_ct is None: return jnp.zeros((inputs[2].shape[0],sum(s.channels for s in layout.sources)*layout.lift.registers*8,128),jnp.float32)
  return tuple(jnp.zeros(x.shape,jnp.float32) for x in (*inputs[0],*inputs[1]))
def key(r):
  _,l,a=r; return (l.lift,tuple((s.channels,s.channels-s.limited_start,s.has_reference,s.extra_level,s.order) for s in l.sources),l.order,l.lat_shift,l.level_shift,l.compact,a)
done={}
def case(GN,L,C,S,Sz,order='cubic',vo='cubic',lim=None,ref=False,wind=False):
  g=getattr(sh.Grid,GN)(); z=(np.arange(L)+.5)/L; b=np.linspace(0,1,L+1); F=lambda *s: jax.ShapeDtypeStruct(s,jnp.float32); q=(F(L,*g.nodal_shape),)*3; rec.clear(); W=[]
  if wind: f=lambda u,w,*q: sp.interpolate_3d_wind_and_sigma_dot(u,w,g,*q,z,b,max_lat_shift=S,max_vertical_shift=Sz); a=(F(3,L,*g.nodal_shape),F(L+1,*g.nodal_shape),*q)
  else: f=lambda f,*q: sl.interpolate_3d(f,g,*q,z,order=order,vertical_order=vo,limiter=lim,limiter_bound_reference=z*50 if ref else None,method='pallas',max_lat_shift=S,max_vertical_shift=Sz); a=(F(C,L,*g.nodal_shape),*q)
  def both(*a): y,vjp=jax.vjp(f,*a); return y,vjp(y)
  name=f'{GN} L{L} C{C} S{S}/{Sz} {order}/{vo} lim={lim is not None} ref={ref} wind={wind}'
  with warnings.catch_warnings(record=True) as W, mock.patch.object(jax,'default_backend',return_value='tpu'):
    warnings.simplefilter('always'); jax.clear_caches()
    with mock.patch.object(sp,'_call_kernel',fake): jax.eval_shape(both,*a)
    fb=[str(w.message) for w in W if 'pallas' in str(w.message)]
    if fb: print('FALLBACK',name,fb[0][-70:],flush=True); return
    todo={}
    for r in rec: todo.setdefault(key(r),r)
    out=[]
    for k,(shapes,layout,adj) in todo.items():
      d=('A' if adj else 'F')+('c' if layout.compact else 'e')+f'{sum(s.channels for s in layout.sources)}ch M{layout.lift.m}P{layout.lift.p}'
      if PLAN: out.append(d); continue
      if k not in done:
        t=time.time(); inp,ct=shapes
        try: jax.jit(lambda i,c: orig(i,layout,False,c)).lower(inp,ct).compile(); done[k]=f'ok {time.time()-t:.0f}s'
        except Exception as e: done[k]='FAIL '+type(e).__name__+' '+str(e)[:90].replace('\n',' ')
      out.append(d+':'+done[k])
  print('FAIL' if any('FAIL' in o for o in out) else 'PASS',name,len(rec),'calls',out,flush=True)
L_='quasi_monotone'
cases=[dict(GN="TL127",L=32,C=5,S=30,Sz=6,lim=L_,ref=True),dict(GN="TL127",L=60,C=5,S=24,Sz=12,lim=L_,ref=True),dict(GN="TL255",L=137,C=5,S=12,Sz=12,lim=L_,ref=True),dict(GN="TL31",L=137,C=5,S=2,Sz=16,lim=L_,ref=True),dict(GN="TL127",L=32,C=5,S=2,Sz=30,lim=L_,ref=True),dict(GN="TL255",L=32,C=5,S=30,Sz=6,lim=L_,ref=True)]
cases0=[dict(GN='TL127',L=32,C=5,S=2,Sz=2,lim=L_,ref=True),dict(GN='TL127',L=32,C=5,S=2,Sz=2),dict(GN='TL127',L=32,C=3,S=1,Sz=1,wind=True),dict(GN='TL127',L=137,C=5,S=2,Sz=2,lim=L_,ref=True),dict(GN='TL127',L=137,C=3,S=1,Sz=1,wind=True),
 dict(GN='TL127',L=137,C=5,S=6,Sz=6,lim=L_,ref=True),dict(GN='TL127',L=32,C=12,S=6,Sz=6,lim=L_,ref=True),dict(GN='TL255',L=137,C=10,S=2,Sz=2,lim=L_,ref=True),dict(GN='TL255',L=137,C=5,S=6,Sz=6,lim=L_,ref=True),
 dict(GN='TL127',L=56,C=5,S=2,Sz=2),dict(GN='TL127',L=64,C=5,S=4,Sz=4,lim=L_),dict(GN='TL511',L=137,C=5,S=2,Sz=2,lim=L_,ref=True),dict(GN='TL511',L=137,C=5,S=6,Sz=6,lim=L_,ref=True),dict(GN='TL63',L=137,C=10,S=2,Sz=2,lim=L_,ref=True),
 dict(GN='TL63',L=32,C=20,S=2,Sz=2,lim=L_),dict(GN='TL127',L=32,C=5,S=12,Sz=2,lim=L_,ref=True),dict(GN='TL127',L=32,C=5,S=2,Sz=12,lim=L_,ref=True),dict(GN='TL127',L=137,C=5,S=12,Sz=12,lim=L_,ref=True),dict(GN='TL127',L=137,C=5,S=20,Sz=20,lim=L_,ref=True),
 dict(GN='TL255',L=137,C=5,S=20,Sz=20),dict(GN='TL127',L=40,C=5,S=3,Sz=3,order='linear',vo='linear'),dict(GN='TL127',L=137,C=5,S=2,Sz=2,order='linear',vo='linear'),dict(GN='TL31',L=20,C=5,S=2,Sz=2,lim=L_),dict(GN='TL31',L=32,C=5,S=12,Sz=2),dict(GN='TL127',L=8,C=40,S=2,Sz=2,lim=L_,ref=True)]
for c in cases:
  try: case(**c)
  except AttributeError as e: print('SKIP',c,str(e)[:100])
