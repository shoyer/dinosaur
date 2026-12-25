"""Value and gradient of one transport. bkgrad.py GRID L C NAME:key=val,..."""
import sys,json,time,jax,numpy as np,jax.numpy as jnp, flow
from dinosaur import semi_lagrangian as sl, semi_lagrangian_pallas as sp
g,z,F,*q=flow.setup(sys.argv[1],int(sys.argv[2]),int(sys.argv[3])); N=8; q=tuple(q)
for spec in sys.argv[4:]:
  name,rest=spec.split(':'); kw=dict(order='cubic',vertical_order='cubic',method='pallas'); w=2; jax.clear_caches()
  for kv in filter(None,rest.split(',')):
    k,v=kv.split('=')
    if k=='w': w=int(v)
    elif k=='lim': kw['limiter']='quasi_monotone'
    elif k in('_COMPACT','_ADJOINT_COMPACT'): assert hasattr(sp,k); setattr(sp,k,bool(int(v)))
    elif k=='v': kw['vertical_order']=v
    else: kw[k]=v
  kw.update(max_lat_shift=w,max_vertical_shift=w); f=lambda F,q: sl.interpolate_3d(F,g,*q,z,**kw)
  def fwd(F,q): return jax.lax.scan(lambda c,i:(c*.5+.5*f(c,(q[0]+1e-3*i,*q[1:])),None),F,jnp.arange(N,dtype=jnp.float32))[0]
  def grad(F,q):
    def body(c,i):
      a,ct,cq=c; y,vjp=jax.vjp(f,a,(q[0]+1e-3*i,*q[1:])); da,dq=vjp(ct); return (a*.5+.5*y,ct*.5+.5*da,jax.tree.map(jnp.add,cq,dq)),None
    return jax.lax.scan(body,(F,F*1e-2,jax.tree.map(jnp.zeros_like,q)),jnp.arange(N,dtype=jnp.float32))[0]
  try:
    r=dict(name=name,grid=sys.argv[1])
    for tag,h in (('fwd',fwd),('grad',grad)):
      c=jax.jit(h).lower(F,q).compile(); run=lambda: jax.device_get(jax.tree.map(lambda x:x.ravel()[:4],c(F,q))); run(); T=[]
      for _ in range(7): t=time.perf_counter(); run(); T.append((time.perf_counter()-t)/N*1e3)
      r[tag]=round(float(np.median(T)),3); r[tag+'_spread']=[round(min(T),3),round(max(T),3)]
    print(json.dumps(r),flush=True)
  except Exception as e: print(json.dumps(dict(name=name,error=str(e)[:500])),flush=True)
