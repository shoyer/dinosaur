import sys,time,json,jax,numpy as np,jax.numpy as jnp
from dinosaur import semi_lagrangian as sl
import flow,k1
def bench(name,fn,F,q,N=10,R=6,ref=None,mask=None,prof=None):
  try:
    t0=time.time()
    @jax.jit
    def loop(F,q):
      def b(F,_): o=fn(F,q[0]+F[0,0,0,0]*1e-9,q[1],q[2]); return .5*(F+o),None
      return jax.lax.scan(b,F,None,length=N)[0]
    c=loop.lower(F,q).compile(); tc=time.time()-t0; g=lambda: jax.device_get(c(F,q)[0,0,0,:2]); g(); T=[]
    for _ in range(R): t=time.perf_counter(); g(); T.append((time.perf_counter()-t)/N*1e3)
    r=dict(name=name,ms=round(float(np.median(T)),3),lo=round(min(T),3),hi=round(max(T),3),compile_s=round(tc,1))
    if prof:
      with jax.profiler.trace(f'out/{prof}'): g()
      open(f'out/{prof}/module.hlo.txt','w').write(c.as_text()); json.dump(dict(steps=N),open(f'out/{prof}/meta.json','w'))
    if ref is not None:
      d=np.abs(np.asarray(jax.jit(fn)(F,*q))-ref); r['err_max_all']=float(d.max()); d=d[...,mask] if mask is not None else d; r['err_max']=float(d.max()); r['err_rms']=float(np.sqrt((d**2).mean()))
  except Exception as e: r=dict(name=name,error=str(e)[:900])
  print(json.dumps(r),flush=True); return r
if __name__=='__main__':
  import k2
  GN,L,C=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); fl=eval('dict('+(sys.argv[4] if len(sys.argv)>4 else '')+')'); g,z,F,*q=flow.setup(GN,L,C,**fl); q=tuple(q)
  kw=dict(order='cubic',vertical_order='cubic',max_lat_shift=2,max_vertical_shift=2)
  ref=np.asarray(jax.jit(lambda *a: sl.interpolate_3d(a[0],g,*a[1:],z,method='gather',**kw))(F,*q))
  bench('matmul2',lambda F,*q: sl.interpolate_3d(F,g,*q,z,method='matmul',**kw),F,q,ref=ref)
  for name,k in (('k2',{}),('k2 cap0',dict(cap=0)),('k2 Slon4',dict(Slon=4,cap=20)),('k2 Slon12',dict(Slon=12))): bench(name,lambda F,*q: k2.interp([F],g,*q,[z],**k)[0],F,q,ref=ref,prof=name.replace(' ','_') if name in('k2','k2 cap0') else None)
