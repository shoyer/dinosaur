import sys,time,json,jax,numpy as np,jax.numpy as jnp
from dinosaur import semi_lagrangian as sl
import lw; from t1 import setup
def bench(name,fn,F,q,N=10,R=6,ref=None):
  try:
    t0=time.time()
    @jax.jit
    def loop(F,q):
      def b(F,_): o=fn(F,q[0]+F[0,0,0,0]*1e-9,q[1],q[2]); return .5*(F+o),None
      return jax.lax.scan(b,F,None,length=N)[0]
    c=loop.lower(F,q).compile(); tc=time.time()-t0; g=lambda: jax.device_get(c(F,q)[0,0,0,:2]); g(); T=[]
    for _ in range(R): t=time.perf_counter(); g(); T.append((time.perf_counter()-t)/N*1e3)
    r=dict(name=name,ms=round(float(np.median(T)),3),lo=round(min(T),3),hi=round(max(T),3),compile_s=round(tc,1),temp_mib=c.memory_analysis().temp_size_in_bytes>>20)
    if ref is not None: d=jnp.abs(jax.jit(fn)(F,*q)-ref); r['err_max']=float(d.max()); r['err_rms']=float(jnp.sqrt((d**2).mean()))
  except Exception as e: r=dict(name=name,error=str(e)[:300])
  print(json.dumps(r),flush=True); return r
if __name__=='__main__':
  GN,L,C=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); g,z,F,*q=setup(GN,L,C); q=tuple(q); nx,ny=g.nodal_shape
  kw=dict(order='cubic',vertical_order='cubic',max_lat_shift=2,max_vertical_shift=2)
  ref=jax.jit(lambda *a: sl.interpolate_3d(a[0],g,*a[1:],z,method='gather',**kw))(F,*q)
  bench('gather',lambda F,*q: sl.interpolate_3d(F,g,*q,z,method='gather',**kw),F,q,N=3,R=5)
  bench('matmul2',lambda F,*q: sl.interpolate_3d(F,g,*q,z,method='matmul',**kw),F,q,ref=ref)
  Y=ny; V=[((1,8,Y),'x','z',1),((1,8,Y),'x','z',4),((8,8,Y),'z','x',1),((8,16,8),'z','y',1),((8,16,8),'z','x',1),((8,8,16),'z','x',1),((8,8,16),'z','y',1),((8,128,1),'z','y',8)] if GN=='TL127' else [((1,8,Y),'x','z',1),((8,2,Y),'z','x',4),((8,16,8),'z','y',1),((8,8,16),'z','x',1)]
  for Q,sub,scan,blk in V:
    bench(f'lw Q={Q} sub={sub} scan={scan}{blk}',lambda F,*q: lw.interp(F,g,*q,z,Qs=Q,sub=sub,scan=scan,block=blk),F,q,ref=ref)
  Q,sub,scan,blk=V[0 if GN=='TL127' else 2]
  for nest in('xyz','yxz','zxy'): bench(f'lw nest={nest} Q={Q}',lambda F,*q: lw.interp(F,g,*q,z,Qs=Q,sub=sub,scan=scan,block=blk,nest=nest),F,q,ref=ref)
