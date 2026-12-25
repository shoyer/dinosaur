"""Module kernel: transports with options, error vs gather on the chip. usage: bkm.py GRID L C NAME:key=val,... """
import sys,json,time,jax,numpy as np,jax.numpy as jnp
import flow
from dinosaur import semi_lagrangian as sl
g,z,F,*q=flow.setup(sys.argv[1],int(sys.argv[2]),int(sys.argv[3])); N=16
for spec in sys.argv[4:]:
  name,rest=spec.split(':'); kw=dict(order='cubic',vertical_order='cubic',method='pallas'); w=2
  for kv in filter(None,rest.split(',')):
    k,v=kv.split('=')
    if k=='w': w=int(v)
    elif k=='lim': kw['limiter']='quasi_monotone'; kw.update(limiter_bound_reference=np.linspace(-60,20,len(z)) if v=='ref' else None)
    elif k=='v': kw['vertical_order']=v
    else: kw[k]=v
  kw.update(max_lat_shift=w,max_vertical_shift=w)
  try:
    f=lambda F,q,**o: sl.interpolate_3d(F,g,*q,z,**{**kw,**o})
    def loop(F,q):
      def body(c,i): return c*0.5+0.5*f(c,(q[0]+1e-3*i,q[1],q[2])),None
      return jax.lax.scan(body,F,jnp.arange(N,dtype=jnp.float32))[0]
    t=time.time(); c=jax.jit(loop).lower(F,tuple(q)).compile(); tc=time.time()-t
    run=lambda: jax.device_get(c(F,tuple(q)).ravel()[:4]); run(); T=[]
    for _ in range(7): t=time.perf_counter(); run(); T.append((time.perf_counter()-t)/N*1e3)
    r=dict(ms=round(float(np.median(T)),3),lo=round(min(T),3),hi=round(max(T),3),compile_s=round(tc,1))
      if w<=2 and g.longitude_nodes<=256:
      e=np.abs(np.asarray(f(F,tuple(q)))-np.asarray(f(F,tuple(q),method='gather'))); P=g.latitude_nodes//8; m=e[...,P:-P]; r.update(mid_max=float(m.max()),mid_rms=float(np.sqrt((m**2).mean())),polar_max=float(e.max()),polar_rms=float(np.sqrt((np.delete(e,np.s_[P:-P],-1)**2).mean())))
    print(json.dumps(dict(name=name,grid=sys.argv[1],**r)),flush=True)
  except Exception as e: print(json.dumps(dict(name=name,error=str(e)[:400])),flush=True)
