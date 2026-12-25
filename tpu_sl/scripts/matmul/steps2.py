"""Forward time of steps, one or two time levels. steps2.py GRID K N CONFIG..."""
import sys; from common import *
g,c,s,aux,oro=setup(sys.argv[1],int(sys.argv[2])); N=int(sys.argv[3])
for cfg in sys.argv[4:]:
  name,rest=cfg.split(':'); kind,*kvs=rest.split(','); kw={k:int(v) if v.isdigit() else v for k,v in (x.split('=') for x in kvs)}
  if 'w' in kw: w=kw.pop('w'); kw.update(max_lat_shift=w,max_vertical_shift=w)
  if 'v' in kw: kw['vertical_interpolation_order']=kw.pop('v')
  try:
    r=make_step(c,aux,oro,kind,**kw); step=r[0]; x=s if len(r)<3 else r[2](s)
    first=lambda y: jax.tree.leaves(y)[0].ravel()[:4]
    t=time.time(); f=jax.jit(ti.repeated(step,N)).lower(x).compile(); tc=time.time()-t; jax.device_get(first(f(x))); T=[]
    for _ in range(7): t=time.perf_counter(); jax.device_get(first(f(x))); T.append((time.perf_counter()-t)/N*1e3)
    ok=all(bool(jnp.isfinite(l).all()) for l in jax.tree.leaves(f(x)) if hasattr(l,'dtype'))
    print(json.dumps(dict(name=name,grid=sys.argv[1],K=int(sys.argv[2]),ms=round(float(np.median(T)),3),spread=[round(min(T),3),round(max(T),3)],finite=ok,temp_mib=f.memory_analysis().temp_size_in_bytes>>20,compile_s=round(tc,1))),flush=True)
  except Exception as e: print(json.dumps(dict(name=name,error=str(e)[:300])),flush=True)
