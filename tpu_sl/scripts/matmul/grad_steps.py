"""Forward and value+gradient time of full steps. grad_steps.py GRID K N CONFIG... (config as prof_steps.py; prof=1 captures the gradient)"""
import sys; from common import *; import opts
g,c,s,aux,oro=setup(sys.argv[1],int(sys.argv[2])); N=int(sys.argv[3])
ct0=jax.tree.map(lambda x: 1e-3*x+1e-6,s)
for cfg in sys.argv[4:]:
  name,rest=cfg.split(':'); kind,*kvs=rest.split(','); kw={k:int(v) if v.isdigit() else v for k,v in (x.split('=') for x in kvs)}; prof=kw.pop('prof',0)
  if 'w' in kw: w=kw.pop('w'); kw.update(max_lat_shift=w,max_vertical_shift=w)
  if 'v' in kw: kw['vertical_interpolation_order']=kw.pop('v')
  step=make_step(c,aux,oro,kind,**kw)[0]
  def loop(s,ct):  # every step: value, and pullback of a cotangent that depends on earlier ones
    def body(carry,_):
      s,ct=carry; out,vjp=jax.vjp(step,s); return (out,vjp(ct)[0]),None
    return jax.lax.scan(body,(s,ct),length=N)[0]
  try:
    f=jax.jit(ti.repeated(step,N)).lower(s).compile(); fwd=timeit(f,s,N)
    t=time.time(); h=jax.jit(loop).lower(s,ct0).compile(); tc=time.time()-t
    get=lambda r: [np.asarray(jax.device_get(r[0].log_surface_pressure)),np.asarray(jax.device_get(r[1].log_surface_pressure))]
    get(h(s,ct0)); T=[]
    for _ in range(6): t=time.perf_counter(); r=get(h(s,ct0)); T.append((time.perf_counter()-t)/N*1e3)
    norm=float(sum(jnp.sum(x**2) for x in jax.tree.leaves(h(s,ct0)[1]))**.5)
    print(json.dumps(dict(name=name,grid=sys.argv[1],fwd=fwd,grad_ms=round(float(np.median(T)),2),grad_spread=[round(min(T),2),round(max(T),2)],ratio=round(float(np.median(T))/fwd['ms'],2),compile_s=round(tc,1),temp_mib=h.memory_analysis().temp_size_in_bytes>>20,ct_norm=norm)),flush=True)
    if prof:
      with jax.profiler.trace(f'out/{name}'): jax.device_get(h(s,ct0)[1].log_surface_pressure)
      open(f'out/{name}/module.hlo.txt','w').write(h.as_text()); json.dump(dict(steps=N),open(f'out/{name}/meta.json','w'))
  except Exception as e: print(json.dumps(dict(name=name,error=str(e)[:500])),flush=True)
