"""Step times with options. rfin.py name:GRID,K,stepper,key=val,... ; keys: w, wz, v (vertical order), h (horizontal order), mono (0/1), nt (tracers), prof (0/1/2), m (method), grad (0/1), B (batch)"""
from common import *
from lweq import make
import rm
memo={}
for cfg in sys.argv[1:]:
  name,rest=cfg.split(':'); GN,K,kind,*kv=rest.split(','); K=int(K); o=dict(w='6',wz='6',v='linear',h='cubic',mono='1',nt='3',prof='0',m='pallas',grad='1',B='0',dt='30',k="3d",moist="0",rm="none"); o.update(x.split('=') for x in kv)
  rm.apply(o["rm"]); jax.clear_caches(); dt=mn(float(o["dt"])); g,c,s,aux,oro=memo.setdefault((GN,K),None) or setup(GN,K); memo[GN,K]=(g,c,s,aux,oro); T=aux[xu.REF_TEMP_KEY]
  if o.get('bal','0')=='1':  # surface pressure over the model's own orography
    import dataclasses
    big=sh.Grid.TL255(); d=np.load('a_TL255.npz'); d={k:(d[k][0] if d[k].ndim==4 else d[k]) for k in('oro','ps','temperature')}; H=dataclasses.replace(g,spherical_harmonics_impl=sh.RealSphericalHarmonics); M,L=H.modal_shape
    up=np.zeros(big.modal_shape,np.float32); m1,l1=min(M,big.modal_shape[0]),min(L,big.modal_shape[1]); up[:m1,:l1]=(lambda y:y.reshape(y.shape[-2:]))(np.asarray(H.to_modal(g.to_nodal(oro))))[:m1,:l1]; q0=np.asarray(big.to_nodal(jnp.asarray(up))); Tl=d['temperature'][-1]; G6=.5*float(specs.nondimensionalize(6.5e-3*scales.units.degK/scales.units.m)); dz=d['oro']-q0
    m=np.asarray(big.to_modal(jnp.asarray(np.log(d['ps'])+specs.g*dz/(specs.R*(Tl+G6*dz)),jnp.float32))); z=np.zeros(s.log_surface_pressure.shape[:-2]+(M,L),np.float32); z[...,:m1,:l1]=m.reshape(z.shape[:-2]+m.shape[-2:])[...,:m1,:l1]
    s=s.replace(log_surface_pressure=g.to_modal(H.to_nodal(H.clip_wavenumbers(jnp.asarray(z)))))
  if not os.environ.get('ERA'): s=s.replace(tracers={f'q{i}':s.temperature_variation*(1e-3*(i+1)) for i in range(int(o['nt']))})
  hard=ti.exponential_step_filter(g,dt,mn(1.33333),10,.4); soft=ti.exponential_step_filter(g,dt,mn(40.),3,0.); x=s; N=24
  ks=[k for k in ('specific_humidity','specific_cloud_liquid_water_content','specific_cloud_ice_water_content') if k in s.tracers] or list(s.tracers); mo=dict(humidity_key=ks[0],cloud_keys=tuple(ks[1:])) if o['moist']=='1' else {}
  if kind=='eul': step=ti.step_with_filters(ti.imex_rk_sil3(pe.PrimitiveEquationsHybrid(T,oro,c,specs,**mo),dt),[hard])
  else:
    from vfeq import FullVFE,LayerwiseVFE
    def build(k,T,*a,**kw):
      global s
      if k[:2]!='fe': return make(k,T,*a,**kw)
      if k=='fe-lw': kw.pop('vertical_interpolation_order'); q=LayerwiseVFE(np.full(K,float(np.mean(T))),*a,**kw); q.column_kind='cubic'; q.column_window=(kw['max_vertical_shift']+1)//2; return q
      return FullVFE(np.full(K,float(np.mean(T))),*a,**kw)
    if o['k'][:2]=='fe': d=np.zeros((K,)+g.modal_shape,np.float32); d[:,0,0]=(np.asarray(T,float)-float(np.mean(T)))*float(g.to_modal(jnp.ones(g.nodal_shape))[0,0]); x=s.replace(temperature_variation=s.temperature_variation+d)
    eq=build(o['k'],T,oro,c,specs,max_lat_shift=int(o['w']),max_vertical_shift=int(o['wz']),vertical_interpolation_order=o['v'],interpolation_order=o['h'],monotone_tracers=o['mono']=='1',interpolation_method=o['m'],**mo)
    if kind=='rk2': step=ti.step_with_filters(ti.semi_lagrangian_crank_nicolson_rk2(eq,dt),[hard,soft])
    else: step=ti.step_with_filters(ti.semi_lagrangian_settls(eq,dt),[ti.settls_step_filter(f) for f in (hard,soft)]); x=jax.jit(ti.semi_lagrangian_settls_init(eq,dt))(x)
  step=rm.wrap(step,o["rm"]); B=int(o["B"])
  if B: x=jax.tree.map(lambda a:jnp.stack([a*(1+1e-3*i) for i in range(B)]),x); step=jax.vmap(step)
  ct0=jax.tree.map(lambda q:1e-3*q+1e-6,x)
  def loop(x,ct):
    def body(carry,_):
      x,ct=carry; out,vjp=jax.vjp(step,x); return (out,vjp(ct)[0]),None
    return jax.lax.scan(body,(x,ct),length=N)[0]
  pick=lambda r:[np.asarray(jax.device_get(l.ravel()[:4])) for l in jax.tree.leaves(r)[:2]]
  def med(f,*a):
    pick(f(*a)); R=[]
    for _ in range(7): t=time.perf_counter(); pick(f(*a)); R.append((time.perf_counter()-t)/N/max(B,1)*1e3)
    return round(float(np.median(R)),2),round(min(R),2),round(max(R),2)
  try:
    t=time.time(); f=jax.jit(ti.repeated(step,N)).lower(x).compile(); cf=round(time.time()-t); fw=med(f,x); ok=all(bool(jnp.isfinite(l).all()) for l in jax.tree.leaves(f(x)))
    r=dict(name=name,cfg=rest,fwd=fw,finite=ok,compile_fwd=cf,fwd_mib=f.memory_analysis().temp_size_in_bytes>>20)
    if o['prof'] in '12':
      os.makedirs('out',exist_ok=True); pick(f(x))
      with jax.profiler.trace(f'out/{name}'):
        y=f(x); pick(y)
      open(f'out/{name}/module.hlo.txt','w').write(f.as_text()); json.dump(dict(steps=N*max(B,1)),open(f'out/{name}/meta.json','w'))
    print(json.dumps(r),flush=True)
    if o['grad']=='1':
      t=time.time(); h=jax.jit(loop).lower(x,ct0).compile(); r.update(compile_grad=round(time.time()-t),grad=med(h,x,ct0),grad_mib=h.memory_analysis().temp_size_in_bytes>>20)
      if o['prof']=='2':
        pick(h(x,ct0))
        with jax.profiler.trace(f'out/{name}_grad'):
          y=h(x,ct0); pick(y)
        open(f'out/{name}_grad/module.hlo.txt','w').write(h.as_text()); json.dump(dict(steps=N*max(B,1)),open(f'out/{name}_grad/meta.json','w'))
    print(json.dumps(r),flush=True)
  except Exception as e: print(name,'FAILED',str(e)[:400],flush=True)
