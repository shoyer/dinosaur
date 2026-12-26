"""hsl.py DAYS SPINUP RUNS: long Held-Suarez runs over a 3 km mountain, 32 hybrid levels; semi-Lagrangian runs have a mass fixer unless fix=0. RUN = GRID,kind,dt[,v=..,w=..]; the first is the reference for zonal means"""
from common import *; from dinosaur import held_suarez
class Forcing(held_suarez.HeldSuarezForcingHybrid):
  def explicit_terms(self,state): return super().explicit_terms(state).replace(tracers=jax.tree.map(jnp.zeros_like,state.tracers))
D,SP=int(sys.argv[1]),int(sys.argv[2]); K=int(os.environ.get('K','32')); v=hc.HybridCoordinates.ecmwf137_interpolated(K,p_top=10.); nd=specs.nondimensionalize; U=scales.units; kel=float(nd(1*U.degK)); ms=float(nd(1*U.m/U.s)); hpa=float(nd(1e2*U.Pa)); T=np.full(K,280.)*kel; LG=np.polynomial.legendre.leggauss; ref=None; lat0=np.deg2rad(np.linspace(-88,88,89)); dpk=np.diff(np.asarray(v.a_boundaries)/1013.25+np.asarray(v.b_boundaries))
for cfg in sys.argv[3:]:
  GN,kind,dtm,*kv=cfg.split(','); o=dict(fix='1',v='linear',w='3',wz='6',r='1'); o.update(x.split('=') for x in kv); sh.FAST_TRANSFORM_DOT_ALGORITHM=jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3 if o.pop('p',0)=='tf' else None; jax.clear_caches(); g=getattr(sh.Grid,GN)(**(dict(spherical_harmonics_impl=sh.FastSphericalHarmonics) if os.environ.get("IMPL")=="fast" else {})); c=cs.CoordinateSystem(g,v); dt=mn(float(dtm)); n=round(1440/float(dtm)); lon,sl=g.nodal_mesh; lat=np.arcsin(sl)
  d=np.arccos(np.clip(sl*np.sin(.7)+np.cos(lat)*np.cos(.7)*np.cos(lon-2.),-1,1)); oro=g.clip_wavenumbers(g.to_modal(float(nd(3000*U.m))*np.exp(-(d/.2)**2))); ps=float(nd(1e5*U.pascal))*np.exp(-specs.g*np.asarray(g.to_nodal(oro))/(specs.R*280*kel))
  rng=np.random.default_rng(int(o['r'])); m=np.zeros(g.modal_shape); m[1:31,2:22]=1; vor=g.clip_wavenumbers(jnp.asarray(rng.normal(size=(K,)+g.modal_shape)*m*g.mask*1e-3,jnp.float32)); q=g.clip_wavenumbers(g.to_modal(jnp.asarray(np.broadcast_to(1+.5*sl,(K,)+g.nodal_shape)*np.linspace(.2,1,K)[:,None,None],jnp.float32)))
  s=f32(pe.State(vor,0*vor,jnp.zeros_like(vor),g.clip_wavenumbers(g.to_modal(jnp.asarray(np.log(ps),jnp.float32)))[None],tracers={'q':q})); F=Forcing(c,specs,T); hard=ti.exponential_step_filter(g,dt,mn(1.33333),10,.4)
  wq=jnp.asarray(g.spherical_harmonics.basis.w); mass=lambda y:(jnp.exp(g.to_nodal(y.log_surface_pressure))*wq).sum(); M0=mass(s); one=g.to_modal(jnp.ones((1,)+g.nodal_shape)); one=jnp.asarray(np.where(np.abs(one)>1e-3,one,0),jnp.float32)
  fixer=lambda u,y:y.replace(log_surface_pressure=y.log_surface_pressure+one*jnp.log(M0/mass(y))); FX=[fixer] if o['fix']=='1' and kind!='eul' else []
  if kind=='eul': step=ti.step_with_filters(ti.imex_rk_sil3(ti.compose_equations([pe.PrimitiveEquationsHybrid(T,oro,c,specs),F]),dt),[hard]); x=s
  else:
    eq=ti.compose_equations([pe.SemiLagrangianPrimitiveEquationsHybrid(T,oro,c,specs,max_lat_shift=int(o['w']),max_vertical_shift=int(o['wz']),vertical_interpolation_order=o['v'],interpolation_method=os.environ.get('METHOD')),F])
    if kind=='rkn': import rkit; step=ti.step_with_filters(rkit.rk(eq,dt,1,pred='same'),[hard]+FX); x=s
    elif kind=='rk2': step=ti.step_with_filters(ti.semi_lagrangian_crank_nicolson_rk2(eq,dt),[hard]+FX); x=s
    else: step=ti.step_with_filters(ti.semi_lagrangian_settls(eq,dt),[ti.settls_step_filter(q) for q in [hard]+FX]); x=jax.jit(ti.semi_lagrangian_settls_init(eq,dt))(s)
  w=jnp.asarray(g.spherical_harmonics.basis.w)/2/g.longitude_nodes; A=jnp.asarray(np.diff(v.a_boundaries)*hpa,jnp.float32); B=jnp.asarray(np.diff(v.b_boundaries),jnp.float32)
  def diag(x):
    y=x[0] if isinstance(x,tuple) else x; u,vv=sh.vor_div_to_uv_nodal(g,y.vorticity,y.divergence); t=g.to_nodal(y.temperature_variation); p=jnp.exp(g.to_nodal(y.log_surface_pressure)); dp=A[:,None,None]+B[:,None,None]*p; tr=g.to_nodal(y.tracers['q'])
    ub,vb,tb=u.mean(1),vv.mean(1),t.mean(1); return dict(u=ub/ms,t=tb/kel+280,eke=(((u-ub[:,None])**2+(vv-vb[:,None])**2)/2).mean(1)/ms**2,mass=(p*w).sum()/hpa,q=(tr*dp*w).sum()/(A.sum()+hpa*1e3),dt=jnp.std(y.divergence))
  def day(x,_): x=ti.repeated(step,n)(x); return x,diag(x)
  try:
    f=jax.jit(lambda x:jax.lax.scan(day,x,length=D//10)); t0=time.time(); R=[]
    for _ in range(10): x,r=f(x); R.append(jax.tree.map(np.asarray,r))
    R={k:np.concatenate([r[k] for r in R]) for k in R[0]}; sec=time.time()-t0; la=np.arcsin(np.asarray(g.nodal_axes[1])); I=lambda a:np.stack([np.interp(lat0,la,a[k]) for k in range(K)]); z={k:I(np.asarray(R[k][SP:],np.float64).mean(0)) for k in('u','t','eke')}; W=dpk[:,None]*np.cos(lat0); W=W/W.sum()
    if ref is None: ref=z
    rm=lambda k:round(float(np.sqrt((W*(z[k]-ref[k])**2).sum())),3); yr=(D-SP)/365; Tl=(z['t']*np.cos(lat0)).sum(1)/np.cos(lat0).sum(); Tr=(ref['t']*np.cos(lat0)).sum(1)/np.cos(lat0).sum(); mm=lambda k:float(np.asarray(R[k],float)[-20:].mean()/np.asarray(R[k],float)[SP:SP+20].mean()-1)/yr*100
    print(json.dumps(dict(run=cfg,finite=bool(np.isfinite(R['mass'][-1])),sec=round(sec),jet=round(float(z['u'].max()),2),rms_u=rm('u'),rms_T=rm('t'),T_mean=round(float((W*z['t']).sum()),2),T_top=[round(float(x),2) for x in (Tl-Tr)[[0,3,6,10,20,31]]] if K==32 else 0,eke=round(float((W*z['eke']).sum()),2),rms_eke=rm('eke'),mass=[round(float(R['mass'][0]),2),round(float(R['mass'][-1]),2)],mass_pct_yr=round(mm('mass'),4),q_pct_yr=round(mm('q'),4))),flush=True); os.makedirs('out',exist_ok=True); np.savez('out/'+cfg.replace(',','_')+'.npz',**z,mass=R['mass'],q=R['q'])
  except Exception as ex: print(cfg,'FAILED',str(ex)[:300],flush=True)
