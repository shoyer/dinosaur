"""hr.py HOURS LTRUNC RUNS...: ERA5 states truncated at LTRUNC on 32 levels; errors against a high-resolution Eulerian run. RUN = GRID,kind,dt[,key=val]; first one is the reference. kind eul|settls|rk2; keys v (linear), h, k (3d), moist, f (implicit factor), mono"""
import time; from iso import *; from lweq import make; from vfeq import *
import dinosaur.filtering as filtering
H,LT=float(sys.argv[1]),int(sys.argv[2]); K=32; big=sh.Grid.TL255(); case=os.environ.get('ERA','a'); d=np.load(f'{case}_TL255.npz'); d={k:(d[k][0] if d[k].ndim==4 else d[k]) for k in d.files}; v=hc.HybridCoordinates.ecmwf137_interpolated(K,p_top=10.); T=np.full(K,TREF)
@jax.jit
def spec(u,vv,t,ps,q,oro):
  vor,div=sh.uv_nodal_to_vor_div_modal(big,u,vv); return dict(vorticity=vor,divergence=div,temperature_variation=big.to_modal(t-TREF),log_surface_pressure=big.to_modal(jnp.log(ps)),q=big.to_modal(q),oro=big.to_modal(oro))
Q=['specific_humidity','specific_cloud_liquid_water_content','specific_cloud_ice_water_content']; f=lambda k:jnp.asarray(d[k],jnp.float32)
S=spec(f('u_component_of_wind'),f('v_component_of_wind'),f('temperature'),f('ps'),jnp.stack([f(k) for k in Q]),f('oro')); S={k:np.asarray(x) for k,x in S.items()}
if os.environ.get('BAL','1')=='1':  # Surface pressure over the model's own smooth orography.
  oro=filtering.exponential_filter(big,order=2)(jnp.asarray(S['oro'])); mask=np.arange(big.modal_shape[1])<=int(os.environ.get('OROLT',LT)); oro=oro*mask; dphi=specs.g*(f('oro')-big.to_nodal(oro)); lp=jnp.log(f('ps'))+dphi/(specs.R*(f('temperature')[-1:]+.5*float(specs.nondimensionalize(6.5e-3*scales.units.degK/scales.units.m))*(f('oro')-big.to_nodal(oro)))); S['log_surface_pressure']=np.asarray(big.to_modal(lp)); S['oro']=np.asarray(oro)
def to(g,x):  # truncate / pad coefficients of the interleaved Real layout
  m,l=g.modal_shape; fast=isinstance(g.spherical_harmonics,sh.FastSphericalHarmonics); m0=2*g.longitude_wavenumbers-1; o=np.zeros(x.shape[:-2]+(m0,l),np.float32); a,b=min(m0,2*LT+1),min(l,LT+1,g.total_wavenumbers); o[...,:a,:b]=x[...,:a,:b]
  if fast: o=np.insert(o,1,0,axis=-2); o=np.pad(o,[(0,0)]*(o.ndim-2)+[(0,m-o.shape[-2]),(0,0)])
  assert o.shape[-2:]==(m,l),(o.shape,m,l); return jnp.asarray(o)
res={}
def run(spec_,H=H,full=False):
  GN,kind,dt,*kv=spec_.split(','); o=dict(v='linear',h='cubic',k='3d',moist='0',f='1.25',mono='0',w='3',wz='12',it='0',ws='1',oc='0',dfi='0',md='0'); o.update(x.split('=') for x in kv); sh.FAST_TRANSFORM_DOT_ALGORITHM=jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3 if o.pop('p',0)=='tf' else None; jax.clear_caches(); g=getattr(sh.Grid,GN)(**(dict(spherical_harmonics_impl=sh.FastSphericalHarmonics) if os.environ.get('IMPL')=='fast' else {})); g=__import__('dataclasses').replace(g,basis_as_jax_arrays=True) if os.environ.get('BJ') else g; c=cs.CoordinateSystem(g,v); D=mn(float(dt)); n=round(H*60/float(dt)); oro=to(g,S['oro'])
  s=pe.State(tracers={k:to(g,S['q'][i]) for i,k in enumerate(Q)},**{k:to(g,S[k]) for k in('vorticity','divergence','temperature_variation','log_surface_pressure')}); mo=dict(humidity_key=Q[0],cloud_keys=tuple(Q[1:])) if o['moist']=='1' else {}; fl=ti.exponential_step_filter(g,D,mn(1.33333),10,.4); t0=time.time()
  if o['dfi']!='0':
    E=pe.PrimitiveEquationsHybrid(T,oro,c,specs,**mo) if kind=='eul' else pe.SemiLagrangianPrimitiveEquationsHybrid(T,oro,c,specs,vertical_interpolation_order=o['v'],max_lat_shift=int(o['w']),max_vertical_shift=12,interpolation_method=os.environ.get('METHOD'))
    s=jax.jit(ti.digital_filter_initialization(E,ti.imex_rk_sil3 if kind=='eul' else ti.semi_lagrangian_crank_nicolson_rk2,[fl],mn(float(o['dfi'])),mn(float(o['dfi'])),D))(s)
  if kind=='eul': y=jax.jit(ti.repeated(ti.step_with_filters(ti.imex_rk_sil3(pe.PrimitiveEquationsHybrid(T,oro,c,specs,**mo),D),[fl]),n))(s)
  else:
    kw=dict(max_lat_shift=int(o['w']),max_vertical_shift=int(o['wz']),interpolation_order=o['h'],interpolation_method=os.environ.get('METHOD'),monotone_tracers=o['mono']=='1',monotone_dynamics=o['md']=='1',**mo,**({'departure_iterations':int(o['it'])} if o['it']!='0' and kind!='rkn' else {}))
    eq=FullVFE(T,oro,c,specs,vertical_interpolation_order=o['v'],**kw) if o['k']=='fe' else make(o['k'],T,oro,c,specs,vertical_interpolation_order=o['v'],**kw)
    if kind=='rkn': y=None
    elif kind=='rk2': y=jax.jit(ti.repeated(ti.step_with_filters(ti.semi_lagrangian_crank_nicolson_rk2(eq,D,off_centering=float(o['oc']),warm_start_corrector=o['ws']=='1'),[fl]),n))(s)
    else: y=jax.jit(ti.repeated(ti.step_with_filters(ti.semi_lagrangian_settls(eq,D,implicit_factor=float(o['f'])),[ti.settls_step_filter(fl)]),n-1))(jax.jit(ti.semi_lagrangian_settls_init(eq,D))(s))[0]
  if kind=='rkn': import rkit; y=jax.jit(ti.repeated(ti.step_with_filters(rkit.rk(eq,D,int(o['it']) if o['it']!='0' else 1,pred='rk' if o['ws']=='old' else 'same'),[fl]),n))(s)
  if full: return g,y
  if kind in ('rk2','settls') and hasattr(pe,'semi_lagrangian_clamped_fractions') and not os.environ.get('NOCL'):
    # Share of clamped points along the forecast: every 3 h for rk2
    z=s; F=[]; m=max(1,round(180/float(dt))); q=jax.jit(ti.repeated(ti.step_with_filters(ti.semi_lagrangian_crank_nicolson_rk2(eq,D,off_centering=float(o['oc'])),[fl]),m)) if kind=='rk2' else None
    if q is not None:
      cf=jax.jit(lambda x:pe.semi_lagrangian_clamped_fractions(eq,x,D)['vertical'])
      for i in range(n//m+1): F.append(float(cf(z))); z=q(z)
      print('  clamped in the vertical, every 3 h:',o['wz'],' '.join(f'{x:.1e}' for x in F),flush=True)
  y=y.replace(vorticity=np.asarray(y.vorticity)); L=85; unz=(lambda x:np.delete(np.asarray(x),1,axis=-2)) if os.environ.get('IMPL')=='fast' else np.asarray; cut=lambda x:(lambda x:np.pad(x,[(0,0),(0,2*L-1-x.shape[-2]),(0,L-x.shape[-1])]))(unz(x).astype(np.float64)[...,:2*L-1,:L]); r={k:cut(getattr(y,k)) for k in('vorticity','divergence','temperature_variation','log_surface_pressure')}; r['q']=cut(y.tracers[Q[0]]); return r,round(time.time()-t0,1)
v3=v.pressure_thickness/1000+v.sigma_thickness if hasattr(v,'pressure_thickness') else np.ones(K); dp=np.diff(np.asarray(v.a_boundaries)/1013.25+np.asarray(v.b_boundaries)); degK=float(specs.nondimensionalize(1*scales.units.degK)); ms=float(specs.nondimensionalize(1*scales.units.m/scales.units.s)); l=np.arange(85.); il=np.where(l>0,1/np.maximum(l*(l+1),1),0); nrm=1/np.sqrt(4*np.pi)
def rms(e): e=e*nrm; return float(np.sqrt((dp[:,None,None]*e**2).sum()/dp.sum())) if e.shape[0]>1 else float(np.sqrt((e**2).sum()))
ref=None; TR=os.environ.get('TRUTH')
if TR:
  gt=sh.Grid.TL127(); dt_=np.load(TR); dt_={k:(dt_[k][0] if dt_[k].ndim==4 else dt_[k]) for k in dt_.files}; ft=lambda k:jnp.asarray(dt_[k],jnp.float32)
  o0=gt.to_nodal(to(gt,S['oro'])); dz=ft('oro')-o0; vt,dv=sh.uv_nodal_to_vor_div_modal(gt,ft('u_component_of_wind'),ft('v_component_of_wind')); G6=.5*float(specs.nondimensionalize(6.5e-3*scales.units.degK/scales.units.m))
  tr=dict(vorticity=vt,divergence=dv,temperature_variation=gt.to_modal(ft('temperature')-TREF),log_surface_pressure=gt.to_modal(jnp.log(ft('ps'))+specs.g*dz/(specs.R*(ft('temperature')[-1:]+G6*dz))),q=gt.to_modal(ft(Q[0]))); LS=int(os.environ.get('LS','42'))
  cutt=lambda x:np.where(np.arange(85)<=LS,(lambda x:np.pad(x,[(0,0),(0,max(0,169-x.shape[-2])),(0,max(0,85-x.shape[-1]))]))(np.asarray(x,np.float64)[...,:169,:85]),0.); ref={k:cutt(x) for k,x in tr.items()}
if float(os.environ.get('SPIN','24')):
  g,y=run(sys.argv[3],float(os.environ.get('SPIN','24')),True); p0=S['log_surface_pressure']
  pad=lambda x:(lambda x:np.pad(x,[(0,0)]*(x.ndim-2)+[(0,big.modal_shape[0]-x.shape[-2]),(0,big.modal_shape[1]-x.shape[-1])]))((np.delete(np.asarray(x),1,axis=-2) if os.environ.get('IMPL')=='fast' else np.asarray(x))[...,:big.modal_shape[0],:big.modal_shape[1]])
  for k in('vorticity','divergence','temperature_variation','log_surface_pressure'): S[k]=pad(getattr(y,k))
  S['q']=np.stack([pad(y.tracers[k]) for k in Q]); print('spin-up done; change of ps over it',round(rms((S['log_surface_pressure']-p0)[...,1:])*985,2),'hPa',flush=True)
for a in (['persist'] if TR else [])+sys.argv[3:]:
  try:
    if a=='persist': r,sec={k:cutt(S[k] if k!='q' else S['q'][0]) for k in ref},0
    else: r,sec=run(a)
    if TR: r={k:np.where(np.arange(85)<=LS,x,0.) for k,x in r.items()}
  except Exception as ex: print(a,'FAILED',str(ex)[:300],flush=True); continue
  if ref is None: ref=r; print('change of ps in the reference',round(rms(np.pad(np.asarray(S['log_surface_pressure'],np.float64)[...,:169,:85],[(0,0),(0,max(0,169-S['log_surface_pressure'].shape[-2])),(0,0)])-ref['log_surface_pressure'])*985,2),'hPa'); print('reference',a,sec,'s; T dev',round(rms(r['temperature_variation'])/degK,2),flush=True); continue
  e={k:r[k]-ref[k] for k in r}; w=np.sqrt(rms(e['vorticity']*np.sqrt(il))**2+rms(e['divergence']*np.sqrt(il))**2)/ms
  if os.environ.get('WHERE'):
    G=sh.Grid.TL127(); q=lambda x:(lambda z:z.__setitem__((Ellipsis,slice(0,169),slice(0,85)),x[...,:G.modal_shape[0],:G.modal_shape[1]]) or z)(np.zeros((K,)+G.modal_shape,np.float32)); uu,vv=sh.vor_div_to_uv_nodal(G,jnp.asarray(q(e['vorticity'])),jnp.asarray(q(e['divergence']))); W=np.hypot(np.asarray(uu),np.asarray(vv))/ms; hh=W.max(0); i=np.unravel_index(hh.argsort(axis=None)[::-1][:4000],hh.shape); pr=np.sqrt((W**2).mean((1,2))); la=np.degrees(np.arcsin(G.nodal_axes[1])); lo=np.degrees(G.nodal_axes[0]); zz=np.sqrt((W**2).mean((0,1)))
    print('  where:',a,'max',round(float(W.max()),1),'m/s at level',int(W.max((1,2)).argmax()),'lon/lat',round(lo[i[0][0]]),round(la[i[1][0]]),'; rms by level',' '.join(f'{x:.1f}' for x in pr[::3]),'; rms by latitude S to N',' '.join(f'{np.sqrt((zz[j:j+16]**2).mean()):.1f}' for j in range(0,128,16)),flush=True)
  e42={k:np.where(np.arange(85)<=42,x,0.) for k,x in e.items()}; print('  up to wavenumber 42:',a,'wind',round(np.sqrt(rms(e42['vorticity']*np.sqrt(il))**2+rms(e42['divergence']*np.sqrt(il))**2)/ms,4),'T',round(rms(e42['temperature_variation'])/degK,4),'ps',round(rms(e42['log_surface_pressure'])*985,4),flush=True)
  print(json.dumps(dict(run=a,rot=round(rms(e['vorticity']*np.sqrt(il))/ms,5),dvg=round(rms(e['divergence']*np.sqrt(il))/ms,5),wind_ms=round(w,5),T_K=round(rms(e['temperature_variation'])/degK,5),ps_hPa=round(rms(e['log_surface_pressure'])*985,5),q_pct=round(100*rms(e['q'])/rms(ref['q']),4),sec=sec)),flush=True)
