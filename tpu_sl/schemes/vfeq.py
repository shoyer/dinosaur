from lweq import *; from vfe import integral_operator
F_=np.float64 if os.environ.get('JAX_ENABLE_X64')=='1' else np.float32
class VFE:
  """Mixin for hybrid semi-Lagrangian equations: all vertical integrals by finite elements; everything at full levels."""
  @functools.cached_property
  def fe(self):
    n=self._reference_vertical_nodes; b=np.asarray(n.boundaries,float); c=np.asarray(n.centers,float); I=integral_operator(c,b[0],b[-1]); lv=self.nondim_levels; ds=np.diff(b); da=np.diff(np.asarray(lv.a_boundaries,float)); db=np.diff(np.asarray(lv.b_boundaries,float)); ap,bp=da/ds,db/ds
    At,Bt=float(lv.a_boundaries[0]),float(lv.b_boundaries[0]); ap2=ap*1.; bp=bp*(1-Bt)/(I[-1]@bp); ps=self.p_s_ref; ap2=ap-(I[-1]@ap-(float(lv.a_boundaries[-1])-At))/(b[-1]-b[0])
    return dict(I=I[:-1],It=I[-1],ap=ap2,bp=bp,A=At+I[:-1]@ap2,B=Bt+I[:-1]@bp,b=b,c=c)
  @functools.cached_property
  def lin(self):
    f=self.fe; ps=self.p_s_ref; R=self.physics_specs.R; ka=self.physics_specs.kappa; T=np.asarray(self.reference_temperature,float); assert np.ptp(T)<1e-6*T[0]; pp=f['ap']+f['bp']*ps; p=f['A']+f['B']*ps
    G=R*(f['It'][None]-f['I'])*(pp/p)[None]; H=-ka*T[:,None]*f['I']*pp[None]/p[:,None]; return dict(G=G,H=H,c=R*T,nu=f['It']*pp/ps)
  def implicit_terms(self,state):
    L=self.lin; m=lambda a,x:pe.einsum('kl,lmn->kmn',a,x); a=lambda v:np.asarray(v,F_); g=self.coords.horizontal; z=jnp.zeros_like
    return state.replace(vorticity=z(state.vorticity),divergence=-g.laplacian(m(a(L['G']),state.temperature_variation)+a(L['c'])[:,None,None]*state.log_surface_pressure),temperature_variation=m(a(L['H']),state.divergence),log_surface_pressure=-m(a(L['nu'])[None],state.divergence),tracers=jax.tree.map(z,state.tracers),sim_time=None if state.sim_time is None else 0.)
  def implicit_inverse(self,state,step_size):
    L=self.lin; K=len(L['c']); lam=np.asarray(self.coords.horizontal.laplacian_eigenvalues); M=np.zeros((len(lam),2*K+1,2*K+1)); M[:]=np.eye(2*K+1); s=step_size
    for i,l in enumerate(lam): M[i,:K,K:2*K]+=s*l*L['G']; M[i,:K,2*K]+=s*l*L['c']
    M[:,K:2*K,:K]-=s*L['H']; M[:,2*K,:K]+=s*L['nu']; inv=np.linalg.inv(M).astype(F_); X=jnp.concatenate([state.divergence,state.temperature_variation,state.log_surface_pressure],0); Y=pe._vertical_matvec_per_wavenumber(inv,X); return state.replace(divergence=Y[:K],temperature_variation=Y[K:2*K],log_surface_pressure=Y[2*K:])
  def nonadvective_terms(self,state): return self.nonadvective_terms_and_velocities(state)[0]
  def nodal_velocities(self,state,aux=None): return self.nonadvective_terms_and_velocities(state)[1]
  def nonadvective_terms_and_velocities(self,state):
    f=self.fe; g=self.coords.horizontal; R=self.physics_specs.R; ka=self.physics_specs.kappa; e=lambda v:jnp.asarray(np.asarray(v,F_))[:,None,None]; I=lambda x:pe.einsum('kl,lmn->kmn',np.asarray(f['I'],F_),x); It=lambda x:pe.einsum('kl,lmn->kmn',np.asarray(f['It'],F_)[None],x)
    cu=jax.tree.map(g.to_nodal,sh.get_cos_lat_vector(state.vorticity,state.divergence,g,clip=False)); D=g.to_nodal(state.divergence); Tp=g.to_nodal(state.temperature_variation); T=Tp+e(self.reference_temperature); ps=jnp.exp(g.to_nodal(state.log_surface_pressure)); gx,gy=g.cos_lat_grad(state.log_surface_pressure,clip=False); gx,gy=g.to_nodal(gx),g.to_nodal(gy)
    vg=(cu[0]*gx+cu[1]*gy)*g.sec2_lat; pp=e(f['ap'])+e(f['bp'])*ps; p=e(f['A'])+e(f['B'])*ps; mass=D*pp+e(f['bp'])*ps*vg; cum=I(mass); tot=It(mass); dv=D*pp
    phi=(It(R*T*pp/p)-I(R*T*pp/p)); w=(e(f['B'])*ps*vg-cum)/p; dT=ka*T*w; dlp=-It(dv)/ps; F=-R*T*e(f['B'])*ps/p
    # pressure gradient force on ln(ps), as cos_lat * (u,v) / cos_lat^2 for the curl and divergence
    cor=self.coriolis_parameter*g.sec2_lat if self.coriolis_mode=='explicit' else 0.; fx=g.to_modal(F*gx*g.sec2_lat+cu[1]*cor); fy=g.to_modal(F*gy*g.sec2_lat-cu[0]*cor); dz=g.curl_cos_lat((fx,fy),clip=False); dd=g.div_cos_lat((fx,fy),clip=False)-g.laplacian(g.to_modal(phi)+self.physics_specs.g*jnp.asarray(self.orography))
    L=self.implicit_terms(state); clean=g.clip_wavenumbers; lp=g.to_modal(dlp)-L.log_surface_pressure
    if self.terrain_smoothed_log_sp: lp=lp+pe._terrain_advection_tendency(self,state,np.asarray(f['It']*f['bp']/(f['It']@f['bp']),F_),nodal_cos_lat_u=cu)
    N=state.replace(vorticity=clean(dz),divergence=clean(dd)-L.divergence,temperature_variation=clean(g.to_modal(dT))-L.temperature_variation,log_surface_pressure=clean(lp),tracers=jax.tree.map(jnp.zeros_like,state.tracers),sim_time=None if state.sim_time is None else 1.)
    sd=(e(f['B'])*tot-cum)/pp; t=(f['b'][1:-1]-f['c'][:-1])/np.diff(f['c']); mid=(1-e(t))*sd[:-1]+e(t)*sd[1:]; cl=g.cos_lat; u,v=cu[0]/cl,cu[1]/cl; wt=np.asarray(f['It']*f['bp'],F_)[None]
    return N,pe.NodalVelocities(u=u,v=v,sigma_dot=jnp.pad(mid,((1,1),(0,0),(0,0))),u_mean=pe.einsum('kl,lmn->kmn',wt,u),v_mean=pe.einsum('kl,lmn->kmn',wt,v))
class LayerwiseVFE(VFE,LayerwiseHybrid): pass
class FullVFE(VFE,pe.SemiLagrangianPrimitiveEquationsHybrid): pass
