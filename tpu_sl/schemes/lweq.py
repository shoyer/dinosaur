"""Primitive equations with layer-wise transport (lw.py)."""
from lw import *
from dinosaur import primitive_equations as pe, spherical_harmonic as sh, coordinate_systems as cs
def _h_interp(eq,fields,dep,limited_start):
  g=eq.coords.horizontal; o=dict(order=eq.interpolation_order); m=sl._resolve_interpolation_method(eq.interpolation_method,g); ls=eq.max_lat_shift
  if m=='pallas':
    from dinosaur import semi_lagrangian_pallas as sp
    src=sp._Source(fields,jnp.zeros(1,jnp.float32),'none',limited_start); lon,slat=dep.lon,dep.sin_lat
    if sp._is_supported([src],g,(lon,slat),eq.interpolation_order,ls,None): return sp._interpolate([src],g,lon,slat,jnp.zeros_like(lon),eq.interpolation_order,ls,None)[0]
  f=lambda x,lim:sl._interpolate_2d_multi(x,g,dep.lon,dep.sin_lat,limiter=lim,method=m,max_lat_shift=ls,**o); n=limited_start
  return f(fields,None) if n>=fields.shape[0] else jnp.concatenate([f(fields[:n],None),f(fields[n:],'quasi_monotone')],0)
class _Lw:
  column_kind='cubic'; column_window=3
  @functools.cached_property
  def column(self):
    v=self._lw_nodes; return Column(v.centers,v.boundaries,self.column_kind,self.column_window)
  def departure_points(self,velocities,dt,initial_guess=None):
    c=self.coords; ug=None if initial_guess is None else dataclasses.replace(initial_guess.full,sigma=None)
    if self.merge_mean:
      cat=lambda a,b:jnp.concatenate([a,b.reshape((1,)+a.shape[1:])],0); g=None if ug is None else sl.DeparturePoints(cartesian=jnp.concatenate([ug.cartesian,initial_guess.horizontal.cartesian[:,None]],1),sigma=None)
      d=sl.horizontal_departure_points(cat(velocities.u,velocities.u_mean),cat(velocities.v,velocities.v_mean),c.horizontal,dt,iterations=self.departure_iterations,initial_guess=g,method=self.interpolation_method,max_lat_shift=self.max_lat_shift)
      full=sl.DeparturePoints(cartesian=d.cartesian[:,:-1],sigma=None); hor=sl.DeparturePoints(cartesian=d.cartesian[:,-1],sigma=None)
    else:
      k=dict(iterations=self.departure_iterations,method=self.interpolation_method,max_lat_shift=self.max_lat_shift); full=sl.horizontal_departure_points(velocities.u,velocities.v,c.horizontal,dt,initial_guess=ug,**k); hor=sl.horizontal_departure_points(velocities.u_mean,velocities.v_mean,c.horizontal,dt,initial_guess=None if ug is None else initial_guess.horizontal,**k)
    _,dep=self.column.solve(velocities.sigma_dot,dt/2)
    return pe.PrimitiveDeparturePoints(full=dataclasses.replace(full,sigma=dep),horizontal=hor)
  merge_mean=True
  def semi_lagrangian_transport(self,state,departure,*,predictor_stage=False):
    passive={}
    if pe._passive_tracers_skip_transport(self,predictor_stage=predictor_stage): state,passive=pe._split_passive_tracers(self,state)
    g=self.coords.horizontal; mod=[k for k in state.tracers if k not in self.nodal_tracers]; nod=[k for k in state.tracers if k in self.nodal_tracers]
    u,v=sh.vor_div_to_uv_nodal(g,state.vorticity,state.divergence,clip=False)
    X=jnp.stack([u,v,g.to_nodal(state.temperature_variation),*(g.to_nodal(state.tracers[k]) for k in mod),*(jnp.asarray(state.tracers[k]) for k in nod)])
    col=self.column; dep=departure.full.sigma; so=(col.v.weights(dep),dep); lon,slat=g.nodal_mesh; ntr=X.shape[0]-3
    def vertical(X):
      if self.monotone_tracers and ntr: return jnp.concatenate([col.apply(X[:3],so),col.apply(X[3:],so,True)],0)
      return col.apply(X,so)
    X=vertical(X); W=sl.cartesian_wind(X[0],X[1],lon,slat); Y=_h_interp(self,jnp.concatenate([W,X[2:]],0),departure.full,4 if self.monotone_tracers else 99)
    ua,va=sl._finish_wind_transport(Y[:3],departure.full,g,True,self._planetary_rotation_rate)
    X=vertical(jnp.concatenate([ua[None],va[None],g.zero_nodal_padding(Y[3:])],0))
    sp=jnp.asarray(state.log_surface_pressure); an=sp.at[...,0,0].set(0); lnp=pe._transport_log_surface_pressure(self,an,departure); n=len(mod)
    out=pe._reassemble_modal_state(g,X[0],X[1],X[2],lnp,tuple(X[3+i] for i in range(n)),mod,state.sim_time)
    return out.replace(log_surface_pressure=out.log_surface_pressure+(sp-an),tracers={**out.tracers,**{k:X[3+n+i] for i,k in enumerate(nod)},**passive})
class LayerwiseHybrid(_Lw,pe.SemiLagrangianPrimitiveEquationsHybrid):
  @property
  def _lw_nodes(self): return self._reference_vertical_nodes
class LayerwiseSigma(_Lw,pe.SemiLagrangianPrimitiveEquations):
  @property
  def _lw_nodes(self): return self._vertical_nodes
def make(kind,*a,**k):
  """kind: '3d' or 'lw-cubic', 'lw-remap', 'lw-linear'"""
  if kind=='3d': return pe.SemiLagrangianPrimitiveEquationsHybrid(*a,**k)
  k.pop('vertical_interpolation_order',None); eq=LayerwiseHybrid(*a,**k); eq.column_kind=kind.split('-')[1]; eq.column_window=(k.get('max_vertical_shift',6)+1)//2; return eq
