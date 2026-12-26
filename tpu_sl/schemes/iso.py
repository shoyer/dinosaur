"""States with a constant reference temperature. iso(GRID,K,case): case 'jw' or 'a'/'b' (ERA5, file CASE_GRID_K.npz with physical temperature)."""
import os; from common import *; from common import _setup_jw
from dinosaur import filtering
TREF=float(__import__('os').environ.get('TREF','300'))*1.
def iso(GN,K,case,rename={}):
  g=getattr(sh.Grid,GN)(); v=hc.HybridCoordinates.ecmwf137_interpolated(K,p_top=10.); c=cs.CoordinateSystem(g,v); T=np.full(K,TREF)
  if case=='jw':
    g,c,s,aux,oro=_setup_jw(GN,K); dT=np.asarray(aux[xu.REF_TEMP_KEY],float)-TREF; one=np.zeros((K,)+g.modal_shape,np.float32); one[:,0,0]=dT*float(g.to_modal(jnp.ones(g.nodal_shape))[0,0]); s=s.replace(temperature_variation=s.temperature_variation+one)
    return g,c,s.replace(tracers={'q':s.temperature_variation*1e-3}),T,oro
  d=np.load(f'{case}_{GN}_{K}.npz'); d={k:(d[k][0] if d[k].ndim==4 else d[k]) for k in d.files}; vor,div=sh.uv_nodal_to_vor_div_modal(g,jnp.asarray(d['u_component_of_wind']),jnp.asarray(d['v_component_of_wind']))
  s=pe.State(vorticity=vor,divergence=div,temperature_variation=g.to_modal(jnp.asarray(d['temperature']-TREF,jnp.float32)),log_surface_pressure=g.to_modal(jnp.asarray(np.log(d['ps']),jnp.float32)),tracers={'q':g.to_modal(jnp.asarray(d['specific_humidity']))})
  s=g.clip_wavenumbers(s); return g,c,f32(s),T,filtering.exponential_filter(g,order=2)(g.to_modal(jnp.asarray(d['oro'])))
