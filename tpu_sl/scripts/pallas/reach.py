"""Mean loop counts per register of queries, from the departure points."""
import sys; sys.path.insert(0,'$OPT/pallas')
import jax,numpy as np,jax.numpy as jnp, flow
from dinosaur import semi_lagrangian_pallas as sp, lagrange_interpolation as li
for GN,L,S in (('TL127',32,2),('TL127',32,6),('TL63',32,2),('TL255',32,2)):
  g,sig,F,lon,sl,s=flow.setup(GN,L,1); ls=sp._max_lon_shift(S); seg=sp._segments(g,S,ls); lift=sp._Lift.create(L,g.longitude_nodes)
  lo,la,si=[sp._to_thinned_order(jnp.swapaxes(x,1,2),seg) for x in (lon,sl,s)]; k=sp._kept_lons(seg)[:,None]
  dx=np.floor(np.clip(np.asarray(sp._lon_displacement(g,lo,k,np.arange(g.longitude_nodes,dtype=np.int32)%k)),-ls,ls-1e-3))
  rows=np.arcsin(np.clip(np.asarray(la),-1,1))*g.latitude_nodes/np.pi+g.latitude_nodes/2-.5; dy=np.floor(np.clip(rows-np.arange(g.latitude_nodes)[None,:,None],-S,S))
  dz=np.clip(np.floor(np.asarray(si)*L-.5),0,L-2); dz=np.clip(dz-1,0,L-4)-np.arange(L)[:,None,None]; dz=np.clip(dz,-S-1,S)
  n=[]
  for x in (dx,dy,dz):
    r=np.asarray(lift(jnp.asarray(x))).reshape(g.latitude_nodes,lift.registers,-1); n.append(r.max(-1)-r.min(-1)+4)
  c=n[0]*n[1]*n[2]; print(GN,'S',S,'registers',lift.registers*g.latitude_nodes,'mean lon/lat/lev',[round(float(x.mean()),2) for x in n],'cells mean',round(float(c.mean()),1),'max',int(c.max()),flush=True)
