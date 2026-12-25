import sys,time,jax,numpy as np,jax.numpy as jnp; from unittest import mock
sys.path.insert(0,'$OPT/pallas')
import k2,flow; from dinosaur import semi_lagrangian as sl, lagrange_interpolation as li
k2.INTERPRET=jax.default_backend()=='cpu'
g,z,F,*q=flow.setup(sys.argv[1],int(sys.argv[2]),int(sys.argv[3])); L=len(z)
for o,vo in (('cubic','cubic'),('linear','linear'),('cubic','linear')):
  ref=sl.interpolate_3d(F,g,*q,z,order=o,vertical_order=vo,method='gather',max_lat_shift=2,max_vertical_shift=2)
  with mock.patch.object(jax,'default_backend',return_value='tpu'):
    t=time.time(); v=jax.jit(lambda F,*q: k2.interp([F],g,*q,[z],order=o,vorders=(vo,))[0])(F,*q); e=np.abs(np.asarray(v)-np.asarray(ref)); print(o,vo,'err',e.max(),'by |lat| band',e.max((0,1,2))[:: max(1,g.nodal_shape[1]//16)].round(6),round(time.time()-t,1),'s',flush=True)
SD=jnp.concatenate([F[:1]*0+1,F[:1]],1); SD=SD[:,:L+1]; bd=np.linspace(0,1,L+1)
ref=li.interpolate_3d_wind_and_sigma_dot_gather(F,SD[0],g,*q,z,bd,max_lat_shift=1,max_vertical_shift=1)
with mock.patch.object(jax,'default_backend',return_value='tpu'):
  v=jax.jit(lambda F,S,*q: k2.interp([F,S],g,*q,[z,bd],order='linear',vorders=('linear','linear'),Slat=1,Sz=1,Slon=4))(F,SD,*q); print('fused err',[float(np.abs(np.asarray(a)-np.asarray(b)).max()) for a,b in zip(v,(ref[0],ref[1][None]))])
