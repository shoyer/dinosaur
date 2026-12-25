import sys; sys.path.insert(0,'.')
import jax,jax.numpy as jnp,numpy as np
from dinosaur import semi_lagrangian as sl, semi_lagrangian_pallas_test as t, semi_lagrangian_pallas as sp
for n,S,Sz,L in ((16,5,6,9),(16,2,2,8),(16,5,2,9),(16,3,2,9)):
  g=t._grid(2*n,n); f,q,z=t._setup(g,L,2,cells=min(S,3))
  print(sp._segments(g,S,sp._max_lon_shift(S)))
  I=lambda m: lambda f,g,q: sl.interpolate_3d(f,g,*q,z,order='cubic',method=m,max_lat_shift=S,max_vertical_shift=Sz)
  a=I('pallas')(f,g,q); b=t._reference(I('gather'),f,g,q,S)
  print(n,S,Sz,L,'per row',np.abs(np.asarray(a-b)).max((0,1,2)).round(4),flush=True)
