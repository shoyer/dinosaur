import sys; sys.path.insert(0,'.')
import jax,jax.numpy as jnp,numpy as np,warnings; warnings.simplefilter('always')
from dinosaur import semi_lagrangian as sl, semi_lagrangian_pallas_test as t
for n,S,Sz,L in ((16,6,2,8),(16,5,6,9),(32,12,3,10),(16,2,2,8),(32,14,2,8)):
  g=t._grid(2*n,n); f,q,z=t._setup(g,L,2,cells=min(S,3))
  a,b=[sl.interpolate_3d(f,g,*q,z,order='cubic',method=m,max_lat_shift=S,max_vertical_shift=Sz) for m in ('pallas','gather')]
  d=np.abs(np.asarray(a-b)).max((0,1,2)); print(n,S,Sz,L,'max diff mid rows',d[n//4:-(n//4)].max(),'all',d.max(),flush=True)
