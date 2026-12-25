import sys,os; sys.path.insert(0,'.')
import jax,numpy as np
from dinosaur import semi_lagrangian as sl, semi_lagrangian_pallas_test as t, semi_lagrangian_pallas as sp
g=t._grid(192,32); f,q,z=t._setup(g,12,2); r={}
for v in ('','mm','one','one-out','mm-out'):
  sp._VARIANT=v; jax.clear_caches(); r[v]=np.asarray(sl.interpolate_3d(f,g,*q,z,method='pallas',max_lat_shift=2,max_vertical_shift=2)); print(v,np.abs(r[v]-r['']).max(),flush=True)
