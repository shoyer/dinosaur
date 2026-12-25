import sys; sys.path.insert(0,'.')
import jax,numpy as np
from dinosaur import semi_lagrangian as sl, semi_lagrangian_pallas_test as t, semi_lagrangian_pallas as sp
g=t._grid(160,32); f,q,z=t._setup(g,8,2); S=1
print(sp._segments(g,S,sp._max_lon_shift(S)))
I=lambda m: lambda f,g,q: sl.interpolate_3d(f,g,*q,z,order='cubic',vertical_order='cubic',method=m,max_lat_shift=S,max_vertical_shift=S)
a=I('pallas')(f,g,q); b=t._reference(I('gather'),f,g,q,S)
print(np.abs(np.asarray(a-b)).max((0,1,2)).round(4))
