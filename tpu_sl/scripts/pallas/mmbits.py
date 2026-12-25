"""Bits of the reordering variants on this backend."""
import sys,os; sys.path.insert(0,'.')
import jax,numpy as np,jax.numpy as jnp
from flow import *
from dinosaur import semi_lagrangian as sl, semi_lagrangian_pallas as sp, semi_lagrangian_pallas_test as t, spherical_harmonic as sh
r={}
for name,g in (('TL127',sh.Grid.TL127()),('small',t._grid(192,32))):
  f,q,z=t._setup(g,32,5)
  def run(f,*q):
    y,vjp=jax.vjp(lambda f,*q: sl.interpolate_3d(f,g,*q,z,method='pallas',vertical_order='cubic',max_lat_shift=2,max_vertical_shift=2),f,*q); return y,vjp(jnp.cos(y))
  base=None
  for v in ('one','mm','one-mm'):
    sp._VARIANT=v; jax.clear_caches(); o=jax.device_get(jax.jit(run)(f,*q)); o=jax.tree.leaves(o); base=base or o
    print(name,v,'max diff / max, values then gradients',[float(np.abs(a-b).max()/np.abs(b).max()) for a,b in zip(o,base)],flush=True)
