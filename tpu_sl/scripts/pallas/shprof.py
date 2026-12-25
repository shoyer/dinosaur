import sys,time; sys.path.insert(0,'.')
import jax,jax.numpy as jnp,numpy as np
from dinosaur import semi_lagrangian_pallas_sharding_test as T, semi_lagrangian_pallas_test as t, semi_lagrangian_pallas as sp
sp._INTERPRET=True
g=t._grid(32,16); n=[0]; ck=sp._call_kernel
def rec(*a,**k): n[0]+=1; return ck(*a,**k)
sp._call_kernel=rec
def tm(name,f):
  n[0]=0; t0=time.time(); jax.block_until_ready(f()); print(f'{name:36s} {time.time()-t0:6.1f} s, {n[0]} kernel calls traced',flush=True)
L=16
tm('grad 1',lambda: T._values_and_gradients(g,L))
def fwd(grid,L,**k):
  f,q,_=t._setup(grid,L,1,cells=2.5); return T._interpolate(f,grid,*q,limited=False,levels=L,order='linear',**k)
tm('fwd linear z2x2y2',lambda: fwd(T._sharded(g,2,2,2),16)); tm('fwd linear y8',lambda: fwd(T._sharded(g,1,1,8),16)); tm('fwd linear z4 L12',lambda: fwd(T._sharded(g,4,1,1),12))
for m in ((2,1,1),(1,2,1),(1,1,2)): tm(f'grad {m}',lambda: T._values_and_gradients(T._sharded(g,*m),L))
