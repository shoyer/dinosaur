import sys; sys.path.insert(0,'$OPT/pallas'); import aot,jax,jax.numpy as jnp
from jax.experimental import pallas as pl
def k(variant):
  def f(x,q,o):
    acc=q[...]
    for n in (0,5,77,127):
      if variant=='slice': y=x[pl.ds(8,8),pl.ds(n,1)]
      elif variant=='index': y=x[pl.ds(8,8),n][:,None]
      elif variant=='value': y=x[pl.ds(8,8),:][:,n:n+1]
      acc=acc+jnp.broadcast_to(y,(8,128))
    o[...]=acc
  return f
for v in ('slice','index','value'):
  try: aot.compile(lambda x,q: pl.pallas_call(k(v),out_shape=jax.ShapeDtypeStruct((8,128),jnp.float32))(x,q),jnp.zeros((16,128)),jnp.zeros((8,128))); print(v,'ok')
  except Exception as e: print(v,'FAILED',str(e)[:300])
