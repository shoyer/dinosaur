import jax, jax.numpy as jnp
def g(x): return jnp.tanh(x@x)
def h(x): return jax.lax.scan(lambda c,_:(g(c),None),x,None,length=3)[0]
f=jax.jit(h); x=jnp.ones((512,512),jnp.float32)
t=f.lower(x).compile().as_text(); print(t[:6000])
