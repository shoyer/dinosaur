import jax, jax.numpy as jnp
f=jax.jit(lambda x: jnp.tanh(x@x)); x=jnp.ones((512,512),jnp.float32); f(x).block_until_ready()
with jax.profiler.trace('$OPT/matmul/cputrace'):
  for _ in range(5): x=f(x)
  jax.device_get(x[0,0])
