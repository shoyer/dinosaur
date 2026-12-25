pip install -q xprof 2>&1 | tail -2
pip list 2>/dev/null | grep -i -E '^(jax|jaxlib|libtpu|xprof) '
python - <<'P'
import jax, jax.numpy as jnp, time
f=jax.jit(lambda x: jnp.tanh(x@x)); x=jnp.ones((4096,4096),jnp.float32); f(x).block_until_ready()
with jax.profiler.trace('out/prof'):
  for _ in range(5): x=f(x)
  jax.device_get(x[0,0])
print(jax.devices(), jax.devices()[0].memory_stats() and jax.devices()[0].memory_stats().get('bytes_limit'))
P
find out -type f | xargs ls -la
