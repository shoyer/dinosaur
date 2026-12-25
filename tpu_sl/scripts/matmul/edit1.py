import re
p='dinosaur/semi_lagrangian_matmul.py'; s=open(p).read()
def rep(a,b,n=1):
  global s
  assert s.count(a)==n,(s.count(a),a); s=s.replace(a,b)
rep("""# TPU (8, 128) tiling of 32-bit arrays: the minor""","""# Longitude products on TPU: contract the deviation of each source row from its
# zonal mean, with the mean added back afterwards (the weights sum to one).
# The deviations need fewer significant bits than the fields, so three bfloat16
# passes replace the six of a full float32 product. None keeps full precision.
_TPU_LON_PRODUCT_PRECISION: jax.lax.PrecisionLike = None

# TPU (8, 128) tiling of 32-bit arrays: the minor""")
# helper
rep("""def _gather_lat_with_halo(""","""def _split_zonal_mean(
    f_lat: jax.Array, plan_is_tpu: bool
) -> tuple[jax.Array, jax.Array | None]:
  \"\"\"Splits [..., n_lon] rows into deviations and zonal means.

  Returns `(f_lat, None)` unless the reduced-precision longitude products
  (`_TPU_LON_PRODUCT_PRECISION`) apply. The mean only has to be the same
  number in both places, not accurate, so it is a constant for
  differentiation purposes on neither side: gradients flow through both.
  \"\"\"
  if (
      _TPU_LON_PRODUCT_PRECISION is None
      or not plan_is_tpu
      or f_lat.dtype != jnp.float32
  ):
    return f_lat, None
  mean = f_lat.mean(axis=-1, keepdims=True)
  return f_lat - mean, mean


def _gather_lat_with_halo(""")
open(p,'w').write(s)
