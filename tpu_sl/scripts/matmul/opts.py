"""Experimental switches: 'high-ring-win' style strings -> module flags."""
import jax, dinosaur.semi_lagrangian_matmul as m
from jax import lax
PREC=dict(high=lax.Precision.HIGH,x3=lax.DotAlgorithmPreset.BF16_BF16_F32_X3,one=lax.Precision.DEFAULT)
def apply(x=''):
  jax.clear_caches()  # interpolate_3d is jitted with its own cache
  on=set(filter(None,str(x).split('-')))
  if hasattr(m,'_TPU_LON_PRECISION'): m._TPU_LON_PRECISION=next((PREC[o] for o in on if o in PREC),None)
  for o,a in dict(ring='_TPU_RING_WINDOW',win='_TPU_WINDOW_LOOKUP',str='_TPU_STREAMED').items():
    if hasattr(m,a): setattr(m,a,o in on)
    elif o in on: raise ValueError(a)
  if hasattr(m,'_TPU_STREAMED_WIND_BLOCK'): m._TPU_STREAMED_WIND_BLOCK=1 if 'b1' in on else 2
  import dinosaur.semi_lagrangian_streamed as st
  if 'pal' in on:
    import k2; st.interpolate=k2.streamed_patch()[1]; m._TPU_STREAMED=True
  elif 'k2' in __import__('sys').modules: st.interpolate=__import__('k2').ST
