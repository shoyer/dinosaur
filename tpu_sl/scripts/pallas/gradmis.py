"""How far the old backward (unthinned, unclamped matmul) is from the exact one, by cause."""
import sys,jax,numpy as np,jax.numpy as jnp
from dinosaur import semi_lagrangian_pallas as sp, semi_lagrangian as sl, semi_lagrangian_pallas_test as T
new=sp._matmul_arguments
def old(g,lon,S): return lon,None
def noclamp(g,lon,S): return lon,new(g,lon,S)[1]
def smooth(F,g,L):
  lon,s=np.meshgrid(*g.nodal_axes,indexing='ij'); la=np.arcsin(s); c=np.cos(la); k=np.arange(L)[:,None,None]/L
  return jnp.asarray(np.stack([250+20*s+8*c**2*np.sin(3*lon+2*k)+4*c**3*np.cos(5*lon-3*la)*s, 30*c*np.sin(lon+k)+5*c**4*np.sin(7*lon)]),jnp.float32)
g=T._grid(128,64)
for field in ('smooth','noise'):
  for cells in (1.,2.,6.,10.):
    F,q,z=T._setup(g,8,2,cells=cells); F=smooth(F,g,8) if field=='smooth' else F
    w=jnp.asarray(np.random.default_rng(3).standard_normal(F.shape),jnp.float32)
    lon=q[0]; clamped=float((np.asarray(new(g,lon,2)[0])!=np.asarray(lon)).mean())
    def grads(m):
      sp._matmul_arguments=m
      # the kernel's own value isn't needed for a linear cotangent: use the reference directly
      def f(F,lon,sl_,sg):
        lon2,st=m(g,lon,2); from dinosaur import semi_lagrangian_matmul as mm
        return mm.interpolate_3d_grid(F,g,lon2,sl_,sg,z,order='cubic',limiter=None,vertical_order='cubic',limiter_bound_reference=None,max_lat_shift=2,max_vertical_shift=2,lon_stride=st)[0]
      return jax.jit(lambda a: jax.vjp(f,*a)[1](w))((F,*q))
    a=grads(new); n=lambda x,y: ' '.join(f'{float(jnp.linalg.norm((u-v).ravel())/jnp.linalg.norm(v.ravel())):.1e}' for u,v in zip(x,y))
    print(f'{field} displacement <= {cells} rows, zonally clamped {clamped:.2%}: relative error of gradient wrt (field, lon, sin lat, sigma): old {n(grads(old),a)} | thinned but unclamped {n(grads(noclamp),a)}',flush=True)
