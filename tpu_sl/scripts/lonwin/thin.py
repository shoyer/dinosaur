"""If each row keeps only n = nlon/2^k longitudes (n >= f*nlon*cos lat), how much of a resolved field is lost, and how large are zonal shifts?"""
import sys,jax; jax.config.update('jax_enable_x64',True)
import numpy as np,jax.numpy as jnp
from dinosaur import spherical_harmonic as sh
for GN in ('TL63','TL127','TL255'):
  g=getattr(sh.Grid,GN)(); nl,ny=g.nodal_shape; lat=np.arcsin(g.nodal_axes[1]); c=np.cos(lat); m,l=g.modal_mesh; rng=np.random.RandomState(0)
  for name,p in (('steep l^-1.8 amp',1.8),('rough l^-1.3 amp',1.3)):
    x=rng.randn(*g.modal_shape)*g.mask*np.where(l>0,np.maximum(l,1.)**-p,0)*1.0; f=np.asarray(g.to_nodal(jnp.asarray(x))); F=np.fft.rfft(f,axis=0)
    for fac in (1.0,1.5,2.0):
      n=np.array([min(nl//2**k for k in range(6) if nl//2**k>=max(fac*nl*ci,16)) if fac*nl*ci<=nl/2 else nl for ci in c]); keep=np.arange(F.shape[0])[:,None]<n[None]/2; e=np.fft.irfft(F*keep,n=nl,axis=0)-f; w=c/c.sum(); rows=n<nl
      sh_=[int(np.ceil((u*1800/(6.371e6*c*2*np.pi/n)).max())) for u in (60,100)]; s0=[int(np.ceil((u*1800/(6.371e6*c*2*np.pi/nl)).max())) for u in (60,100)]
      print(f'{GN} {name} f={fac}: rows thinned {rows.sum()}/{ny}, points {n.sum()/(nl*ny):.2f} of full, rms lost {np.sqrt((e**2).mean(0)@w/((f**2).mean(0)@w)):.1e}, worst row {np.sqrt((e**2).mean(0)).max()/f.std():.1e}, max shift in cells at 60/100 m/s, 30 min: {s0} -> {sh_}',flush=True)
