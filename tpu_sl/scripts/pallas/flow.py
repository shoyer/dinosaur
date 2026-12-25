"""Realistic synthetic departure points: jets, waves, small scales. dt 30 min."""
import numpy as np, jax.numpy as jnp
from dinosaur import spherical_harmonic as sh
def setup(GN,L,C,jet=60.,v=25.,w=1.0,noise=.15,dt=1800.,seed=0):
  g=getattr(sh.Grid,GN)(); nx,ny=g.nodal_shape; r=np.random.default_rng(seed)
  lon,slat=g.nodal_mesh; lat=np.arcsin(slat); cl=np.cos(lat); sig=(np.arange(L)+.5)/L; s=sig[:,None,None]
  shear=np.exp(-((s-.25)/.25)**2)
  def noi(a): return a*r.normal(size=(L,nx,ny))
  u=jet*shear*np.sin(2*lat)**2*(1+.3*np.sin(3*lon+5*s))+v*.6*np.sin(6*lon+4*lat+3*s)*cl+noi(noise*3)
  vv=v*np.cos(5*lon-3*lat+4*s)*cl+v*.3*np.sin(11*lon+7*lat)*cl+noi(noise*3)
  sd=w/L*(np.sin(5*lon+2*lat+3*s)*np.sin(np.pi*s)+.4*np.sin(17*lon+9*lat))+noi(noise*.3/L)
  a=6.371e6; lo=lon-u*dt/(a*np.maximum(cl,1e-3)); la=lat-vv*dt/a
  over=np.abs(la)>np.pi/2; la=np.where(over,np.sign(la)*np.pi-la,la); lo=np.where(over,lo+np.pi,lo); si=np.clip(s-sd,0,1)
  F=np.stack([20*np.sin(3*lon+2*q*4+c)*cl**2+c*3+30*q+5*np.cos(5*lon-lat*7+c)*cl+2*np.sin(23*lon)*np.sin(19*lat)*cl for c in range(C) for q in sig]).reshape(C,L,nx,ny)
  f=lambda x: jnp.asarray(x,jnp.float32)
  return g,sig,f(F),f(lo),f(np.sin(la)),f(si)
