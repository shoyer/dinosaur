import sys,time,jax,numpy as np,jax.numpy as jnp
from dinosaur import spherical_harmonic as sh, semi_lagrangian as sl, sigma_coordinates as sc
import lw
def setup(gn,L,C,Slon=4,polar=False,seed=0,amp=(1.8,1.8)):
  g=getattr(sh.Grid,gn)(); nx,ny=g.nodal_shape; z=np.asarray(sc.SigmaCoordinates.equidistant(L).centers); lon,s_=g.nodal_axes; lat=np.arcsin(s_)
  rng=np.random.default_rng(seed); dl=2*np.pi/nx; dp=np.pi/ny; k=np.arange(L)[:,None,None]/L
  I,J=np.meshgrid(lon,lat,indexing='ij'); sm=lambda a,b,c: np.sin(a*I+c*3*k+b*J)
  u=(Slon-.5)*(.6*np.cos(J)**2+.4*sm(3,4,1))*np.ones_like(k); v=amp[0]*sm(5,3,2); w=amp[1]*sm(4,-5,3)
  lonq=lon[None,:,None]+u*dl; latq=np.clip(lat+v*dp,lat[0]-.4*dp,lat[-1]+.4*dp); zq=np.clip(z[:,None,None]+w/L,z[0],z[-1])
  F=np.stack([-60*z[:,None,None]+(30*np.cos(J)**2)*(1+c)+3*np.sin((3+c)*I+5*J)*np.cos(4*z)[:,None,None]+rng.normal(size=(L,nx,ny))*.3 for c in range(C)])
  f=lambda a: jnp.asarray(a,jnp.float32)
  return g,z,f(F),f(lonq),f(np.sin(latq)),f(zq)
if __name__=='__main__':
  for gn,L in(('TL63',8),):
    g,z,F,lo,sl_,zq=setup(gn,L,2)
    for vo in('cubic','linear'):
      A=sl.interpolate_3d(F,g,lo,sl_,zq,z,order='cubic',vertical_order=vo,method='gather',max_lat_shift=2,max_vertical_shift=2)
      for Q,sub,scan in(((1,8,64),'x','z'),((8,16,8),'z','y'),((8,8,16),'z','x')):
        t=time.time(); W=jax.jit(lambda *a: lw.interp(*a[:1],g,*a[1:],z,Qs=Q,sub=sub,scan=scan,vorder=vo))(F,lo,sl_,zq); print(gn,vo,Q,sub,scan,'max|d|',float(jnp.abs(A-W).max()),'of',float(jnp.abs(A).max()),round(time.time()-t,1),'s',flush=True)
