"""Accuracy of thinning polar source rows for the interpolation only (CPU, gather, float64): interpolate from x[::q] in rows near the poles, compare with the full grid and with the truth.
usage: thin.py GRID FACTOR. Fields: rough modal scalar; wind component; nodal field with sharp fronts and limiter."""
import sys,jax; jax.config.update('jax_enable_x64',True)
import numpy as np,jax.numpy as jnp
from dinosaur import spherical_harmonic as sh, lagrange_interpolation as li
GN=sys.argv[1]; S=int(sys.argv[2]) if len(sys.argv)>2 else 2; SL=8
g=getattr(sh.Grid,GN)(); N,ny=g.nodal_shape; lat=np.arcsin(g.nodal_axes[1]); cos=np.cos(lat); rng=np.random.default_rng(0)
def tiers(fac=1.5,S=S):
  out=np.full(ny,N); row=np.pi/ny; r=0
  nmax=lambda c: max([n for n in (N//2**k for k in range(9)) if N%n==0 and n>=8 and (n<=2*SL or c*np.sin(min(2*np.pi*SL/n,np.pi/2))>=np.sin(S*row))])
  while r<ny//2:
    n=nmax(cos[r])
    if n==N: break
    e=r
    while e<ny//2 and fac*N*cos[e]<=n and nmax(cos[e])<N: e+=1
    assert e>r,(r,n,fac*N*cos[r]); out[r:e]=n; out[ny-e:ny-r]=n; r=e
  return out
n=tiers(); print(GN,'tiers',[(int(x),int((n[:ny//2]==x).sum())) for x in np.unique(n)])
# queries: smooth + random displacement of up to S rows in any direction
lon,sl=np.meshgrid(*g.nodal_axes,indexing='ij'); la=np.arcsin(sl); d=np.tan(S*np.pi/ny*.95*rng.uniform(0,1,la.shape)); a=rng.uniform(0,2*np.pi,la.shape)
e=np.stack([-np.sin(lon),np.cos(lon),0*lon]); no=np.stack([-np.sin(la)*np.cos(lon),-np.sin(la)*np.sin(lon),np.cos(la)]); r0=np.stack([np.cos(la)*np.cos(lon),np.cos(la)*np.sin(lon),np.sin(la)])
p=r0+d*np.cos(a)*e+d*np.sin(a)*no; p/=np.linalg.norm(p,axis=0); ql=np.arctan2(p[1],p[0]); qs=p[2]
def interp(f,limit=False,thin=True):
  st=li.horizontal_stencil(g,ql,qs,'cubic'); x=np.asarray(li.extend_with_pole_halo(jnp.asarray(f)[None],g))[0]; out=np.empty((N,ny)); lo=np.empty((N,ny)); hi=np.empty((N,ny))
  for m in np.unique(n) if thin else [N]:
    rows=np.where(n==m)[0] if thin else np.arange(ny); q=N//m; u=ql[:,rows]/(2*np.pi/m); c=np.floor(u).astype(int); al=u-c
    w=np.stack([-al*(al-1)*(al-2)/6,(al+1)*(al-1)*(al-2)/2,-(al+1)*al*(al-2)/2,(al+1)*al*(al-1)/6]); v=0; L=np.inf; H=-np.inf
    for j in range(4):
      for i in range(4):
        y=x[((c+i-1)%m)*q,np.asarray(st.lat_indices[j])[:,rows]]; v=v+w[i]*np.asarray(st.lat_weights[j])[:,rows]*y
        if i in(1,2) and j in(1,2): L=np.minimum(L,y); H=np.maximum(H,y)
    out[:,rows]=np.clip(v,L,H) if limit else v
  return out
m,l=g.modal_mesh; W=cos/cos.sum(); pol=n<N; rms=lambda e: (float(np.sqrt((e**2).mean(0)@W)),float(np.sqrt((e**2).mean(0)[pol].mean())),float(np.abs(e).max()))
L=l.max()
for name,sp in (('scalar l^-1.3',1.3),('scalar l^-1.8',1.8)):
  # truth: rotate instead: a field that is a sum of plane-wave-like harmonics evaluated exactly
  x=rng.standard_normal(g.modal_shape)*g.mask*np.where(l>0,np.maximum(l,1.)**-sp,0); f=np.asarray(g.to_nodal(jnp.asarray(x))); s=f.std()
  P=sh.Grid(longitude_wavenumbers=g.longitude_wavenumbers,total_wavenumbers=g.total_wavenumbers,longitude_nodes=N,latitude_nodes=ny)
  a_,b_=interp(f,thin=False)/s,interp(f)/s
