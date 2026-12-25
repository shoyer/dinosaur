"""Accuracy of thinning polar source rows for the interpolation only (CPU, gather, float64): interpolate from x[::q] in rows near the poles, compare with the full grid and with the truth.
usage: thin.py GRID FACTOR. Fields: rough modal scalar; wind component; nodal field with sharp fronts and limiter."""
import sys,jax; jax.config.update('jax_enable_x64',True)
import numpy as np,jax.numpy as jnp
from dinosaur import spherical_harmonic as sh, lagrange_interpolation as li
GN=sys.argv[1]; S=int(sys.argv[2]) if len(sys.argv)>2 else 2; SL=8
g=getattr(sh.Grid,GN)(); N,ny=g.nodal_shape; lat=np.arcsin(g.nodal_axes[1]); cos=np.cos(lat); rng=np.random.default_rng(0)
def tiers(fac=1.5,S=S):
  out=np.full(ny,N); row=np.pi/ny; r=0
  nmax=lambda c: max([n for n in (N//2**k for k in range(9)) if n and N%n==0 and n>=8 and (n<=2*SL or c*np.sin(min(2*np.pi*SL/n,np.pi/2))>=np.sin(S*row))])
  while r<ny//2:
    n=nmax(cos[r])
    if n==N: break
    e=r
    while e<ny//2 and fac*N*cos[e]<=n and nmax(cos[e])<N: e+=1
    e=max(e,r+1); out[r:e]=n; out[ny-e:ny-r]=n; r=e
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
W=cos/cos.sum(); pol=n<N; rms=lambda e: ' '.join(f'{x:.1e}' for x in (np.sqrt((e**2).mean(0)@W),np.sqrt((e**2).mean(0)[pol].mean()),np.sqrt((e**2).mean(0)[~pol].mean()),np.abs(e[:,pol]).max()))
lmax=g.total_wavenumbers-1
print('columns: rms global, rms thinned rows, rms other rows, max in thinned rows (all relative to the std of the field)')
for sp in (1.3,1.8,3.):
  k=rng.uniform(1,lmax,400); dr=rng.standard_normal((400,3)); dr/=np.linalg.norm(dr,axis=1)[:,None]; am=k**-(sp-.5); ph=rng.uniform(0,2*np.pi,400)
  ev=lambda r: sum(a*np.cos(kk*(d@r.reshape(3,-1))+h) for a,kk,d,h in zip(am,k,dr,ph)).reshape(N,ny)
  f=ev(r0); T=ev(p); sd=f.std(); A,B=interp(f,thin=False),interp(f)
  print(f'waves k^-{sp-.5:.1f}: full-grid error {rms((A-T)/sd)} | thinned error {rms((B-T)/sd)} | thinned-full {rms((B-A)/sd)}',flush=True)
# sharp nodal tracer with the limiter, advected over the pole and back by solid-body rotation, 1.3 rows a step
blob=lambda r,c0,w: (np.arccos(np.clip(np.tensordot(c0,r,1),-1,1))<w)*1.
row=np.pi/ny
def rot(t): c,s_=np.cos(t),np.sin(t); return np.array([[c,0,s_],[0,1,0],[-s_,0,c]])
for width in (3,8):
  c0=rot(-12*1.3*row)@np.array([0,0,1.]); f0=blob(r0,c0,width*row); M=lambda f: float((f.mean(0)@W))
  for lim in (False,True):
    for thin_ in (False,True):
      f=f0
      p=np.tensordot(rot(-1.3*row),r0,1); globals().update(ql=np.arctan2(p[1],p[0]),qs=p[2])
      for _ in range(24): f=interp(f,lim,thin_)
      T=blob(r0,rot(24*1.3*row)@c0,width*row); print(f'disc of radius {width} rows over the pole, 24 steps, limiter={lim}, thinned={thin_}: rms error/rms {np.sqrt(((f-T)**2).mean(0)@W)/np.sqrt((T**2).mean(0)@W):.4f} mass change {M(f)/M(f0)-1:+.2e} min {f.min():+.3f} max {f.max():.3f}',flush=True)
