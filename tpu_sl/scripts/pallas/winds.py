"""One transport under strong winds: time and true error. winds.py GRID L C W FLAGS(lim,nogather) SCENARIO..."""
import sys,json,time,jax,numpy as np,jax.numpy as jnp
from dinosaur import semi_lagrangian as sl, spherical_harmonic as sh
GN,L,C,W=sys.argv[1],*map(int,sys.argv[2:5]); FL=sys.argv[5].split(','); g=getattr(sh.Grid,GN)(); nx,ny=g.nodal_shape
A=6.371e6; DT=1800.; sig=(np.arange(L)+.5)/L; lon,sl_=g.nodal_mesh; lat=np.arcsin(sl_); cl=np.cos(lat); s=sig[:,None,None]
R=np.stack([cl*np.cos(lon),cl*np.sin(lon),sl_]); E=np.stack([-np.sin(lon),np.cos(lon),0*lon]); N=np.cross(R,E,axis=0)
rng=np.random.default_rng(0); wn=2*np.pi/nx
K=rng.normal(size=(C,12,3)); K/=np.linalg.norm(K,axis=-1,keepdims=True); K*=rng.uniform(3,nx/16,(C,12,1)); PH=rng.uniform(0,6.28,(C,12)); KZ=rng.uniform(-9,9,(C,12)); AM=1/np.sqrt(1+(np.linalg.norm(K,axis=-1)/6)**2)
def field(x,z): return np.stack([sum(AM[c,k]*np.sin(np.einsum('i,i...->...',K[c,k],x)+KZ[c,k]*z+PH[c,k]) for k in range(12)) for c in range(C)])
def scenario(name):
  sh_=(L,nx,ny); u=np.zeros(sh_); v=np.zeros(sh_); dz=np.zeros(sh_); V=np.zeros((3,)+sh_)
  p=name.split('+')
  if 'typical' in p:
    u+=40*np.exp(-((s-.25)/.25)**2)*np.sin(2*lat)**2+10*np.sin(6*lon+4*lat+3*s)*cl; v+=15*np.cos(5*lon-3*lat+4*s)*cl; dz+=.4*np.sin(5*lon+2*lat+3*s)*np.sin(np.pi*s)+.1*rng.normal(size=sh_)
  if 'jet' in p:  # 100 m/s, meandering
    c0=np.pi/4*np.sign(lat); prof=np.exp(-((np.abs(lat)-np.pi/4+.15*np.sin(5*lon+2*s))/.2)**2)*np.exp(-((s-.25)/.3)**2); u+=100*prof*.87; v+=100*prof*.5*np.cos(5*lon+2*s)
  if 'pole' in p:  # 60 m/s straight across both poles, turning with height
    th=2*np.pi*sig; ax=np.stack([np.cos(th),np.sin(th),0*th]); V+=60*np.stack([ax[1][:,None,None]*R[2]-ax[2][:,None,None]*R[1],ax[2][:,None,None]*R[0]-ax[0][:,None,None]*R[2],ax[0][:,None,None]*R[1]-ax[1][:,None,None]*R[0]])
  if 'vnoise' in p: dz+=rng.uniform(-1.5,1.5,sh_)
  if 'hnoise' in p: q=1.2*np.pi/ny*A/DT; u+=q*rng.uniform(-.7,.7,sh_); v+=q*rng.uniform(-.7,.7,sh_)
  if 'random' in p:  # anywhere in the window: every register loops over nearly all of it
    m=(W-.1)*np.pi/ny*A/DT; u+=m*rng.uniform(-.7,.7,sh_); v+=m*rng.uniform(-.7,.7,sh_); dz+=rng.uniform(-W+.1,W-.1,sh_)
  D=-(E[:,None]*u+N[:,None]*v+V)*DT/A; d=np.linalg.norm(D,axis=0); X=R[:,None]*np.cos(d)+D*np.sinc(d/np.pi)
  z=np.clip(s+dz/L,sig[0],sig[-1]); rows=np.abs(np.arcsin(np.clip(X[2],-1,1))-lat)*ny/np.pi
  return X,z,dict(max_ms=round(float(d.max()*A/DT)),max_rows=round(float(rows.max()),2),max_levels=round(float(np.abs(z-s).max()*L),2))
f32=lambda x: jnp.asarray(x,jnp.float32); F=f32(field(R[:,None],s))
kw=dict(order='cubic',vertical_order='cubic',max_lat_shift=W,max_vertical_shift=W)
if 'lim' in FL: kw['limiter']='quasi_monotone'
NN=8
for name in sys.argv[6:]:
  X,z,info=scenario(name); q=(f32(np.arctan2(X[1],X[0])),f32(X[2]),f32(z)); truth=field(X,z)
  def loop(m):
    f=lambda F,q: sl.interpolate_3d(F,g,*q,sig,method=m,**kw)
    return jax.jit(lambda F,q: jax.lax.scan(lambda c,i:(c*.5+.5*f(c,(q[0]+1e-4*i,*q[1:])),None),F,jnp.arange(NN,dtype=jnp.float32))[0]),jax.jit(f)
  r=dict(name=name,grid=GN,L=L,W=W,flags=sys.argv[5],**info)
  for m in ['pallas']+([] if 'nogather' in FL else ['gather']):
    h,one=loop(m); run=lambda: jax.device_get(h(F,q).ravel()[:4])
    if m=='pallas':
      run(); T=[]
      for _ in range(7): t=time.perf_counter(); run(); T.append((time.perf_counter()-t)/NN*1e3)
      r.update(ms=round(float(np.median(T)),3),spread=[round(min(T),3),round(max(T),3)])
    y=np.asarray(one(F,q)); e=y-truth; P=max(4,ny//12); k=lambda a: [float(f'{np.sqrt((a**2).mean()):.3g}'),float(f'{np.abs(a).max():.3g}')]
    r[m+'_err']=dict(mid=k(e[...,P:-P]),polar=k(np.concatenate([e[...,:P],e[...,-P:]],-1)))
    if m=='pallas': yp=y
    else: d=yp-y; r['diff_mid']=k(d[...,P:-P])
  print(json.dumps(r),flush=True)
