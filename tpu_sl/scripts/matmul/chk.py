"""Interpolated values of the matmul options vs gather. usage: chk.py GRID L OPTS... (on CPU the TPU code path is forced)"""
import sys,jax,numpy as np,jax.numpy as jnp,itertools; from unittest import mock
sys.path.insert(0,'$OPT/matmul')
import opts
from dinosaur import spherical_harmonic as sh, semi_lagrangian as sl
ctx=mock.patch.object(jax,'default_backend',return_value='tpu') if jax.default_backend()=='cpu' else mock.patch.dict({})
g=getattr(sh.Grid,sys.argv[1])(); L=int(sys.argv[2]); nx,ny=g.nodal_shape; r=np.random.default_rng(0)
lon,slat=g.nodal_mesh; sig=(np.arange(L)+.5)/L; lat=np.arcsin(slat)
F=np.stack([20*np.sin(3*lon+2*s*4)*np.cos(lat)**2+a+30*s+5*np.cos(5*lon-lat*7)*np.cos(lat) for a in (0,250,30) for s in sig]).reshape(3,L,nx,ny).astype('f')
dx=2*np.pi/nx; dy=np.pi/ny
lo=lon+dx*(2*np.sin(lon+lat*3)/np.maximum(np.cos(lat),.03)*np.cos(lat)+r.uniform(-1,1,(L,nx,ny))*1.5)
la=np.clip(lat+dy*(1.2*np.cos(2*lon)+r.uniform(-1,1,(L,nx,ny))*.7),-np.pi/2,np.pi/2)
si=np.clip(sig[:,None,None]+(1/L)*(1.1*np.sin(lon*2)+r.uniform(-1,1,(L,nx,ny))*.8),0,1)
a=[jnp.asarray(x,jnp.float32) for x in (F,lo,np.sin(la),si)]
def run(F,lo,sla,si,method,vo,lim): return sl.interpolate_3d(F,g,lo,sla,si,sig,order='cubic',vertical_order=vo,limiter=lim,method=method,max_lat_shift=2,max_vertical_shift=2)
ct=jnp.asarray(r.normal(size=F.shape),jnp.float32)
def vg(m,vo,lim):
  opts_run=jax.jit(lambda *a: jax.vjp(lambda *a: run(*a,m,vo,lim),*a)[0]); v=opts_run(*a)
  gr=jax.jit(jax.grad(lambda *a: (run(*a,m,vo,lim)*ct).sum(),argnums=(0,1,3)))(*a); return [np.asarray(v),*map(np.asarray,gr)]
for vo,lim in (('cubic',None),('linear',None),('cubic','quasi_monotone')):
  ref=vg('gather',vo,lim)
  for o in sys.argv[3:]:
    opts.apply('' if o=='base' else o)
    with ctx: v=vg('matmul',vo,lim)
    print(vo,lim,o,'max|dv| by ch',np.abs(v[0]-ref[0]).max((1,2,3)),'rms',np.sqrt(((v[0]-ref[0])**2).mean((1,2,3))),'grad rel max',[float('%.2g'%(np.abs(x-y).max()/np.abs(y).max())) for x,y in zip(v[1:],ref[1:])],flush=True)
W=a[0]; SD=jnp.concatenate([W[2],W[2,-1:]],0); bd=np.linspace(0,1,L+1)
from dinosaur import lagrange_interpolation as li
def fused(m): return jax.jit(lambda *q: (li.interpolate_3d_wind_and_sigma_dot_gather if m=='gather' else opts.m.interpolate_3d_wind_and_sigma_dot)(W,SD,g,*q,sig,bd,max_lat_shift=1,max_vertical_shift=1))(*a[1:])
try:
  ref=fused('gather')
  for o in sys.argv[3:]:
    opts.apply('' if o=='base' else o)
    with ctx: v=fused('matmul')
    print('fused',o,'max',[float('%.2g'%np.abs(np.asarray(x)-np.asarray(y)).max()) for x,y in zip(v,ref)])
except Exception as e: print('fused FAILED',repr(e)[:500])
