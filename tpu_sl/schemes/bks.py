"""Time on one chip of one latitude shard's interpolation kernel, without communication. bks.py GRID L C"""
import sys,time,json,jax,numpy as np,jax.numpy as jnp
import flow
from dinosaur import semi_lagrangian_pallas as sp, lagrange_interpolation as li
GN,L,C=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); g,sig,F,lon,slat,s=flow.setup(GN,L,C); S,V=3,6; W=li.HALO_WIDTH; H=S+W; n=g.latitude_nodes
ext=li.extend_with_pole_halo(F,g); nodes=jnp.asarray(sig,jnp.float32); ext=jnp.pad(ext,[(0,0),(0,0),(0,0),(S,S)],mode='edge'); print('limits',float(jnp.abs(slat).max()),flush=True)
def case(Y,iy):
  r=n//Y; r0=iy*r; x=ext[:,:,:,r0-H+W+S:r0+r+H+W+S]; q=[a[:,:,r0:r0+r] for a in (lon,slat,s)]
  block=sp._Block(np.arange(r0,r0+r,dtype=np.int32),np.arange(L,dtype=np.int32),row_origin=-H)
  f=jax.jit(lambda x,a,b,c: sp._interpolate_slabs([sp._Source(x,nodes,'cubic',C)],g,a,b,c,block,order='cubic',lat_shift=S,level_shift=V)[0])
  y=jax.block_until_ready(f(x,*q)); t=[]
  for i in range(16):
    a=q[0]+1e-6*(i%3+1); jax.block_until_ready(a); t0=time.perf_counter(); jax.block_until_ready(f(x,a,*q[1:])); t.append(time.perf_counter()-t0)
  return y,np.array(t)*1e3
full,t=case(1,0); base=float(np.median(t)); print(json.dumps(dict(grid=GN,y=1,ms=round(base,3))),flush=True)
for Y,iy in ((2,0),(4,0),(4,1),(8,0),(8,1),(8,3)):
  y,t=case(Y,iy); r=n//Y; m=float(np.median(t)); print(json.dumps(dict(grid=GN,y=Y,iy=iy,ms=round(m,3),lo=round(float(t.min()),3),speedup=round(base/m,2),max_err=float(jnp.abs(y-full[...,iy*r:(iy+1)*r]).max()))),flush=True)
