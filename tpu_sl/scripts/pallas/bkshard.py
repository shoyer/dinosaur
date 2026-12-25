"""Time on one chip of one shard's kernel work for a transport, without communication. bkshard.py GRID L C"""
import sys,time,json,jax,numpy as np,jax.numpy as jnp
import flow
from dinosaur import semi_lagrangian_pallas as sp, lagrange_interpolation as li
GN,L,C=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); g,sig,F,lon,slat,s=flow.setup(GN,L,C); S=2; H=S+li.HALO_WIDTH; n=g.latitude_nodes
ext=li.extend_with_pole_halo(F,g); segs=sp._segments(g,S,sp._max_lon_shift(S)); nodes=jnp.asarray(sig,jnp.float32)
def case(Z,Y,iz,iy):
  r=n//Y; l=L//Z; h=S+2 if Z>1 else 0; r0=iy*r; l0=iz*l
  # As in _interpolate_shard: rows beyond the pole halo are edge copies.
  x=jnp.pad(ext,[(0,0),(h,h),(0,0),(S,S)],mode='edge')
  x=x[:,l0:l0+l+2*h,:,r0-H+li.HALO_WIDTH+S:r0+r+H+li.HALO_WIDTH+S]
  q=[jnp.pad(a[l0:l0+l,:,r0:r0+r],[(h,h),(0,0),(0,0)],mode='edge') for a in (lon,slat,s)]
  if Y==1: pass
  block=sp._Block(sp._local_segments(segs,r0,r0+r),np.arange(r0,r0+r,dtype=np.int32),np.clip(np.arange(l0-h,l0+l+h),0,L-1).astype(np.int32),row_origin=-H)
  f=jax.jit(lambda x,a,b,c: sp._interpolate_block([sp._Source(x,nodes,'cubic',C)],g,a,b,c,block,order='cubic',lat_shift=S,level_shift=S)[0][:,h:h+l])
  y=jax.block_until_ready(f(x,*q)); t=[]
  for i in range(12):
    a=q[0]+1e-6*(i%3+1); jax.block_until_ready(a); t0=time.perf_counter(); jax.block_until_ready(f(x,a,*q[1:])); t.append(time.perf_counter()-t0)
  return y,np.array(t)*1e3
full,t=case(1,1,0,0); base=np.median(t); print(json.dumps(dict(shard='1 chip',ms=round(float(base),3),lo=round(t.min(),3),hi=round(t.max(),3))),flush=True)
for Z,Y,iz,iy in ((1,2,0,0),(1,4,0,0),(1,4,0,1),(1,8,0,0),(1,8,0,1),(1,8,0,3),(2,1,0,0),(2,4,0,1),(4,2,1,0)):
  y,t=case(Z,Y,iz,iy); r=n//Y; l=L//Z; e=float(jnp.abs(y-full[:,iz*l:(iz+1)*l,:,iy*r:(iy+1)*r]).max()); m=float(np.median(t))
  print(json.dumps(dict(z=Z,y=Y,iz=iz,iy=iy,ms=round(m,3),lo=round(t.min(),3),hi=round(t.max(),3),efficiency=round(float(base)/(Z*Y*m),2),max_err=e)),flush=True)
