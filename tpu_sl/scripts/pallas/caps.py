"""Dense longitude products for a few arrival rows near the poles: levels are batched in blocks instead of scanned one by one."""
import functools, jax, jax.numpy as jnp, numpy as np
from jax import lax
from dinosaur import lagrange_interpolation as li
def _at(slots,ws,n):  # [b,nx] stencils -> [b,n,nx]
  a=jnp.arange(n,dtype=jnp.int32)[:,None]
  return functools.reduce(jnp.add,[w[:,None]*(s[:,None]==a).astype(w.dtype) for s,w in zip(slots,ws)])
def interpolate(E,g,lon,slat,sig,nodes,rows,*,order,vorders,Slat,Sz,prec=lax.Precision.HIGH,block=8):
  """E[g]: [C,Lg,nx,ny+4]; queries [L,nx,len(rows)] arriving at `rows`. Returns [C,L,nx,len(rows)] per source."""
  dt=jnp.float32; L,nx,nj=lon.shape; rows=np.asarray(rows,np.int32); lon,slat,sig=(x.transpose(0,2,1) for x in (lon,slat,sig))
  bl=0 if order=='linear' else 1; Wl=2*Slat+2+2*bl; r0=rows+2-Slat-bl; nb=L//block; assert L%block==0
  lb=tuple(jnp.asarray(x)[rows][:,None] for x in li.lat_clamp_bounds(g,Slat,order,dt)); lw=li.latitude_cell_window(g,order,rows+2-Slat,2*Slat+1,dt)
  h=li.horizontal_stencil(g,lon,slat,order,lat_bounds=lb,lat_window=lw)          # arrays [L,nj,nx]
  src=[]
  for F,n,vo in zip(E,nodes,vorders):
    C,Lg=F.shape[:2]; n=jnp.asarray(n,dt); bz=0 if vo=='linear' else 1; pz=Sz+bz; Wz=2*Sz+2+2*bz; k=np.arange(L,dtype=np.int32); f=lambda x: x[:,None,None]
    x=F.transpose(3,1,0,2)  # [row,level,C,nx]
    x=jnp.stack([x[np.clip(r0+w,0,F.shape[3]-1)] for w in range(Wl)],2)  # [nj,level,Wl,C,nx]
    mean=x.mean(-1,keepdims=True); x=jnp.pad(x-mean,[(0,0),(pz,Wz)]+[(0,0)]*3); mean=jnp.pad(mean,[(0,0),(pz,Wz)]+[(0,0)]*3)
    e,c=li.level_cell_windows(n,vo,k,Sz,dt); zl,zh=li.level_clamp_bounds(n,L,Sz,dt)
    zw=li.CellWindow(tuple(f(e[:,a]) for a in range(1,e.shape[1])),tuple(tuple(f(c[:,a,b]) for b in range(c.shape[2])) for a in range(c.shape[1])))
    v=li.vertical_stencil(sig,n,vo,is_tpu=True,sigma_bounds=(f(zl),f(zh)),level_window=zw)
    src.append((x,mean,Wz,C,[i-(k[:,None,None]-pz) for i in v.indices],v.weights))
  fold=lambda x: x.reshape(nb,block*nj,nx)
  xs=dict(k=jnp.arange(nb)*block,lon=[fold(i) for i in h.lon_indices],wx=[fold(w) for w in h.lon_weights],lat=[fold(i-r0[:,None]) for i in h.lat_indices],wy=[fold(w) for w in h.lat_weights],
          z=[[fold(i) for i in s[4]] for s in src],wz=[[fold(w) for w in s[5]] for s in src])
  def body(_,q):
    W=_at(q['lon'],q['wx'],nx); wy=_at(q['lat'],q['wy'],Wl); out=[]
    for (x,mean,Wz,C,_i,_w),z,wz in zip(src,q['z'],q['wz']):
      def win(a):  # [block*nj, Wz, Wl*C, nx or 1]
        a=lax.dynamic_slice_in_dim(a,q['k'],block+Wz-1,1).swapaxes(0,1)
        return jnp.stack([a[w:w+block] for w in range(Wz)],2).reshape(block*nj,Wz,Wl*C,-1)
      p=win(x); y=jnp.einsum('bkm,bmi->bki',p.reshape(block*nj,-1,nx),W,precision=prec).reshape(block*nj,Wz,Wl*C,nx)+win(mean)
      y=(y*_at(z,wz,Wz)[:,:,None]).sum(1).reshape(block*nj,Wl,C,nx); out.append((y*wy[:,:,None]).sum(1).reshape(block,nj,C,nx))
    return None,out
  _,out=lax.scan(body,None,xs)
  return [o.reshape(L,nj,-1,nx).transpose(2,0,3,1) for o in out]
