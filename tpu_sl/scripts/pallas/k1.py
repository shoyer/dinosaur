"""Adaptive-window elementwise kernel (Pallas), lifted longitude and level axes.

lon i = p + P*q (q = lane, P = nlon/128), level k = m + M*s (s = sublane, M = L/8): a shift of the source by any number of
longitudes, levels or rows is a different register-aligned slice of a halo-extended copy, so the kernel only multiplies and adds.
Loop bounds are the range of cells each register of queries actually reaches: cost follows the real displacements, not the window.
"""
import functools, jax, jax.numpy as jnp, numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from dinosaur import lagrange_interpolation as li

def prep_queries(g,lon,slat,sig,nodes,order,vorder,Slat,Sz,Slon,dtype=jnp.float32):
  """[L,nx,ny] queries -> packed first-stencil offsets, alpha, lat weights, level weights on [L,ny,nx]."""
  L,nx,ny=lon.shape; n=nodes.shape[0]
  lon,slat,sig=(x.transpose(0,2,1) for x in (lon,slat,sig))
  bl=0 if order=='linear' else 1; bz=0 if vorder=='linear' else 1
  lo,hi=li.lat_clamp_bounds(g,Slat,order,dtype); zl,zh=li.level_clamp_bounds(nodes,L,Sz,dtype)
  j=np.arange(ny,dtype=np.int32); k=np.arange(L,dtype=np.int32)
  lw=li.latitude_cell_window(g,order,j+2-Slat,2*Slat+1,dtype)
  e,c=li.level_cell_windows(nodes,vorder,k,Sz,dtype)
  zw=li.CellWindow(tuple(e[:,a][:,None,None] for a in range(1,e.shape[1])),tuple(tuple(c[:,a,b][:,None,None] for b in range(c.shape[2])) for a in range(c.shape[1])))
  h=li.horizontal_stencil(g,lon,slat,order,lat_bounds=(jnp.asarray(lo)[:,None],jnp.asarray(hi)[:,None]),lat_window=lw)
  v=li.vertical_stencil(sig,nodes,vorder,is_tpu=True,sigma_bounds=(zl[:,None,None],zh[:,None,None]),level_window=zw)
  d=(h.lon_cell-np.arange(nx,dtype=np.int32)+nx//2)%nx-nx//2
  wrap=jnp.abs(d)>Slon
  d=jnp.clip(d,-Slon,Slon)-bl; r=h.lat_cell-bl-(j[:,None]+2); z=v.indices[0]-k[:,None,None]
  u=(lon-float(g.nodal_axes[0][0]))*(nx/(2*np.pi)); al=u-jnp.floor(u)
  return (d,r,z),al,h.lat_weights,v.weights,wrap

def lift(x,M,P):  # [L, ..., nx] -> [..., M*P*8, 128]
  L,*mid,nx=x.shape; n=len(mid)
  x=x.reshape(8,M,*mid,128,P); x=x.transpose(*range(2,2+n),1,3+n,0,2+n)
  return x.reshape(*mid,M*P*8,128)
def unlift(x,M,P):  # [..., M*P*8,128] -> [L, ..., nx]
  *mid,_,_=x.shape; n=len(mid)
  x=x.reshape(*mid,M,P,8,128).transpose(n+2,n,*range(n),n+3,n+1)
  return x.reshape(8*M,*mid,128*P)

def make_kernel(C,M,P,Slat,Sz,Slon,sx,sy,sz,R,NDS,first,warm,ND_hoist=True):
  bl=sx//2-1; bz=sz//2-1
  xlo=-Slon-bl; xhi=P-1+Slon+sx-1-bl        # extended p range
  # stencil starts: cubic levels may be shifted at the ends of the column by up to 1 cell either way
  zlo=-Sz-bz-1; zhi=M-1+Sz+sz-1-bz+1
  NX=xhi-xlo+1; NZ=zhi-zlo+1
  def ring_addr(slot,c,z,x): return ((slot*C+c)*M+z)*NX+(x-xlo)
  def kern(f,qi,al,wy,wz,b,o,ring,wxs,wys,wzs):
    s=pl.program_id(0); slot=s&(R-1)
    for c in range(C):
      for x in range(xlo,xhi+1):
        p=x%P; m=(x-p)//P
        for a in range(M):
          y=f[pl.ds(((c*M+a)*P+p)*8,8),:]
          if m: y=pltpu.roll(y,(-m)%128,1)
          ring[pl.ds(ring_addr(slot,c,a,x)*8,8),:]=y
    @pl.when(s>=warm)
    def _():
      j=s-warm
      for mm in range(M):
        for p in range(P):
          v=mm*P+p; vs=pl.ds(v*8,8)
          B=[b[0,v*8+a] for a in range(6)]   # dmin,dmax,rmin,rmax,zmin,zmax of the first stencil node
          d0,r0,z0=B[0],B[2],B[4]; nd=B[1]-B[0]+sx; nr=B[3]-B[2]+sy; nz=B[5]-B[4]+sz
          q=qi[vs,:]
          dd=(q&255)-128-d0; rr=((q>>8)&255)-128-r0; zz=((q>>16)&255)-128-z0
          a=al[vs,:]
          if sx==2: W=[1.-a,a]
          else: am1=a-1.; am2=a-2.; ap1=a+1.; W=[(-1/6)*a*am1*am2,.5*ap1*am1*am2,-.5*ap1*a*am2,(1/6)*ap1*a*am1]
          def put(dst,rel,ws):
            def body(t,_):
              dst[pl.ds(t*8,8),:]=functools.reduce(jnp.add,[jnp.where(rel+n==t,w,0.) for n,w in enumerate(ws)]); return _
            return body
          lax.fori_loop(0,nd,put(wxs,dd,W),0)
          lax.fori_loop(0,nr,put(wys,rr,[wy[pl.ds((n*M*P+v)*8,8),:] for n in range(sy)]),0)
          lax.fori_loop(0,nz,put(wzs,zz,[wz[pl.ds((n*M*P+v)*8,8),:] for n in range(sz)]),0)
          def nest(ND):
            def go():
              def lz(iz,acc):
                # contract in the source's sublane alignment: level z = zm + M*ms sits ms sublanes away
                zt=mm+z0+iz; lo=(zlo)//M; hi=zhi//M
                ms=lo+functools.reduce(jnp.add,[(zt>=M*n).astype(jnp.int32) for n in range(lo+1,hi+1)]) if hi>lo else jnp.int32(0); zm=zt-M*ms; ms=ms&7
                wx=[pltpu.roll(wxs[pl.ds(t*8,8),:],ms,0) for t in range(ND)]
                def lr(ir,inn):
                  w=pltpu.roll(wys[pl.ds(ir*8,8),:],ms,0); out=[]
                  sl=(j+r0+ir+Slat+bl)&(R-1)
                  for c in range(C):
                    base=ring_addr(sl,c,zm,p+d0)
                    t=wx[0]*ring[pl.ds(base*8,8),:]
                    for n in range(1,ND): t=t+wx[n]*ring[pl.ds((base+n)*8,8),:]
                    out.append(inn[c]+w*t)
                  return tuple(out)
                inn=lax.fori_loop(0,nr,lr,tuple(jnp.zeros((8,128),jnp.float32) for _ in range(C)))
                w=wzs[pl.ds(iz*8,8),:]
                return tuple(ac+w*pltpu.roll(i,(-ms)&7,0) for ac,i in zip(acc,inn))
              acc=lax.fori_loop(0,nz,lz,tuple(jnp.zeros((8,128),jnp.float32) for _ in range(C)))
              for c in range(C): o[pl.ds((c*M*P+v)*8,8),:]=acc[c]
            return go
          idx=sum((nd>n).astype(jnp.int32) for n in NDS[:-1]) if len(NDS)>1 else 0
          if len(NDS)>1: lax.switch(idx,[nest(n) for n in NDS])
          else: nest(NDS[0])()
  return kern,(NX,NZ)

def interp(F,g,lon,slat,sig,nodes,order='cubic',vorder='cubic',Slat=2,Sz=2,Slon=8,NDS=(4,5,6,8,12,20),ret_prep=False):
  C,L,nx,ny=F.shape; M,P=L//8,nx//128; sx=sy=2 if order=='linear' else 4; sz=2 if vorder=='linear' else 4
  NDS=tuple(sorted({min(max(n,sx),2*Slon+sx) for n in NDS}|{2*Slon+sx}))
  nodes=jnp.asarray(nodes,jnp.float32)
  ext=li.extend_with_pole_halo(F,g)  # [C,L,nx,ny+4]
  (d,r,z),al,wy,wz,wrap=prep_queries(g,lon,slat,sig,nodes,order,vorder,Slat,Sz,Slon)
  bl=sx//2-1
  R=1
  while R<2*Slat+sy: R*=2
  first=2-Slat-bl; warm=2*Slat+sy-1
  qi=(d+128)|((r+128)<<8)|((z+128)<<16)
  li3=lambda x: lift(x,M,P)      # [ny, M*P*8, 128]
  def bounds(x):
    y=li3(x).reshape(ny,M*P,1024); return y.min(-1),y.max(-1)
  B=[t for x in (d,r,z) for t in bounds(x)]; B=jnp.stack(B+[B[0]]*2,-1).reshape(ny,1,M*P*8)
  fl=lift(ext.transpose(1,0,3,2),M,P).transpose(1,0,2,3).reshape(ny+4,C*M*P*8,128)  # [row,C*M*P*8,128]
  WY=jnp.concatenate([li3(w) for w in wy],1); WZ=jnp.concatenate([li3(w) for w in wz],1)
  kern,(NX,NZ)=make_kernel(C,M,P,Slat,Sz,Slon,sx,sy,sz,R,NDS,first,warm)
  row=lambda s: jnp.clip(s+first,0,ny+3); jq=lambda s: jnp.maximum(s-warm,0)
  T=pltpu.VMEM
  sc=lambda n: T((n*8,128),jnp.float32)
  bs=lambda n,ix: pl.BlockSpec((None,n,128),lambda s: (ix(s),0,0))
  args=(fl,li3(qi),li3(al),WY,WZ,B)
  out=pl.pallas_call(kern,grid=(ny+warm,),
    in_specs=[bs(C*M*P*8,row),bs(M*P*8,jq),bs(M*P*8,jq),bs(sy*M*P*8,jq),bs(sz*M*P*8,jq),pl.BlockSpec((None,1,M*P*8),lambda s:(jq(s),0,0))],
    out_specs=bs(C*M*P*8,jq),out_shape=jax.ShapeDtypeStruct((ny,C*M*P*8,128),jnp.float32),
    scratch_shapes=[sc(R*C*M*NX),sc(2*Slon+sx),sc(2*Slat+sy+1),sc(2*Sz+sz+3)])(*args)
  o=unlift(out.reshape(ny,C,M*P*8,128),M,P)  # [L,ny,C,nx]
  return o.transpose(2,0,3,1)
