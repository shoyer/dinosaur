"""k1 generalised: several sources with their own nodes (centres, boundaries) sharing horizontal weights, a subset of arrival rows,
and dense matmul caps for polar rows. See k1.py for the layout."""
import functools, jax, jax.numpy as jnp, numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from dinosaur import lagrange_interpolation as li, semi_lagrangian_streamed as st
ST=st.interpolate
from k1 import lift, unlift
add=lambda xs: functools.reduce(jnp.add,xs)
V=(8,128); INTERPRET=False

def kernel(Cs,ext,M,P,Slat,Sz,Slon,sx,sy,szs,R,NDS,first,warm,chunk_r=1):
  """Cs[g]: channels of source g; ext[g]: 1 if source g has one more level than the queries; szs[g]: vertical stencil size."""
  bl=sx//2-1; G=len(Cs); C=sum(Cs)
  xlo=-Slon-bl; xhi=P-1+Slon+sx-1-bl; NX=xhi-xlo+1; MM=M+max(ext)
  cg=[g for g in range(G) for _ in range(Cs[g])]; off=[sum(Cs[:g]) for g in range(G+1)]
  addr=lambda slot,c,z,x: ((slot*C+c)*MM+z)*NX+(x-xlo)
  def kern(*refs):
    *f,qi,al,wy,wz,b,o,ring,wxs,wys,wzs=refs
    s=pl.program_id(0); slot=s&(R-1)
    # ingest one source row: f[g] is [Cs[g]*(M+ext)*P*8,128], level m+M*s in slot m; the extra slot holds level 8M in sublane 0
    for c in range(C):
      g=cg[c]; cc=c-off[g]
      for x in range(xlo,xhi+1):
        p=x%P; m=(x-p)//P
        for a in range(M+ext[g]):
          y=f[g][pl.ds(((cc*(M+ext[g])+a)*P+p)*8,8),:]
          if m: y=pltpu.roll(y,(-m)%128,1)
          ring[pl.ds(addr(slot,c,a,x)*8,8),:]=y
    @pl.when(s>=warm)
    def _():
      j=s-warm
      for mm in range(M):
        for p in range(P):
          v=mm*P+p; vs=pl.ds(v*8,8)
          B=[b[0,v*8+a] for a in range(4+2*G)]
          r0=B[2]; nr=B[3]-r0+sy; case=add([(B[1]-B[0]+sx>n).astype(jnp.int32) for n in NDS[:-1]]) if len(NDS)>1 else 0
          # Offsets are taken nd at a time, for nd among NDS; keep them within the extended columns.
          nd=NDS[0]+add([jnp.where(case>i,NDS[i+1]-NDS[i],0) for i in range(len(NDS)-1)]) if len(NDS)>1 else NDS[0]
          d0=jnp.minimum(B[0],Slon+sx-bl-nd)
          q=qi[vs,:]; dd=(q&255)-128-d0; rr=((q>>8)&255)-128-r0
          a=al[vs,:]
          if sx==2: W=[1.-a,a]
          else: am1=a-1.; am2=a-2.; ap1=a+1.; W=[(-1/6)*a*am1*am2,.5*ap1*am1*am2,-.5*ap1*a*am2,(1/6)*ap1*a*am1]
          def put(dst,rel,ws,n):
            def body(t,_):
              dst[pl.ds(t*8,8),:]=add([jnp.where(rel+i==t,w,0.) for i,w in enumerate(ws)]); return _
            lax.fori_loop(0,n,body,0)
          put(wxs,dd,W,nd)
          put(wys,rr,[wy[pl.ds((n*M*P+v)*8,8),:] for n in range(sy)],nr)
          for g in range(G):
            sz=szs[g]; z0=B[4+2*g]; nz=B[5+2*g]-z0+sz; so=sum(szs[:g]); cs=range(off[g],off[g+1])
            zz=((q>>16)&255)-128-z0 if g==0 else ((q>>24)&255)-128-z0
            put(wzs,zz,[wz[pl.ds(((so+n)*M*P+v)*8,8),:] for n in range(sz)],nz)
            hi=(M-1+Sz+sz+1)//M+1; lo=-((Sz+sz+M)//M)
            def nest(ND):
              def go():
                def lz(iz,acc):
                  zt=mm+z0+iz; ms=lo+add([(zt>=M*n).astype(jnp.int32) for n in range(lo+1,hi+1)]); zm=zt-M*ms
                  if ext[g]: zm=jnp.where((zm==0)&(ms>0),M,zm)
                  ms=ms&7
                  wx=[pltpu.roll(wxs[pl.ds(t*8,8),:],ms,0) for t in range(ND)]
                  def lr(ir,inn):
                    w=pltpu.roll(wys[pl.ds(ir*8,8),:],ms,0); sl=(j+r0+ir+Slat+bl)&(R-1); out=[]
                    for i,c in enumerate(cs):
                      base=addr(sl,c,zm,p+d0)
                      out.append(inn[i]+w*add([wx[n]*ring[pl.ds((base+n)*8,8),:] for n in range(ND)]))
                    return tuple(out)
                  inn=lax.fori_loop(0,nr,lr,tuple(jnp.zeros(V,jnp.float32) for _ in cs))
                  w=wzs[pl.ds(iz*8,8),:]
                  return tuple(ac+w*pltpu.roll(i,(-ms)&7,0) for ac,i in zip(acc,inn))
                acc=lax.fori_loop(0,nz,lz,tuple(jnp.zeros(V,jnp.float32) for _ in cs))
                for i,c in enumerate(cs): o[pl.ds((c*M*P+v)*8,8),:]=acc[i]
              return go
            if len(NDS)>1: lax.switch(case,[nest(n) for n in NDS])
            else: nest(NDS[0])()
  return kern,NX,MM

def prep(g,lon,slat,sig,nodes,order,vorders,Slat,Sz,Slon,j0):
  dtype=jnp.float32; L,nx,ny=lon.shape; lon,slat,sig=(x.transpose(0,2,1) for x in (lon,slat,sig))
  bl=0 if order=='linear' else 1
  lo,hi=li.lat_clamp_bounds(g,Slat,order,dtype); lo,hi=(jnp.asarray(x)[j0:j0+ny,None] for x in (lo,hi))
  j=np.arange(j0,j0+ny,dtype=np.int32); k=np.arange(L,dtype=np.int32)
  h=li.horizontal_stencil(g,lon,slat,order,lat_bounds=(lo,hi),lat_window=li.latitude_cell_window(g,order,j+2-Slat,2*Slat+1,dtype))
  d=(h.lon_cell-np.arange(nx,dtype=np.int32)+nx//2)%nx-nx//2
  # Longitude clamp to the cells [-Slon, Slon) around the arrival point (the window edge value beyond).
  u=(lon-float(g.nodal_axes[0][0]))*(nx/(2*np.pi)); al=u-jnp.floor(u)
  al=jnp.where(d<-Slon,0.,jnp.where(d>=Slon,1-2.**-24,al)); d=jnp.clip(d,-Slon,Slon-1)-bl
  r=h.lat_cell-bl-(j[:,None]+2); zs=[]; wz=[]
  for n,vo in zip(nodes,vorders):
    zl,zh=li.level_clamp_bounds(n,L,Sz,dtype); e,c=li.level_cell_windows(n,vo,k,Sz,dtype); f=lambda x: x[:,None,None]
    zw=li.CellWindow(tuple(f(e[:,a]) for a in range(1,e.shape[1])),tuple(tuple(f(c[:,a,b]) for b in range(c.shape[2])) for a in range(c.shape[1])))
    v=li.vertical_stencil(sig,n,vo,is_tpu=True,sigma_bounds=(f(zl),f(zh)),level_window=zw); zs.append(v.indices[0]-k[:,None,None]); wz+=list(v.weights)
  return d,r,zs,al,list(h.lat_weights),wz

def interp_rows(Fs,g,lon,slat,sig,nodes,*,order,vorders,Slat,Sz,Slon,NDS,j0):
  """Fs[g]: [Cg, Lg, nx, ny_ext] halo-extended sources; queries [L,nx,ny_rows] arriving at rows j0.."""
  L,nx,ny=lon.shape; M,P=L//8,nx//128; assert L%8==0 and nx%128==0
  sx=sy=2 if order=='linear' else 4; bl=sx//2-1; szs=[2 if v=='linear' else 4 for v in vorders]; G=len(Fs)
  NDS=tuple(sorted({min(max(n,sx),2*Slon-1+sx) for n in NDS}|{2*Slon-1+sx}))
  nodes=[jnp.asarray(n,jnp.float32) for n in nodes]; ext=[F.shape[1]-L for F in Fs]; assert all(e in (0,1) for e in ext)
  d,r,zs,al,wy,wz=prep(g,lon,slat,sig,nodes,order,vorders,Slat,Sz,Slon,j0)
  R=1
  while R<2*Slat+sy: R*=2
  first=2-Slat-bl+j0; warm=2*Slat+sy-1; ne=Fs[0].shape[-1]
  qi=(d+128)|((r+128)<<8)
  for n,z in enumerate(zs): qi=qi|((z+128)<<(16+8*n))
  l=lambda x: lift(x,M,P)
  bd=lambda x: (lambda y:(y.min(-1),y.max(-1)))(l(x).reshape(ny,M*P,1024))
  B=[t for x in (d,r,*zs) for t in bd(x)]; B=jnp.stack(B+[B[0]]*(8-len(B)),-1).reshape(ny,1,M*P*8)
  def lift_source(F,e):
    C=F.shape[0]; x=F.transpose(1,0,3,2)  # [L+e, C, row, nx]
    y=lift(x[:L],M,P).reshape(C,ne,M,P*8,128)
    if e:  # level 8M in sublane 0 of one more slot, which otherwise repeats slot 0
      t=x[L:].reshape(1,C,ne,128,P).transpose(1,2,4,0,3); t=jnp.concatenate([t,y[:,:,0].reshape(C,ne,P,8,128)[...,1:,:]],3); y=jnp.concatenate([y,t.reshape(C,ne,1,P*8,128)],2)
    return y.transpose(1,0,2,3,4).reshape(ne,C*(M+e)*P*8,128)
  Cs=[F.shape[0] for F in Fs]; C=sum(Cs)
  kern,NX,MM=kernel(Cs,ext,M,P,Slat,Sz,Slon,sx,sy,szs,R,NDS,first,warm)
  row=lambda s: jnp.clip(s+first,0,ne-1); jq=lambda s: jnp.maximum(s-warm,0)
  sc=lambda n: pltpu.VMEM((n*8,128),jnp.float32); bs=lambda n,ix: pl.BlockSpec((None,n,128),lambda s:(ix(s),0,0)); q=M*P*8
  cat=lambda ws: jnp.concatenate([l(w) for w in ws],1)
  out=pl.pallas_call(kern,grid=(ny+warm,),
    in_specs=[*(bs(c*(M+e)*P*8,row) for c,e in zip(Cs,ext)),bs(q,jq),bs(q,jq),bs(sy*q,jq),bs(sum(szs)*q,jq),pl.BlockSpec((None,1,q),lambda s:(jq(s),0,0))],
    out_specs=bs(C*q,jq),out_shape=jax.ShapeDtypeStruct((ny,C*q,128),jnp.float32),
    interpret=INTERPRET,scratch_shapes=[sc(R*C*MM*NX),sc(2*Slon-1+sx),sc(2*Slat+sy+1),sc(2*Sz+max(szs)+3)])(*[lift_source(F,e) for F,e in zip(Fs,ext)],l(qi),l(al),cat(wy),cat(wz),B)
  o=unlift(out.reshape(ny,C,q,128),M,P).transpose(2,0,3,1)
  return [o[a:b] for a,b in zip(np.cumsum([0]+Cs),np.cumsum(Cs))]

def interp(Fs,g,*a,**k): return interp_ext([li.extend_with_pole_halo(F,g) for F in Fs],g,*a,**k)

def interp_ext(E,g,lon,slat,sig,nodes,*,order='cubic',vorders=('cubic',),Slat=2,Sz=2,Slon=8,NDS=(4,5,6,8,12),cap=None,cap_prec=lax.Precision.HIGH,b_len=1):
  """E[g]: [Cg,Lg,nx,ny+4]. Dense caps where S_lon cells are shorter than S_lat rows."""
  L,nx,ny=lon.shape
  if cap is None: cap=int((np.sqrt(1-g.nodal_axes[1]**2)*Slon<Slat).sum())//2
  mid=interp_rows(E,g,lon[...,cap:ny-cap],slat[...,cap:ny-cap],sig[...,cap:ny-cap],nodes,order=order,vorders=vorders,Slat=Slat,Sz=Sz,Slon=Slon,NDS=NDS,j0=cap)
  if not cap: return mid
  lb=li.lat_clamp_bounds(g,Slat,order,jnp.float32); zb=[li.level_clamp_bounds(jnp.asarray(n,jnp.float32),L,Sz,jnp.float32) for n in nodes]; out=[]
  for a,b in ((0,cap),(ny-cap,ny)):
    out.append(ST([st.Source(F,jnp.asarray(n,jnp.float32),vo) for F,n,vo in zip(E,nodes,vorders)],g,lon[...,a:b],slat[...,a:b],sig[...,a:b],order=order,
      lat_bounds=tuple(jnp.asarray(x)[a:b] for x in lb),level_bounds=zb,max_lat_shift=Slat,max_vertical_shift=Sz,first_arrival_row=a,b_len=b_len,lon_precision=cap_prec))
  return [jnp.concatenate([s,m,n],-1) for s,m,n in zip(out[0],mid,out[1])]

def streamed_patch(slon_per_row=4,**kw):
  """Stand-in for semi_lagrangian_streamed.interpolate that uses the kernel."""
  orig=st.interpolate
  def f(sources,grid,lon,sin_lat,sigma,*,order,lat_bounds,level_bounds,max_lat_shift,max_vertical_shift,first_arrival_row=0,b_len=1,lon_precision=lax.Precision.HIGH):
    Sl,Sz=max(1,max_lat_shift),max(1,max_vertical_shift)
    return interp_ext([s.values for s in sources],grid,lon,sin_lat,sigma,[s.nodes for s in sources],order=order,vorders=[s.vertical_order for s in sources],Slat=Sl,Sz=Sz,Slon=min(slon_per_row*Sl,kw.get('slmax',12)),cap_prec=lon_precision,b_len=b_len)
  return orig,f
