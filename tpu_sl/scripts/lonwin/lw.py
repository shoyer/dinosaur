"""Prototype: elementwise 3-D window interpolation with a 'lifted' (strided-split) layout, so all shifts are along major axes."""
import functools,itertools,math,jax,numpy as np,jax.numpy as jnp
from jax import lax
from dinosaur import lagrange_interpolation as li
f32=jnp.float32
def lift(E,axis,s,Q,h):
  """[..., n, ...] -> [..., s+h, ..., ] with new axis Q appended last: out[p,q]=E[p+s*q]."""
  E=jnp.moveaxis(E,axis,-1); nb=-(-(s+h)//s); need=s*(Q+nb-1)
  if E.shape[-1]<need: E=jnp.pad(E,[(0,0)]*(E.ndim-1)+[(0,need-E.shape[-1])])
  parts=[]
  for b in range(nb):
    m=s if b<nb-1 else s+h-s*(nb-1)
    parts.append(E[...,b*s:b*s+s*Q].reshape(*E.shape[:-1],Q,s)[...,:m])
  R=jnp.concatenate(parts,-1) if nb>1 else parts[0]  # [...,Q,s+h]
  return jnp.moveaxis(R,-1,axis)
def lift3(E,strides,Qs,hs,sub):
  """E [C,z,x,y] -> [C,zp,xp,yp,SUB,LANE]; `sub` lists the axes (of 'zxy') whose Q goes in the sublanes."""
  for ax in range(3): E=lift(E,1+ax,strides[ax],Qs[ax],hs[ax])
  # now [C,zp,xp,yp,Qz,Qx,Qy]
  s=[a for a in range(3) if 'zxy'[a] in sub]; l=[a for a in range(3) if a not in s]
  E=E.transpose(0,1,2,3,*(4+a for a in s),*(4+a for a in l))
  return E.reshape(*E.shape[:4],math.prod(Qs[a] for a in s),math.prod(Qs[a] for a in l))
def unlift3(E,strides,Qs,sub):
  s=[a for a in range(3) if 'zxy'[a] in sub]; l=[a for a in range(3) if a not in s]
  E=E.reshape(*E.shape[:4],*(Qs[a] for a in s+l)); inv=np.argsort(s+l)
  E=E.transpose(0,*(x for a in range(3) for x in (4+int(inv[a]),1+a)))
  return E.reshape(E.shape[0],*(strides[a]*Qs[a] for a in range(3)))
def lag(x,n):
  d=[x-a for a in n]
  return d
def tables(nodes,cmin,cmax,n,arr0,S):
  """Static per-arrival-index tables: thresholds [2S,n], stencil nodes & inverse denominators per relative cell [2S+1][8,n]."""
  a=np.arange(n)+arr0; N=len(nodes); th=[]
  for t in range(-S+1,S+1):
    c=a+t; th.append(np.where(c>cmax,np.inf,np.where(c<=cmin,-np.inf,nodes[np.clip(c,0,N-1)])))
  tb=[]
  for r in range(-S,S+1):
    c=np.clip(a+r,cmin,cmax); nd=[nodes[np.clip(c+m,0,N-1)] for m in(-1,0,1,2)]
    bd=(c-1<0)|(c+2>N-1)  # only for the vertical: linear cells
    with np.errstate(all='ignore'): inv=[1/np.prod([nd[i]-nd[j] for j in range(4) if j!=i],0) for i in range(4)]
    inv=[np.where(bd,0,v) for v in inv]
    tb.append(np.stack(nd+inv+[bd*1.,1/(nd[2]-nd[1])]))
  return np.stack(th),np.stack(tb) # [2S,n],[2S+1,10,n]
def axis_weights(x,th,tb,S,order):
  """th: list of arrays broadcastable to x; tb: [2S+1][10] arrays. Returns {offset: weight}."""
  ge=[(x>=t) for t in th]                                 # ge[i]: rel>= -S+1+i
  one=lambda r: (~ge[0] if r==-S else ge[-1] if r==S else ge[r+S-1]&~ge[r+S])
  sel=[one(r) for r in range(-S,S+1)]
  def pick(m):
    v=tb[-1][m]
    for r in range(S-1,-S-1,-1): v=jnp.where(ge[r+S],v,tb[r+S][m])  # nested thresholds
    return v
  if order=='linear':
    f=(x-pick(1))*pick(9); w=[1-f,f]; o0=0
  else:
    d=[x-pick(m) for m in range(4)]; i=[pick(4+m) for m in range(4)]; f=d[1]*pick(9); bd=pick(8)
    w=[d[1]*d[2]*d[3]*i[0],d[0]*d[2]*d[3]*i[1]+bd*(1-f),d[0]*d[1]*d[3]*i[2]+bd*f,d[0]*d[1]*d[2]*i[3]]; o0=-1
  return window(sel,w,o0,S)
def window(sel,w,o0,S):
  out={}
  for off in range(-S+o0,S+len(w)+o0):
    t=[jnp.where(sel[off-o0-p+S],w[p],0.) for p in range(len(w)) if -S<=off-o0-p<=S]
    out[off]=functools.reduce(jnp.add,t)
  return out
def lon_weights(u,S,order):
  u=jnp.clip(u,-S,np.nextafter(np.float32(S+1),np.float32(0))); cell=jnp.floor(u); a=u-cell
  sel=[cell==r for r in range(-S,S+1)]
  if order=='linear': return window(sel,[1-a,a],0,S)
  am,a1,a2=a+1,a-1,a-2
  return window(sel,[-a*a1*a2/6,am*a1*a2/2,-am*a*a2/2,am*a*a1/6],-1,S)
def interp(F,grid,lon,sin_lat,sigma,nodes,S=(2,4,2),Qs=(1,8,128),sub='x',scan='z',block=1,order='cubic',vorder='cubic',nest='zyx',bar='fw'):
  Sz,Sx,Sy=S; C,L,nx,ny=F.shape; HW=li.HALO_WIDTH
  oz,oy=(1,2) if vorder=='cubic' else (0,1),(1,2) if order=='cubic' else (0,1)
  lo=(Sz+oz[0],Sx+oy[0],Sy+oy[0]); hi=(Sz+oz[1],Sx+oy[1],Sy+oy[1]); h=tuple(a+b for a,b in zip(lo,hi))
  st=tuple(-(-n//q) for n,q in zip((L,nx,ny),Qs))
  E=li.extend_with_pole_halo(F,grid)
  E=jnp.pad(E,[(0,0),(lo[0],hi[0]),(0,0),(max(0,lo[2]-HW),max(0,hi[2]-HW))])
  if lo[2]<HW: E=E[...,HW-lo[2]:]
  E=jnp.concatenate([E[:,:,-lo[1]:],E,E[:,:,:hi[1]]],2)
  FL=lift3(E,st,Qs,h,sub)
  padq=lambda q: jnp.pad(q,[(0,s*Q-n) for s,Q,n in zip(st,Qs,(L,nx,ny))],mode='edge') if any(s*Q!=n for s,Q,n in zip(st,Qs,(L,nx,ny))) else q
  lq=lambda q: lift3(padq(q)[None],st,Qs,(0,0,0),sub)[0]
  # per-axis static tables in the lifted layout (broadcast shapes)
  def lax_axis(t,ax):
    n=(L,nx,ny)[ax]; shp=[1,1,1]; shp[ax]=n; t=jnp.asarray(t,f32).reshape(shp)
    full=[1 if a!=ax else n for a in range(3)]
    b=jnp.broadcast_to(t,tuple(n if a==ax else Qs[a] for a in range(3)))
    pad=[(0,st[a]*Qs[a]-n) if a==ax else (0,0) for a in range(3)]
    b=jnp.pad(b,pad,mode='edge'); return lift3(b[None],tuple(st[a] if a==ax else 1 for a in range(3)),Qs,(0,0,0),sub)[0]
  phi=li.latitude_halo_axis(grid).astype(np.float32).astype(np.float64); c0,c1=(1,phi.size-3) if order=='cubic' else (0,phi.size-2)
  thy,tby=tables(phi,c0,c1,ny,HW,Sy); nz=np.asarray(nodes,np.float32).astype(np.float64); thz,tbz=tables(nz,0,L-2,L,0,Sz)
  thy,thz=[[lax_axis(t,a) for t in th] for th,a in((thy,2),(thz,0))]; tby,tbz=[[[lax_axis(t,a) for t in r] for r in tb] for tb,a in((tby,2),(tbz,0))]
  loy,hiy=[lax_axis(b,2) for b in li.lat_clamp_bounds(grid,Sy,order,f32)]
  loz,hiz=[jnp.asarray(b) for b in li.level_clamp_bounds(jnp.asarray(nz,f32),L,Sz,f32)]; loz,hiz=lax_axis(loz,0),lax_axis(hiz,0)
  ii=lax_axis(np.arange(nx),1)
  Q=(lq(lon),lq(sin_lat),lq(sigma)); Y=(thy,tby,loy,hiy); Z=(thz,tbz,loz,hiz)
  ax='zxy'.index(scan); nb=st[ax]//block; assert nb*block==st[ax]
  blk=lambda t,b: jax.tree_util.tree_map(lambda v: lax.dynamic_slice_in_dim(v,b*block,block,ax) if v.shape[ax]!=1 else v,t)
  inv=nx/(2*np.pi); lon0=float(grid.nodal_axes[0][0])
  def body(_,b):
    (lo_,sl_,sg),(thy,tby,loy,hiy),(thz,tbz,loz,hiz),i_=blk((Q,Y,Z,ii),b)
    u=(lo_-lon0)*inv-i_; u=u-nx*jnp.floor(u/nx+.5); wx=lon_weights(u,Sx,order)
    sl_=jnp.clip(sl_,-1,1); ph=jnp.arctan2(sl_,jnp.sqrt(jnp.maximum(1-sl_*sl_,1e-12))); ph=jnp.clip(ph,loy,hiy)
    wy=axis_weights(ph,thy,tby,Sy,order); wz=axis_weights(jnp.clip(sg,loz,hiz),thz,tbz,Sz,vorder)
    W=dict(z=wz,y=wy,x=wx); size=[st[0],st[1],st[2]]; size[ax]=block
    FW=lax.dynamic_slice_in_dim(FL,b*block,block+h[ax],1+ax)
    if 'f' in bar: FW=lax.optimization_barrier(FW)
    if 'w' in bar: W=lax.optimization_barrier(W)
    def term(o): # o: dict axis->offset
      s0=[o['z']+lo[0],o['x']+lo[1],o['y']+lo[2]]
      return FW[:,s0[0]:s0[0]+size[0],s0[1]:s0[1]+size[1],s0[2]:s0[2]+size[2]]
    def rec(d,o):
      if d==3: return term(o)
      n=nest[d]; acc=None
      for off,w in W[n].items():
        t=w*rec(d+1,{**o,n:off}); acc=t if acc is None else acc+t
      return acc
    return None,rec(0,{})
  _,out=lax.scan(body,None,jnp.arange(nb))
  out=jnp.moveaxis(out,0,1+ax)            # [C,...,nb,block,...]
  out=out.reshape(C,*st,*out.shape[-2:])
  return unlift3(out,st,Qs,sub)[:,:L,:nx,:ny]
