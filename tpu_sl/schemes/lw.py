"""Layer-wise semi-Lagrangian transport: V(dt/2) H(dt) V(dt/2). V: 1-D interpolation or conservative remap in columns; H: 2-D interpolation in layers."""
import functools, dataclasses, os
import jax, jax.numpy as jnp, numpy as np
from dinosaur import semi_lagrangian as sl

def _shift(x,d,axis):  # x[k+d], edge values outside
  if d==0: return x
  n=x.shape[axis]; a=abs(d); 
  if a>=n: a=n-1
  first=jax.lax.slice_in_dim(x,0,1,axis=axis); last=jax.lax.slice_in_dim(x,n-1,n,axis=axis); rep=lambda e:jnp.broadcast_to(e,x.shape[:axis]+(a,)+x.shape[axis+1:])
  return jnp.concatenate([jax.lax.slice_in_dim(x,a,n,axis=axis),rep(last)] if d>0 else [rep(first),jax.lax.slice_in_dim(x,0,n-a,axis=axis)],axis)

class Vertical:
  """Interpolates between `nodes` at points near the nodes `targets` (index k near node k+base). Piecewise Lagrange polynomials: 'linear','cubic' (linear in the end cells), 'cubic2' (quadratic there)."""
  def __init__(self,nodes,order='cubic',window=4):
    self.x=np.asarray(nodes,np.float64); self.n=len(self.x); self.W=window; self.order=order; n=self.n
    self.st=np.zeros((n-1,4),int); self.inv=np.zeros((n-1,4)); self.use=np.zeros((n-1,4,4),bool)
    for c in range(n-1):
      idx=[c+m for m in (-1,0,1,2)]
      if order=='linear': act=[1,2]
      elif order=='cubic': act=[0,1,2,3] if 0<c<n-2 else [1,2]
      else: act=[m for m in range(4) if 0<=idx[m]<n]
      for m in act:
        self.use[c,m]=[q in act and q!=m for q in range(4)]; self.inv[c,m]=1/np.prod([self.x[idx[m]]-self.x[idx[q]] for q in act if q!=m])
      self.st[c]=np.clip(idx,0,n-1)
  def weights(self,delta,targets=None):
    """delta [K,...]: displacements from `targets` (default: the nodes), so point k is targets[k]+delta[k]; returns {d: weight of node k+d} and hits {d: point in cell k+d}."""
    t=self.x if targets is None else np.asarray(targets,np.float64); K=len(t); ex=(slice(None),)+(None,)*(delta.ndim-1); k=np.arange(K); lo,hi=-self.W-1,self.W; x=self.x; f=lambda a:jnp.asarray(np.asarray(a),delta.dtype)[ex]
    # limits: the end nodes and the window
    first=np.clip(k+lo,0,self.n-2); last=np.clip(k+hi,0,self.n-2); delta=jnp.clip(delta,f(x[first]-t),f(x[last+1]-t)); hits={}
    for d in range(lo,hi+1):
      c=k+d; ok=(c>=0)&(c<=self.n-2)
      if not ok.any(): continue
      cc=np.clip(c,0,self.n-2); h=jnp.asarray(ok)[ex]&((delta>=f(x[cc]-t))|jnp.asarray(c==first)[ex])&((delta<f(x[cc+1]-t))|jnp.asarray(c==last)[ex]); hits[d]=h
    cell=lambda d:np.clip(k+d,0,self.n-2)
    sel=lambda table:functools.reduce(jnp.add,[jnp.where(h,f(table(cell(d))),0.) for d,h in hits.items()])
    dist=[delta+sel(lambda c,m=m:t-x[self.st[c,m]]) for m in range(4)]; w=[]
    for m in range(4):
      v=sel(lambda c:self.inv[c,m])
      for q in range(4):
        if q!=m:
          u=self.use[:,m,q]
          if u.all(): v=v*dist[q]
          elif u.any(): v=v*jnp.where(sel(lambda c:u[c]*1.)>0.5,dist[q],1.)
      w.append(v)
    out={}
    for d,h in hits.items():
      for m in range(4):
        if self.order=='linear' and m in (0,3): continue
        out[d+m-1]=out.get(d+m-1,0.)+jnp.where(h,w[m],0.)
    return out,hits
  def apply(self,y,wh,limit=False):
    """y [...,n,X,Y] -> [...,K,X,Y]"""
    w,hits=wh; axis=y.ndim-3; K=next(iter(hits.values())).shape[0]; at=lambda d:jax.lax.slice_in_dim(_shift(y,d,axis),0,K,axis=axis)
    y0=at(0); out=y0+functools.reduce(jnp.add,[v*(at(d)-y0) for d,v in sorted(w.items()) if d!=0])  # exact for constants, small error for small displacements
    if limit:
      a=functools.reduce(jnp.add,[jnp.where(h,at(d),0.) for d,h in hits.items()]); b=functools.reduce(jnp.add,[jnp.where(h,at(d+1),0.) for d,h in hits.items()])
      out=jnp.clip(out,jnp.minimum(a,b),jnp.maximum(a,b))
    return out

class Column:
  """Half step in the vertical: field at sigma_k <- field at sigma_k - tau*sigma_dot."""
  def __init__(self,centers,boundaries,kind='cubic',window=4):
    self.c=np.asarray(centers,np.float64); self.b=np.asarray(boundaries,np.float64); self.kind=kind; self.W=window; self.lin=Vertical(self.b,'linear',window)
    self.v=Vertical(self.b,'cubic2',window) if kind in('remap','ppm') else Vertical(self.c,kind,window)
  def displacement(self,sigma_dot,tau):
    """sigma_dot [L+1,X,Y] at boundaries. Midpoint rule with one iteration; displacement of centers, or of boundaries for 'remap'."""
    ex=(slice(None),)+(None,)*(sigma_dot.ndim-1); f=lambda a:jnp.asarray(a,sigma_dot.dtype)[ex]; x=self.b if self.kind=='remap' else self.c
    if self.kind=='remap': sd=sigma_dot
    else: t=(self.c-self.b[:-1])/(self.b[1:]-self.b[:-1]); sd=(1-f(t))*sigma_dot[:-1]+f(t)*sigma_dot[1:]
    d=-tau*self.lin.apply(sigma_dot,self.lin.weights(-tau/2*sd,x)); return jnp.clip(d,f(x[0]-x),f(x[-1]-x))
  def solve(self,sigma_dot,tau): d=self.displacement(sigma_dot,tau); return self.v.weights(d),d
  def apply(self,y,solved,limit=False):
    wh,delta=solved; axis=y.ndim-3
    if self.kind!='remap': return self.v.apply(y,wh,limit=limit)
    db=jnp.asarray(np.diff(self.b),y.dtype)[:,None,None]
    # reference value removed from the cumulative sum: less rounding
    S=jnp.concatenate([jnp.zeros_like(jax.lax.slice_in_dim(y,0,1,axis=axis)),jnp.cumsum(y*db,axis)],axis); Sd=self.v.apply(S,wh)
    out=jnp.diff(Sd,axis=axis)/(db+jnp.diff(delta,axis=0))
    if limit: # bound by the layers a displaced layer overlaps (reach of one layer to either side of the bracketing pair)
      w,hits=wh; at=lambda d:_shift(y,d,axis); K=y.shape[axis]; lo=jnp.full_like(y,jnp.inf); hi=-lo
      for d,h in hits.items():
        # layer d touched by [dep_k,dep_k+1]: top boundary cell <= d+k <= bottom boundary cell
        cu=functools.reduce(jnp.logical_or,[hh[:-1] for e,hh in hits.items() if e<=d]); cl=functools.reduce(jnp.logical_or,[hh[1:] for e,hh in hits.items() if e+1>=d]); t=cu&cl; lo=jnp.where(t,jnp.minimum(lo,at(d)),lo); hi=jnp.where(t,jnp.maximum(hi,at(d)),hi)
      out=jnp.clip(out,lo,hi)
    return out
