"""Cost of the in-kernel stencils per register, by how loop bounds are obtained. bkred.py [aot]"""
import sys,time,json; AOT='aot' in sys.argv
if AOT: sys.path.insert(0,'$OPT/pallas'); import aot
import jax,numpy as np,jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from dinosaur import lagrange_interpolation as li, semi_lagrangian_pallas as sp, spherical_harmonic as sh
R,V,REP=128,32,16; g=sh.Grid.TL127(); S=2; N=5
table=np.asarray(sp._latitude_table(g,'cubic',np.arange(R,dtype=np.int32),S,jnp.float32))[:,None]
K=table.shape[-1]; lat=np.asarray(g.latitudes); r=np.random.default_rng(0)
base=np.interp(np.clip(np.arange(R)[:,None,None]+r.uniform(-1.2,1.2,(R,V,1))+r.uniform(-.4,.4,(R,V,1024)),2,R-3),np.arange(R),lat).reshape(R,V*8,128).astype(np.float32)
dx=(r.uniform(-1.2,1.2,(R,V,1))+r.uniform(-.4,.4,(R,V,1024))).reshape(R,V*8,128).astype(np.float32)
sl=lambda n: pl.ds(n*8,8)
def stencils(q,tab,v):
  x,y=q[0][sl(v),:],q[1][sl(v),:]; c=jnp.floor(jnp.clip(x,-8,8)); w1=li.uniform_lagrange_weights(x-c,'cubic')
  cell,w2=li.windowed_latitude_stencil(y,sp._unpack_window([tab[0,n] for n in range(K)],sp._num_constants('cubic')),'cubic')
  # The third (vertical) axis is imitated by the latitude one, shifted.
  cell3,w3=li.windowed_latitude_stencil(y+x*1e-3,sp._unpack_window([tab[0,n] for n in range(K)],sp._num_constants('cubic')),'cubic')
  return [(c.astype(jnp.int32)-1,w1),(cell-1,w2),(cell3-1,w3)]
def put(ref,start,ws,first,count):
  def body(t,_):
    ref[sl(t),:]=sum(jnp.where(start-first+n==t,w,0.) for n,w in enumerate(ws)); return _
  lax.fori_loop(0,count,body,0)
def use(o,v,s,counts):  # Reads the weights back in loops, as the interpolation does.
  def total(ref,count): return lax.fori_loop(0,count,lambda t,a: a+ref[sl(t),:],jnp.zeros((8,128),jnp.float32))
  o[sl(v),:]=sum(total(ref,c) for ref,c in zip(s,counts))
def make(kind):
  def k(q0,q1,tab,bnd,o,s0,s1,s2,stash,red):
    q,s=(q0,q1),(s0,s1,s2)
    if kind=='load':
      for v in range(V): o[sl(v),:]=q0[sl(v),:]+q1[sl(v),:]
      return
    if kind=='batched':
      for v in range(V):
        for a,(start,ws) in enumerate(stencils(q,tab,v)):
          stash[sl((v*3+a)*5),:]=start.astype(jnp.float32)
          for n,w in enumerate(ws): stash[sl((v*3+a)*5+n+1),:]=w
          f=start.astype(jnp.float32)
          for b,z in enumerate((f,-f)):
            z=jnp.max(z,axis=0,keepdims=True)           # (1,128)
            red[pl.ds(v*6+a*2+b,1),:]=jnp.broadcast_to(jnp.max(z,axis=1,keepdims=True),(1,128))
      for v in range(V):
        counts=[]
        for a in range(3):
          hi=red[v*6+a*2,0].astype(jnp.int32); lo=-red[v*6+a*2+1,0].astype(jnp.int32); c=hi-lo+4
          start=stash[sl((v*3+a)*5),:].astype(jnp.int32); put(s[a],start,[stash[sl((v*3+a)*5+n+1),:] for n in range(4)],lo,c); counts.append(c)
        use(o,v,s,counts)
      return
    for v in range(V):
      st=stencils(q,tab,v); counts=[]
      for a,(start,ws) in enumerate(st):
        if kind=='static': lo,c=-3,8   # no reductions, fixed loop of 8
        elif kind=='scalar': lo=jnp.min(start); c=jnp.max(start)-lo+4
        elif kind=='xla': lo,c=bnd[0,v*6+a*2],bnd[0,v*6+a*2+1]
        put(s[a],start,ws,lo,c); counts.append(c)
      use(o,v,s,counts)
  return k
def run(kind):
  @jax.jit
  def f(q0,q1,tab,bnd):
    whole=lambda n: pl.BlockSpec((n,128),lambda t,r:(0,0))
    row=lambda n,w: pl.BlockSpec((1,n,w),lambda t,r:(r,0,0))
    return pl.pallas_call(lambda a,b,c,d,o,*s: make(kind)(sq(a),sq(b),sq(c),sq(d),sq(o),*s),grid=(REP,R),out_shape=jax.ShapeDtypeStruct((R,V*8,128),jnp.float32),
      in_specs=[row(V*8,128),row(V*8,128),row(1,K),row(1,V*6)],out_specs=row(V*8,128),scratch_shapes=[pltpu.VMEM((64,128),jnp.float32)]*3+[pltpu.VMEM((V*15*8,128),jnp.float32),pltpu.VMEM((V*6,128),jnp.float32)])(q0,q1,tab,bnd)
  return f
class sq:  # drop the unit leading axis of a ref
  def __init__(s,r): s.r=r
  def __getitem__(s,i): return s.r[(0,)+i]
  def __setitem__(s,i,x): s.r[(0,)+i]=x
# bounds as XLA would give them
@jax.jit
def bounds(q0,q1):
  def one(a,b,t):
    T=lambda i: t[0,i]; w=sp._unpack_window([T(n) for n in range(K)],sp._num_constants('cubic'))
    c=jnp.floor(a).astype(jnp.int32)-1; y=li.windowed_latitude_stencil(b,w,'cubic')[0]-1; z=li.windowed_latitude_stencil(b+a*1e-3,w,'cubic')[0]-1
    f=lambda s: s.reshape(V,-1); out=[]
    for s in map(f,(c,y,z)): out+= [s.min(1),s.max(1)-s.min(1)+4]
    return jnp.stack(out,1).reshape(1,-1)
  return jax.vmap(one)(q0,q1,jnp.asarray(table))
kinds=('load','static','xla','scalar','batched'); args=(jnp.asarray(dx),jnp.asarray(base),jnp.asarray(table))
if AOT:
  b=np.zeros((R,1,V*6),np.int32)
  for k in kinds:
    try: aot.compile(run(k),*args,b); print(k,'compiles',flush=True)
    except Exception as e: print(k,'FAILED',type(e).__name__,str(e)[:900],flush=True)
  sys.exit()
b=jax.block_until_ready(bounds(*args[:2])); print('mean loop counts',np.asarray(b).reshape(-1,3,2)[...,1].mean(0)); ref=None
for k in kinds:
  f=run(k); y=jax.block_until_ready(f(*args,b)); t=[]
  for i in range(12):
    a=(args[0]+1e-4*(i%3),)+args[1:]; jax.block_until_ready(a); t0=time.perf_counter(); jax.block_until_ready(f(*a,b)); t.append(time.perf_counter()-t0)
  if k=='static': ref=y
  us=np.array(t)/REP/(R*V)*1e9
  print(json.dumps(dict(kind=k,ns_per_register=round(float(np.median(us)),1),spread=[round(float(us.min()),1),round(float(us.max()),1)],ms_per_kernel=round(float(np.median(t))/REP*1e3,3),err=None if ref is None else float(jnp.abs(y-ref).max()))),flush=True)
