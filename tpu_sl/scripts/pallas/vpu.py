"""Peak vector rates in Pallas on this chip: ns per register op. vpu.py [aot]"""
import sys,time,json; AOT='aot' in sys.argv
if AOT: sys.path.insert(0,'$OPT/pallas'); import aot
import jax,jax.numpy as jnp,numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
G,IT=8,20000; sl=lambda n: pl.ds(n*8,8)
# each kernel: (ops per iteration of (load, mul, add, roll)), body
def k_muladd(w):  # w independent chains of x=x*a+b, in registers only
  def f(x,o):
    a=x[sl(0),:]; b=x[sl(1),:]
    def body(i,c): return tuple(y*a+b for y in c)
    r=lax.fori_loop(0,IT,body,tuple(x[sl(n),:] for n in range(w))); o[...]=sum(r)
  return f,dict(mul=w,add=w)
def k_loads(w):
  def f(x,o):
    def body(i,c): return tuple(jnp.maximum(y,x[sl(((i+n*5)&31)),:]) for n,y in enumerate(c))
    o[...]=sum(lax.fori_loop(0,IT,body,tuple(x[sl(n),:] for n in range(w))))
  return f,dict(load=w,max=w)
def k_inner(ch,cols):  # as the kernel's row loop: per channel, sum of cols weights*loads, times a weight, added to the accumulator
  def f(x,o):
    ws=[x[sl(n),:] for n in range(cols)]
    def body(i,c):
      w=x[sl(i&15),:]; r=[]
      for n,y in enumerate(c):
        t=None
        for q in range(cols):
          z=ws[q]*x[sl(((i*5+n*cols)&127)+q),:]; t=z if t is None else t+z
        r.append(y+w*t)
      return tuple(r)
    o[...]=sum(lax.fori_loop(0,IT,body,tuple(jnp.zeros((8,128)) for _ in range(ch))))
  return f,dict(load=ch*cols+1,mul=ch*(cols+1),add=ch*cols)
def k_rows(ch,cols,rows=5):  # the same in inner loops of `rows` iterations, as in the kernel
  def f(x,o):
    ws=[x[sl(n),:] for n in range(cols)]
    def outer(j,acc):
      def body(i,c):
        w=x[sl(i),:]; r=[]
        for n,y in enumerate(c):
          t=None
          for q in range(cols):
            z=ws[q]*x[sl(((i*5+j+n*cols)&127)+q),:]; t=z if t is None else t+z
          r.append(y+w*t)
        return tuple(r)
      return lax.fori_loop(0,rows,body,acc)
    o[...]=sum(lax.fori_loop(0,IT//rows,outer,tuple(jnp.zeros((8,128)) for _ in range(ch))))
  return f,dict(load=ch*cols+1,mul=ch*(cols+1),add=ch*cols)
def k_roll(w,axis):
  def f(x,o):
    def body(i,c): return tuple(pltpu.roll(y,(i+n)&7,axis)+y for n,y in enumerate(c))
    o[...]=sum(lax.fori_loop(0,IT,body,tuple(x[sl(n),:] for n in range(w))))
  return f,dict(roll=w,add=w)
def k_store(w):
  def f(x,o,s):
    def body(i,c):
      for n in range(w): s[sl((i&7)*w+n),:]=c
      return c
    r=lax.fori_loop(0,IT,body,x[sl(0),:]); o[...]=r+s[sl(3),:]
  return f,dict(store=w)
K=dict(muladd4=k_muladd(4),muladd8=k_muladd(8),muladd16=k_muladd(16),loads4=k_loads(4),loads8=k_loads(8),loads16=k_loads(16),inner1x6=k_inner(1,6),inner5x4=k_inner(5,4),inner5x6=k_inner(5,6),rows5x6=k_rows(5,6),rows1x6=k_rows(1,6),lane_roll4=k_roll(4,1),sub_roll4=k_roll(4,0),store4=k_store(4))
X=jnp.asarray(np.random.default_rng(0).uniform(.1,.5,(136*8,128)),jnp.float32)
for name,(f,ops) in K.items():
  st='store' in ops
  @jax.jit
  def run(x): return pl.pallas_call(f,grid=(G,),out_shape=jax.ShapeDtypeStruct((G*8,128),jnp.float32),in_specs=[pl.BlockSpec(x.shape,lambda i:(0,0))],out_specs=pl.BlockSpec((8,128),lambda i:(i,0)),scratch_shapes=[pltpu.VMEM((8*4*8,128),jnp.float32)] if st else [])(x)
  if AOT:
    try: aot.compile(run,X); print(name,'ok',flush=True)
    except Exception as e: print(name,'FAILED',str(e)[:300],flush=True)
    continue
  jax.block_until_ready(run(X)); T=[]
  for i in range(7): x=jax.block_until_ready(X+1e-3*i); t=time.perf_counter(); jax.block_until_ready(run(x)); T.append(time.perf_counter()-t)
  ns=float(np.median(T))/(G*IT)*1e9; n=sum(ops.values())
  print(json.dumps(dict(name=name,ops=ops,ns_per_iter=round(ns,2),alu_ops_per_ns=round(sum(v for k,v in ops.items() if k in('mul','add','max'))/ns,2),ops_per_ns=round(n/ns,2))),flush=True)
