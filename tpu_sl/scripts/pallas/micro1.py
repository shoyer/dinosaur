"""Microbenchmarks of in-kernel ops on one TPU. Ops per second of register-sized (8,128) f32 operations."""
import sys,time,json,functools,jax,numpy as np,jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
R=512   # rows of source in VMEM
def bodies():
  B={}
  def reg(name,ops):  # ops = vreg ops per body
    def d(f): B[name]=(f,ops); return f
    return d
  def base(i,k): return ((i*5+k*3)%60)*8
  U=8
  @reg('load_add',U)
  def f(x,idx,w,i,acc):
    for k in range(U): acc=acc+x[pl.ds(base(i,k),8),pl.ds(0,128)]
    return acc
  @reg('load_fma',U)
  def f(x,idx,w,i,acc):
    ww=w[:8,:128]
    for k in range(U): acc=acc+ww*x[pl.ds(base(i,k),8),pl.ds(0,128)]
    return acc
  @reg('lane_gather',U)
  def f(x,idx,w,i,acc):
    ii=idx[pl.ds((i%16)*8,8),pl.ds(0,128)]
    for k in range(U): acc=acc+jnp.take_along_axis(x[pl.ds(base(i,k),8),pl.ds(0,128)],ii,axis=1,mode='promise_in_bounds')
    return acc
  @reg('lane_gather_distinct_idx',U)
  def f(x,idx,w,i,acc):
    ii=idx[pl.ds((i%16)*8,8),pl.ds(0,128)]
    for k in range(U): acc=acc+jnp.take_along_axis(x[pl.ds(base(i,k),8),pl.ds(0,128)],(ii+k)&127,axis=1,mode='promise_in_bounds')
    return acc
  @reg('lane_gather_int',U)
  def f(x,idx,w,i,acc):
    ii=idx[pl.ds((i%16)*8,8),pl.ds(0,128)]
    for k in range(U): acc=acc+lax.bitcast_convert_type(jnp.take_along_axis(lax.bitcast_convert_type(x[pl.ds(base(i,k),8),pl.ds(0,128)],jnp.int32),ii,axis=1,mode='promise_in_bounds'),jnp.float32)
    return acc
  @reg('sublane_gather',U)
  def f(x,idx,w,i,acc):
    ii=idx[pl.ds((i%16)*8,8),pl.ds(0,128)]&7
    for k in range(U): acc=acc+jnp.take_along_axis(x[pl.ds(base(i,k),8),pl.ds(0,128)],ii,axis=0,mode='promise_in_bounds')
    return acc
  @reg('fma_static_lane_off',U)
  def f(x,idx,w,i,acc):
    ww=w[:8,:128]
    for k in range(U): acc=acc+ww*x[pl.ds(base(i,k),8),pl.ds(3+k,128)]
    return acc
  @reg('fma_static_sublane_off',U)
  def f(x,idx,w,i,acc):
    ww=w[:8,:128]
    for k in range(U): acc=acc+ww*x[pl.ds(base(i,k),16),pl.ds(0,128)][k%7+1:k%7+9]
    return acc
  @reg('fma_static_both_off',U)
  def f(x,idx,w,i,acc):
    ww=w[:8,:128]
    for k in range(U): acc=acc+ww*x[pl.ds(base(i,k),16),pl.ds(3+k,128)][k%7+1:k%7+9]
    return acc
  @reg('roll_lane_dyn',U)
  def f(x,idx,w,i,acc):
    for k in range(U): acc=acc+pltpu.roll(x[pl.ds(base(i,k),8),pl.ds(0,128)],(i+k)&127,1)
    return acc
  @reg('roll_lane_static',U)
  def f(x,idx,w,i,acc):
    for k in range(U): acc=acc+pltpu.roll(x[pl.ds(base(i,k),8),pl.ds(0,128)],k+1,1)
    return acc
  @reg('roll_sublane_dyn',U)
  def f(x,idx,w,i,acc):
    for k in range(U): acc=acc+pltpu.roll(x[pl.ds(base(i,k),8),pl.ds(0,128)],(i+k)&7,0)
    return acc
  @reg('cond_skip',U)
  def f(x,idx,w,i,acc):
    for k in range(U): acc=lax.cond((i&15)==k,lambda acc:acc+x[pl.ds(base(i,k),8),pl.ds(0,128)],lambda acc:acc,acc)
    return acc
  @reg('sum_sublane',U)
  def f(x,idx,w,i,acc):
    for k in range(U): acc=acc+jnp.sum(x[pl.ds(base(i,k),8),pl.ds(0,128)],axis=0,keepdims=True)
    return acc
  @reg('store',U)
  def f(x,idx,w,i,acc):
    for k in range(U): x[pl.ds(base(i,k),8),pl.ds(0,128)]=acc
    return acc
  @reg('cmp_select_add',U)
  def f(x,idx,w,i,acc):
    ii=idx[pl.ds((i%16)*8,8),pl.ds(0,128)]; ww=w[:8,:128]
    for k in range(U): acc=acc+jnp.where(ii==i+k,ww,0.)
    return acc
  @reg('alu_only_fma',U*4)
  def f(x,idx,w,i,acc):
    ww=w[:8,:128]; v=[acc,ww,ww*2,ww*3]
    for k in range(U): v=[q*ww+acc for q in v]
    return v[0]+v[1]+v[2]+v[3]
  return B
def make(body,N,prec=None):
  def kern(x,idx,w,o):
    def b(i,acc): return body(x,idx,w,i,acc)
    o[...]=lax.fori_loop(0,N,b,jnp.zeros((8,128),jnp.float32))
  return lambda x,idx,w: pl.pallas_call(kern,out_shape=jax.ShapeDtypeStruct((8,128),jnp.float32))(x,idx,w)
def args():
  r=np.random.default_rng(0)
  return [jnp.asarray(r.normal(size=(R,256)),jnp.float32),jnp.asarray(r.integers(0,128,size=(128,128)),jnp.int32),jnp.asarray(r.normal(size=(8,128))*1e-3,jnp.float32)]
# matmuls
def mm(prec,m,k,n,N):
  def kern(a,b,o):
    def bd(i,acc):
      return acc+lax.dot_general(a[pl.ds((i%2)*8,m),pl.ds(0,k)],b[pl.ds(0,k),pl.ds(0,n)],(((1,),(0,)),((),())),precision=prec,preferred_element_type=jnp.float32)
    o[...]=lax.fori_loop(0,N,bd,jnp.zeros((m,n),jnp.float32))
  return lambda a,b: pl.pallas_call(kern,out_shape=jax.ShapeDtypeStruct((m,n),jnp.float32))(a,b)
def t(f,a,n=7):
  f=jax.jit(f); jax.device_get(f(*a)); T=[]
  for _ in range(n): s=time.perf_counter(); jax.device_get(f(*a)); T.append(time.perf_counter()-s)
  return np.median(T),min(T),max(T)
def main():
  a=args(); N=1<<17
  z=t(lambda x: x[:8,:128]+1,a[:1]); print('overhead ms',z[0]*1e3)
  for name,(f,ops) in bodies().items():
    try: m,lo,hi=t(make(f,N),a); m1,_,_=t(make(f,N//2),a); s=(m-m1)*2; print(json.dumps(dict(op=name,ms=round(m*1e3,3),spread=[round(lo*1e3,3),round(hi*1e3,3)],Gvreg_per_s=round(N*ops/s/1e9,3),ns_per=round(s/N/ops*1e9,3))),flush=True)
    except Exception as e: print(name,'FAILED',str(e)[:600],flush=True)
  r=np.random.default_rng(0)
  for m,k,n in ((64,256,256),(128,128,128),(8,128,128),(256,256,256),(512,256,256)):
    for prec in (lax.Precision.DEFAULT,lax.Precision.HIGHEST):
      A=[jnp.asarray(r.normal(size=(m+8,k))*1e-3,jnp.float32),jnp.asarray(r.normal(size=(k,n)),jnp.float32)]; N=1<<13
      try: x=t(mm(prec,m,k,n,N),A)[0]; y=t(mm(prec,m,k,n,N//2),A)[0]; s=(x-y)*2; print(json.dumps(dict(op='dot',shape=[m,k,n],prec=str(prec),TFLOPs=round(2*m*k*n*N/s/1e12,2),us=round(s/N*1e6,3))),flush=True)
      except Exception as e: print('dot',m,k,n,'FAILED',str(e)[:600],flush=True)
if __name__=='__main__': main()
