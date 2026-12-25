import os
os.environ.update(TPU_SKIP_MDS_QUERY='1',TPU_WORKER_HOSTNAMES='localhost',TPU_ACCELERATOR_TYPE='v5litepod-1',TPU_WORKER_ID='0',TPU_CHIPS_PER_HOST_BOUNDS='1,1,1',TPU_HOST_BOUNDS='1,1,1',JAX_PLATFORMS='cpu')
import jax, jax.numpy as jnp, functools, time
from jax.experimental import topologies
from jax.experimental import pallas as pl
t0=time.time()
topo=topologies.get_topology_desc(platform='tpu',topology_name='v5e:1x1',chips_per_host_bounds=(1,1,1),num_slices=1) if 1 else None
dev=topo.devices[0]; print(dev, dev.device_kind, time.time()-t0)
sh=jax.sharding.SingleDeviceSharding(dev)
def compile(f,*args):
  a=[jax.ShapeDtypeStruct(x.shape,x.dtype,sharding=sh) for x in args]
  return jax.jit(f).lower(*a).compile()
import jax._src.tpu_info as _ti
_ti.get_device_kind=lambda: 'TPU v5 lite'; _ti.get_num_device_cores=lambda: 1
if __name__=='__main__':
  def k(x,i,o): o[...]=jnp.take_along_axis(x[...],i[...],axis=1,mode='promise_in_bounds')
  for dt in (jnp.float32,jnp.int32):
    try:
      c=compile(lambda x,i: pl.pallas_call(k,out_shape=jax.ShapeDtypeStruct((8,128),dt))(x,i), jnp.zeros((8,128),dt),jnp.zeros((8,128),jnp.int32)); print(dt,'ok',time.time()-t0); 
    except Exception as e: print(dt,type(e),str(e)[:1500])
