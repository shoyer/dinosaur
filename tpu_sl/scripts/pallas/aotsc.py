"""Does a SparseCore gather of stencil rows compile ahead of time? aotsc.py v6e|7x|v5p"""
import os,sys,time; G=sys.argv[1]
acc,topon,kind,hosts={'v6e':('v6e-1','v6e:1x1','TPU v6 lite','1,1,1'),'7x':('tpu7x-1','tpu7x:1x1x1','TPU7x','1,1,1'),'v5p':('v5p-2','v5p:1x1x1','TPU v5p','1,1,1')}[G]
os.environ.update(TPU_SKIP_MDS_QUERY='1',TPU_WORKER_HOSTNAMES='localhost',TPU_ACCELERATOR_TYPE=acc,TPU_WORKER_ID='0',TPU_CHIPS_PER_HOST_BOUNDS=hosts,TPU_HOST_BOUNDS='1,1,1',JAX_PLATFORMS='cpu')
import jax,jax.numpy as jnp
from jax.experimental import topologies, pallas as pl
from jax.experimental.pallas import tpu as pltpu, tpu_sc as plsc
import jax._src.tpu_info as ti
from unittest import mock
d=None
for name in (topon,):
  for kw in (dict(chips_per_host_bounds=(1,1,1),num_slices=1),dict()):
    try: d=topologies.get_topology_desc(platform='tpu',topology_name=name,**kw).devices[0]; break
    except Exception as e: print('topology',name,kw,'FAILED',str(e)[:300])
if d is None: sys.exit()
print(d,d.device_kind); ti.get_device_kind=lambda: d.device_kind; ti.get_num_device_cores=lambda: 2 if G=='7x' else 1
info=plsc.get_sparse_core_info(); print(info)
sh=jax.sharding.SingleDeviceSharding(d)
# 5 channels x 4 longitudes = 20 floats, padded to 32 (128 bytes); 16 rows per point.
dim,win=int(sys.argv[2]),128; n=win*info.num_cores*info.num_subcores*64
def gather(x,idx):
  mesh=plsc.VectorSubcoreMesh(core_axis_name='core',subcore_axis_name='subcore') if G!='x' else None
  @pl.kernel(out_type=jax.ShapeDtypeStruct((n,dim),x.dtype),mesh=mesh)
  def kernel(x_hbm,i_hbm,o_hbm):
    def body(i,o): pltpu.sync_copy(x_hbm.at[i.at[0]],o)
    pltpu.emit_pipeline(body,grid=(n//win,),in_specs=[pl.BlockSpec((1,win),index_map=lambda i:(0,i))],out_specs=[pl.BlockSpec((win,dim),index_map=lambda i:(i,0))],core_axis_name=('core','subcore'),dimension_semantics=(pltpu.PARALLEL,))(i_hbm,o_hbm)
  return kernel(x,idx.reshape(1,n))

def scatter_add(v,idx,base):
  mesh=plsc.VectorSubcoreMesh(core_axis_name='core',subcore_axis_name='subcore')
  @pl.kernel(out_type=jax.ShapeDtypeStruct(base.shape,base.dtype),mesh=mesh)
  def kernel(v_hbm,i_hbm,o_hbm):
    def body(v,i): pltpu.sync_copy(v,o_hbm.at[i.at[0]],add=True)
    pltpu.emit_pipeline(body,grid=(n//win,),in_specs=[pl.BlockSpec((win,dim),index_map=lambda i:(i,0)),pl.BlockSpec((1,win),index_map=lambda i:(0,i))],out_specs=[],core_axis_name=('core','subcore'),dimension_semantics=(pltpu.PARALLEL,))(v_hbm,i_hbm)
  return kernel(v,idx.reshape(1,n))
with mock.patch.object(jax,'default_backend',return_value='tpu'):
  S=lambda sh_,dt: jax.ShapeDtypeStruct(sh_,dt,sharding=sh)
  try: jax.jit(scatter_add).lower(S((n,dim),jnp.float32),S((n,),jnp.int32),S((2**20,dim),jnp.float32)).compile(); print(G,'scatter-add compiles')
  except Exception as e: print(G,'scatter-add FAILED',type(e).__name__,str(e)[:700])
t=time.time()
with mock.patch.object(jax,'default_backend',return_value='tpu'):
  try:
    c=jax.jit(gather).lower(jax.ShapeDtypeStruct((2**20,dim),jnp.float32,sharding=sh),jax.ShapeDtypeStruct((n,),jnp.int32,sharding=sh)).compile(); print(G,'SparseCore gather compiles',round(time.time()-t,1),'s; kernel in HLO:', 'custom-call' in c.as_text())
  except Exception as e: print(G,'FAILED',type(e).__name__,str(e)[:1200])
