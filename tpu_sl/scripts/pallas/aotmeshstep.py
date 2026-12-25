"""AOT compile of a full sharded SL step. aotmeshstep.py TOPOLOGY Z X Y GRID K METHOD..."""
import os,sys,time,re,collections,functools,dataclasses; O='$OPT'; sys.path[:0]=[O+'/pallas',O+'/matmul']
os.environ['XLA_FLAGS']=os.environ.get('XLA_FLAGS','')+' --xla_force_host_platform_device_count=8'
import aot,jax,numpy as np,jax.numpy as jnp; from unittest import mock
from jax.experimental import topologies; from common import *
T=sys.argv[1]; Z,X,Y=map(int,sys.argv[2:5]); GN=sys.argv[5]; K=int(sys.argv[6])
def coords(devices):
  mesh=jax.sharding.Mesh(np.array(devices)[:Z*X*Y].reshape(Z,X,Y),('z','x','y'))
  g=dataclasses.replace(getattr(sh.Grid,GN)(),spmd_mesh=mesh,spherical_harmonics_impl=functools.partial(sh.FastSphericalHarmonics,nodal_shape_multiple=1))
  return cs.CoordinateSystem(g,hc.HybridCoordinates.ecmwf137_interpolated(K,p_top=10.),spmd_mesh=mesh)
c=coords(jax.devices()); st,aux=pes.steady_state_jw(c,specs); s=f32(st()); s=s.replace(tracers={'q':jnp.zeros_like(s.vorticity)})
oro=np.asarray(pe.truncated_modal_orography(aux[xu.OROGRAPHY],c)); aux=jax.tree.map(np.asarray,aux); print('cpu setup done',flush=True)
t=coords(topologies.get_topology_desc(platform='tpu',topology_name=T).devices); mesh=t.horizontal.spmd_mesh; P=jax.sharding.PartitionSpec
def spec(x):
  if x.ndim<3: return P()
  return P('z' if x.shape[0]%Z==0 and x.shape[0]>1 else None,'x','y')
a=jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape,x.dtype,sharding=jax.sharding.NamedSharding(mesh,spec(x))),s)
for m in sys.argv[7:]:
  with mock.patch.object(jax,'default_backend',return_value='tpu'):
    t0=time.time(); step=lambda s: make_step(t,aux,oro,'sl',interpolation_method=m,max_lat_shift=2,max_vertical_shift=2,vertical_interpolation_order='cubic')[0](s)
    try: f=jax.jit(step).lower(a).compile()
    except Exception as e: print(m,'FAILED',type(e).__name__,str(e)[:1500],flush=True); continue
  h=f.as_text(); n=collections.Counter(re.findall(r' (all-gather|collective-permute|all-reduce|all-to-all|reduce-scatter)(?:-start)?\(',h)); mm=f.memory_analysis()
  print(m,T,(Z,X,Y),'compiled',round(time.time()-t0),'s; args MiB',mm.argument_size_in_bytes>>20,'temp MiB',mm.temp_size_in_bytes>>20,dict(n),'kernels',len(re.findall(r'custom_call_target="tpu_custom_call"',h)),flush=True)
