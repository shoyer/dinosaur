"""Do the kernels lower inside shard_map for several v5e chips? usage: aotmesh.py TOPOLOGY Z X Y GRID L C [full]"""
import sys,time,collections,re,dataclasses,functools; O='$OPT'; sys.path[:0]=[O+'/pallas',O+'/matmul']
import aot,jax,numpy as np,jax.numpy as jnp; from unittest import mock
from jax.experimental import topologies
from dinosaur import spherical_harmonic as sh, semi_lagrangian as sl
T=sys.argv[1]; Z,X,Y=map(int,sys.argv[2:5]); GN=sys.argv[5]; L,C=int(sys.argv[6]),int(sys.argv[7])
topo=topologies.get_topology_desc(platform='tpu',topology_name=T); d=np.array(topo.devices)[:Z*X*Y].reshape(Z,X,Y); print(T,len(topo.devices),'devices',topo.devices[0].device_kind,flush=True)
mesh=jax.sharding.Mesh(d,('z','x','y')); g=dataclasses.replace(getattr(sh.Grid,GN)(),spmd_mesh=mesh,spherical_harmonics_impl=functools.partial(sh.FastSphericalHarmonics,nodal_shape_multiple=1)); print('padding',g.nodal_padding,g.nodal_shape)
P=jax.sharding.PartitionSpec; NS=lambda *s: jax.sharding.NamedSharding(mesh,P(*s)); z=(np.arange(L)+.5)/L; b=np.linspace(0,1,L+1)
f=jax.ShapeDtypeStruct((C,L,*g.nodal_shape),jnp.float32,sharding=NS(None,'z','x','y')); q=jax.ShapeDtypeStruct((L,*g.nodal_shape),jnp.float32,sharding=NS('z','x','y'))
def report(name,fn,*a):
  t=time.time()
  try: c=jax.jit(fn).lower(*a).compile()
  except Exception as e: print(name,'FAILED',type(e).__name__,str(e)[:1500],flush=True); return
  h=c.as_text(); m=c.memory_analysis(); n=collections.Counter(); by=collections.Counter()
  for l in h.splitlines():
    r=re.search(r'= (.*?) (all-gather|collective-permute|all-reduce|all-to-all|all-gather-start|collective-permute-start)\(',l)
    if r:
      k=r[2].replace('-start',''); n[k]+=1; sh_=re.findall(r'(?:f32|s32)\[([\d,]*)\]',r[1])
      by[k]+=max([int(np.prod([int(x) for x in s.split(',') if x])) for s in sh_] or [0])*4
  print(name,'compiled',round(time.time()-t),'s; per chip MiB: args',m.argument_size_in_bytes>>20,'temp',m.temp_size_in_bytes>>20,'| Pallas kernels',h.count('tpu_custom_call'),'|',{k:(n[k],f'{by[k]/2**20:.1f} MiB out') for k in n},flush=True)
with mock.patch.object(jax,'default_backend',return_value='tpu'):
  for method in ('pallas',):
    kw=dict(sigma_nodes=z,order='cubic',vertical_order='cubic',method=method,max_lat_shift=2,max_vertical_shift=2)
    report('vjp '+method,lambda f,a,b_,c,ct: jax.vjp(lambda *x: sl.interpolate_3d(x[0],g,*x[1:],**kw),f,a,b_,c)[1](ct),f,q,q,q,f)
