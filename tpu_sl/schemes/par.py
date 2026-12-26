"""Compiles one sharded step for real v5e topologies. par.py GRID KIND Z,X,Y [grad]; env TREE. Prints XLA's estimated ms per chip (without Pallas kernels), kernel calls and bytes received by collectives."""
import os,sys,time,re,collections,dataclasses,functools
S='/tmp/claude-0/s/072548317195/scratchpad'; GN,kind,mz=sys.argv[1:4]; grad=len(sys.argv)>4; m=tuple(map(int,mz.split(','))); n=m[0]*m[1]*m[2]; top,cb={1:('v5e:1x1',(1,1,1)),4:('v5e:2x2',(2,2,1)),8:('v5e:2x4',(2,4,1))}[n]
os.environ.update(TPU_SKIP_MDS_QUERY='1',TPU_WORKER_HOSTNAMES='localhost',TPU_WORKER_ID='0',TPU_CHIPS_PER_HOST_BOUNDS=','.join(map(str,cb)),TPU_HOST_BOUNDS='1,1,1',JAX_PLATFORMS='cpu',TPU_ACCELERATOR_TYPE=f'v5e-{n}')
import jax,jax.numpy as jnp,numpy as np; from jax.experimental import topologies; from unittest import mock
D=topologies.get_topology_desc(platform='tpu',topology_name=top,chips_per_host_bounds=cb,num_slices=1).devices
sys.path[:0]=[S+'/par',os.environ['TREE'],S+'/vert',S+'/opt']; from common import *; import hlocost
from dinosaur import semi_lagrangian_pallas as sp, lagrange_interpolation as li
sp._SCRATCH_BYTES=next(v for k,v in sp._SCRATCH_BYTES_BY_DEVICE.items() if 'v5' in k.lower()); IMP=sh.FastSphericalHarmonics
if os.environ.get('TR'): IMP=functools.partial(sh.FastSphericalHarmonics,transpose_levels=True)
K=32; mesh=jax.sharding.Mesh(np.array(D).reshape(m),('z','x','y')); H=getattr(sh.Grid,GN)()
g=dataclasses.replace(H,spmd_mesh=mesh if n>1 else None,spherical_harmonics_impl=functools.partial(IMP,nodal_shape_multiple=1 if GN[0]=='T' else 8) if n>1 else sh.FastSphericalHarmonics); c=cs.CoordinateSystem(g,hc.HybridCoordinates.ecmwf137_interpolated(K,p_top=10.),spmd_mesh=g.spmd_mesh)
T=np.full(K,280.)*float(specs.nondimensionalize(1*scales.units.degK)); oro=np.zeros(g.modal_shape,np.float32); dt=mn(30.) if kind!='eul' else mn(6.); hard=ti.exponential_step_filter(g,dt,mn(1.33333),10,.4); P=jax.sharding.PartitionSpec
def ab(x): 
  sp_=P('z' if x.shape[0]%m[0]==0 and x.shape[0]>1 else None,'x','y') if x.ndim==3 else P(); return jax.ShapeDtypeStruct(x.shape,x.dtype,sharding=jax.sharding.NamedSharding(mesh,sp_) if n>1 else jax.sharding.SingleDeviceSharding(D[0]))
z=lambda k:jax.ShapeDtypeStruct((k,)+g.modal_shape,jnp.float32); s=pe.State(z(K),z(K),z(K),z(1),tracers={k:z(K) for k in('q','cl','ci')})
if kind=='eul': step=ti.step_with_filters(ti.imex_rk_sil3(pe.PrimitiveEquationsHybrid(T,oro,c,specs),dt),[hard])
else:
  eq=pe.SemiLagrangianPrimitiveEquationsHybrid(T,oro,c,specs,max_lat_shift=3,max_vertical_shift=6,vertical_interpolation_order='cubic',monotone_tracers=True,interpolation_method='pallas')
  step=ti.step_with_filters(ti.semi_lagrangian_settls(eq,dt),[ti.settls_step_filter(hard)]) if kind=='settls' else ti.step_with_filters(ti.semi_lagrangian_crank_nicolson_rk2(eq,dt),[hard])
F=step
if grad:
  def F(a): y,v=jax.vjp(step,a); return v(y)[0]
t=time.time(); am=mesh.abstract_mesh
with jax.sharding.use_abstract_mesh(am), mock.patch.object(li,'targets_tpu',lambda grid:True), mock.patch.object(jax,'default_backend',return_value='tpu'):
  if kind=='settls': s=jax.eval_shape(ti.semi_lagrangian_settls_init(eq,dt),s)
  a=jax.tree.map(ab,s); f=jax.jit(F).lower(a).compile()
p=('T_' if os.environ.get('TR') else '')+f'{GN}_{kind}_{mz}{"_g" if grad else ""}.txt'; x=f.as_text(); open(p,'w').write(x); cyc=sum(q[0] for q in hlocost.summary(p)); B=collections.Counter(); C=collections.Counter(); sz=dict(f32=4,s32=4,bf16=2,pred=1,u32=4)
for l in x.splitlines():
  q=re.search(r'= (.*?) (all-gather|all-to-all|all-reduce|collective-permute|reduce-scatter)(-start)?\(',l)
  if q:
    b=0
    for ty,dims in re.findall(r'(f32|s32|bf16|pred|u32)\[([\d,]*)\]',q.group(1)): b+=sz[ty]*int(np.prod([int(i) for i in dims.split(',') if i] or [1]))
    B[q.group(2)]+=b/(2 if q.group(3) and q.group(1).startswith('(') else 1); C[q.group(2)]+=1
print(json.dumps(dict(grid=GN,kind=kind,mesh=m,tr=bool(os.environ.get('TR')),grad=grad,est_ms=round(cyc/1.5e6,2),kernels=x.count('custom_call_target="tpu_custom_call"'),MiB={k:round(v/2**20,2) for k,v in B.items()},n=dict(C),temp_mib=f.memory_analysis().temp_size_in_bytes>>20,sec=round(time.time()-t))),flush=True)
