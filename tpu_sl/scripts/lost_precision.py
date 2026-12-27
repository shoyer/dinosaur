"""drop.py: pure JAX. Which products lose their requested precision when compiled for 4 x v5e? Prints OK or LOST."""
import os; os.environ.update(TPU_SKIP_MDS_QUERY='1',TPU_WORKER_HOSTNAMES='localhost',TPU_WORKER_ID='0',TPU_CHIPS_PER_HOST_BOUNDS='2,2,1',TPU_HOST_BOUNDS='1,1,1',JAX_PLATFORMS='cpu',TPU_ACCELERATOR_TYPE='v5e-4')
import jax,jax.numpy as jnp,numpy as np,re; from jax.experimental import topologies; import libtpu
D=np.array(topologies.get_topology_desc(platform='tpu',topology_name='v5e:2x2',chips_per_host_bounds=(2,2,1),num_slices=1).devices); P=jax.sharding.PartitionSpec; NS=jax.sharding.NamedSharding
A=jax.lax.DotAlgorithmPreset; R=dict(alg_x3=A.BF16_BF16_F32_X3,HIGH=jax.lax.Precision.HIGH,HIGHEST=jax.lax.Precision.HIGHEST,alg_x6=A.BF16_BF16_F32_X6)
print('jax',jax.__version__,'libtpu',libtpu.__version__)
I,M,J=384,256,192; f=np.random.default_rng(0).normal(size=(I,M)).astype(np.float32)
def test(name,fn,shape,n,spec,r):
  if n>1: mesh=jax.sharding.Mesh(D[:4].reshape(4),('z',)); s=NS(mesh,P(*spec))
  else: s=jax.sharding.SingleDeviceSharding(D[0])
  t=jax.jit(fn).lower(jax.ShapeDtypeStruct(shape,jnp.float32,sharding=s)).compile().as_text(); L=[l for l in t.splitlines() if re.search(r' (convolution|dot)\(',l)]
  return ' '.join('OK' if 'operand_precision={high' in l else 'LOST' for l in L) or 'no product'
for nm,r in R.items():
  o={}
  for lev,sp in ((0,()),(1,(None,)),(2,(None,)),(4,('z',)),(8,('z',))):
    z='z' if lev else ''; sh=((lev,) if lev else ())+(M,J); spec=(sp if lev else ())+(None,None)
    for order,fn in dict(const_first=lambda v:jnp.einsum(f'im,{z}mj->{z}ij',f,v,precision=r),const_last=lambda v:jnp.einsum(f'{z}mj,im->{z}ij',v,f,precision=r)).items():
      for n in (1,4): o[f'{order}, levels {lev}, chips {n}']=test('',fn,sh,n,spec,r)
  print(nm,'LOST:',[k for k,v in o.items() if 'LOST' in v] or 'none','| other:',{k:v for k,v in o.items() if v not in('OK','LOST')} or '')
