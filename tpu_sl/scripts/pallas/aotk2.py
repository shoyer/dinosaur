import sys; sys.path.insert(0,'$OPT/pallas')
import aot,time,jax,jax.numpy as jnp; from unittest import mock
import k2,flow
GN,L,C=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); kw=eval('dict('+(sys.argv[4] if len(sys.argv)>4 else '')+')')
g,z,F,*q=flow.setup(GN,L,C); import numpy as np
with mock.patch.object(jax,'default_backend',return_value='tpu'):
  t=time.time(); c=aot.compile(lambda F,*q: k2.interp([F],g,*q,[z],**kw),F,*q); print('transport compiled',round(time.time()-t,1),'temp MiB',c.memory_analysis().temp_size_in_bytes>>20)
  SD=jnp.concatenate([F[:1],F[:1,-1:]],1); t=time.time()
  c=aot.compile(lambda F,S,*q: k2.interp([F,S],g,*q,[z,np.linspace(0,1,L+1)],order='linear',vorders=('linear','linear'),Slat=1,Sz=1,Slon=4),F[:3],SD,*q); print('midpoint compiled',round(time.time()-t,1),'temp MiB',c.memory_analysis().temp_size_in_bytes>>20)
