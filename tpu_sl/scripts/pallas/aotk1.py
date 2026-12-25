import sys; sys.path.insert(0,'$OPT/pallas')
import aot,time,jax; from unittest import mock
import k1,flow
GN,L,C=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); kw=eval('dict('+(sys.argv[4] if len(sys.argv)>4 else '')+')')
g,z,F,*q=flow.setup(GN,L,C); t=time.time()
with mock.patch.object(jax,'default_backend',return_value='tpu'): c=aot.compile(lambda F,*q: k1.interp(F,g,*q,z,**kw),F,*q)
print('compiled',round(time.time()-t,1),'temp MiB',c.memory_analysis().temp_size_in_bytes>>20)
