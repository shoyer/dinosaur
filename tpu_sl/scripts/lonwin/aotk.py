"""AOT-compile interpolation kernels for v5e; dump optimised HLO and XLA's own cost estimates."""
import sys,time; sys.path[:0]=['$OPT/pallas','$OPT']
import aot,jax,numpy as np,collections,re
import dinosaur.lagrange_interpolation as li, dinosaur.semi_lagrangian as sl, lw
from t1 import setup
li.target_platform=lambda grid:'tpu'
GN,L,C=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); g,z,F,*q=setup(GN,L,C); ny=g.latitude_nodes
kw=dict(order='cubic',vertical_order='cubic',max_lat_shift=2,max_vertical_shift=2)
V={'matmul2':lambda F,*q: sl.interpolate_3d(F,g,*q,z,method='matmul',**kw),'gather':lambda F,*q: sl.interpolate_3d(F,g,*q,z,method='gather',**kw)}
for i,(Q,sub,scan,blk) in enumerate([((1,8,ny),'x','z',1),((8,16,8),'z','y',1),((8,8,ny),'z','x',1)]): V[f'lw{i}']=lambda F,*q,Q=Q,sub=sub,scan=scan,blk=blk: lw.interp(F,g,*q,z,Qs=Q,sub=sub,scan=scan,block=blk)
import json
def custom(spec):
  k=dict(json.loads(spec)); k.update(Qs=tuple(ny if a=='ny' else a for a in k['Qs'])); return lambda F,*q: lw.interp(F,g,*q,z,**k)
import hlocost
for n in sys.argv[4:]:
  if n.startswith('{'): V[n]=custom(n)
  t=time.time()
  try: c=aot.compile(V[n],F,*q)
  except Exception as e: print(n,str(e)[:500]); continue
  s=c.as_text(); open(f'$OPT/lonwin/{re.sub('[^A-Za-z0-9]+','',n)}_{GN}.hlo','w').write(s); a=hlocost.summary(f'$OPT/lonwin/{re.sub("[^A-Za-z0-9]+","",n)}_{GN}.hlo'); print('EST ms',round(sum(x[0] for x in a)/1.5e6,2),'top',[(round(x[0]/1.5e6,2),x[2]) for x in a[:5]]); m=c.memory_analysis()
  print(n,round(time.time()-t,1),'s temp MiB',m.temp_size_in_bytes>>20,{k:v for k,v in (c.cost_analysis() or {}).items() if k in('flops','optimal_seconds','bytes accessed')},'fusions',len(re.findall(r' fusion\(',s)),flush=True)
