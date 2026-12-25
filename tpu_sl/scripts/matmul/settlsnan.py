"""When does SETTLS fail? settlsnan.py GRID K STEPS config..: name:method,dt,warm(0/1),iters,coord(h/s)"""
import sys; from common import *
from dinosaur import sigma_coordinates as sc
GN,K,N=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); F=lambda g,x: float(np.abs(np.asarray(g.to_nodal(x))).max())
for cfg in sys.argv[4:]:
  name,rest=cfg.split(':'); m,dtm,warm,it,filt=rest.split(','); dt=mn(float(dtm)); warm=bool(int(warm))
  g,c,s,aux,oro=setup(GN,K); eq=pe.SemiLagrangianPrimitiveEquationsHybrid(aux[xu.REF_TEMP_KEY],oro,c,specs,max_lat_shift=2,max_vertical_shift=2,vertical_interpolation_order='cubic',interpolation_method=m,departure_iterations=int(it))
  fs=[ti.exponential_step_filter(g,dt,mn(1.33333),10,.4),ti.exponential_step_filter(g,dt,mn(40.),3,0.)][:int(filt)]
  step=jax.jit(ti.step_with_filters(ti.semi_lagrangian_settls(eq,dt,warm),[ti.settls_step_filter(f) for f in fs])); x=jax.jit(ti.semi_lagrangian_settls_init(eq,dt,warm))(s); out=[]
  for i in range(N):
    x=step(x); d=F(g,x[0].divergence)
    if i%4==3 or not np.isfinite(d): out.append(float(f'{d:.3g}'))
    if not np.isfinite(d): break
  print(name,cfg,'steps',i+1,'finite' if np.isfinite(d) else 'NAN','max div every 4 steps',out,flush=True)
