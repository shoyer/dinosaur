"""dfi.py BAL: does digital filter initialization reduce the startup shock and the clamping? 256x128, 32 levels, RK2 30 min from ERA5 date a."""
import sys,time; BAL=sys.argv[1]; sys.argv=['x','a','TL127','30',BAL]; src=open('/tmp/claude-0/s/072548317195/scratchpad/t12/lim4.py').read().split("u=1/float(")[0]; exec(src)
flt=[ti.exponential_step_filter(g,dt,mn(1.33333),10,.4)]; W=np.asarray(g.quadrature_weights)[None]*np.ones(g.nodal_shape); W=W/W.sum(); pa=1/float(specs.nondimensionalize(1*scales.units.Pa/scales.units.s))*float(specs.nondimensionalize(1e5*scales.units.Pa))
ms=float(specs.nondimensionalize(1*scales.units.m/scales.units.s)); K1=float(specs.nondimensionalize(1*scales.units.degK))
def ps(x): return np.exp(np.asarray(g.to_nodal(x.log_surface_pressure))[0].astype(float))
P0=ps(s); scale=985/float((W*P0).sum()); rms=lambda a:float(np.sqrt((W*a**2).sum(axis=(-1,-2)).mean()))
def uvt(x): u,v=sh.vor_div_to_uv_nodal(g,x.vorticity,x.divergence); return [np.asarray(u)/ms,np.asarray(v)/ms,np.asarray(g.to_nodal(x.temperature_variation))/K1]
one=jax.jit(step); base=uvt(s)
for name,span,wz in [(('none',0,12),('dfi 6 h',360,12),('dfi 3 h',180,12),('dfi 6 h lim 2',360,2))[int(i)] for i in os.environ['CASES']]:
  x=s
  if span:
    t=time.time(); x=jax.jit(ti.digital_filter_initialization(dataclasses.replace(eq,max_vertical_shift=wz),ti.semi_lagrangian_crank_nicolson_rk2,flt,mn(span),mn(span),dt))(s); n=uvt(x)
    print(f'BAL={BAL} {name}: change of the start: ps {rms(ps(x)-P0)*scale:.2f} hPa, wind {np.hypot(rms(n[0]-base[0]),rms(n[1]-base[1])):.2f} m/s, T {rms(n[2]-base[2]):.2f} K; finite {np.isfinite(n[2]).all()}',flush=True)
  p=ps(x)
  for i in range(17):
    if i in (0,1,2,4,8,12,16):
      a,k,m,q,vm,cf=diag(x); r=f'max {int(k)} levels, share >1,2,4: '+' '.join(f'{float(a[j]):.0e}' for j in (0,1,3))+f', omega max {float(m)*pa:.1f} 99.99% {float(q)*pa:.1f} Pa/s'
    y=one(x); q1=ps(y); tend=float((W*np.abs(q1-p)).sum())*scale*6
    if i in (0,1,2,4,8,12,16): print(f'BAL={BAL} {name:8s} {i/2:4.1f} h  mean |dps/dt| {tend:5.2f} hPa/3h; {r}',flush=True)
    x,p=y,q1
