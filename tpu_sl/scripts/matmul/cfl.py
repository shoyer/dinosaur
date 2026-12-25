"""Window (cells) needed by the bracketing-cell clamp, vs resolution, dt, wind. S allowed cells below/at arrival: displacement <= S cells."""
import numpy as np
from dinosaur import spherical_harmonic as sh, hybrid_coordinates as hc
a=6.371e6
print('latitude: S = ceil(v dt / row spacing); limit = fastest |v| S=1 / S=2 allow')
for G in ('TL63','TL127','TL255'):
  g=getattr(sh.Grid,G)(); lat=np.arcsin(g.nodal_axes[1]); d=np.diff(lat).min()*a
  for dt in (10,15,20,30,45,60):
    print(f'{G:6s} dt {dt:2d} min  row {d/1e3:5.0f} km  vmax(S=1) {d/dt/60:5.0f} m/s  vmax(S=2) {2*d/dt/60:5.0f}  S for 40/70/100 m/s:',[int(np.ceil(v*dt*60/d)) for v in (40,70,100)])
print('longitude: number of rows (of ny) whose zonal displacement exceeds 4 / 8 / 16 cells, u=60 and 100 m/s; and u cos(lat) = 60 (solid rotation)')
for G in ('TL63','TL127','TL255'):
  g=getattr(sh.Grid,G)(); nx,ny=g.nodal_shape; lat=np.arcsin(g.nodal_axes[1]); dx=2*np.pi*a*np.cos(lat)/nx
  for dt in (15,30,60): print(f'{G:6s} dt {dt:2d}',{u:[int((u*dt*60/dx>n).sum()) for n in (4,8,16)] for u in (60,100)},'of',ny)
print('vertical: levels crossed in dt by omega(p) = W * min(1, p/300 hPa, (ps-p)/100 hPa), max over levels (at level pressure)')
for K in (32,60,137):
  v=hc.HybridCoordinates.ecmwf137_interpolated(K,p_top=10.) if K<137 else hc.HybridCoordinates.ECMWF137()
  b=v.a_boundaries+v.b_boundaries*1e5 if v.a_boundaries.max()>1e3 else (v.a_boundaries*100+v.b_boundaries*1e5); p=.5*(b[1:]+b[:-1])
  for W in (.5,1.,2.,5.):
    om=W*np.minimum(1,np.minimum(p/3e4,(1e5-p)/1e4)).clip(0); r=[]
    for dt in (15,30,60):
      f=lambda x: np.interp(x,p,np.arange(K)); r.append((float(np.max(np.arange(K)-f(p-om*dt*60))),float(np.max(f(p+om*dt*60)-np.arange(K)))))
    print(f'L{K:3d} |omega| {W} Pa/s  max levels crossed (from above, from below) at dt 15/30/60 min:',[tuple(round(x,1) for x in q) for q in r])
