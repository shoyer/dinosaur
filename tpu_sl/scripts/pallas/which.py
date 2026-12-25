import numpy as np
from dinosaur import semi_lagrangian_pallas as sp, spherical_harmonic as sh
for GN in ('TL31','TL63','TL127','TL255'):
  g=getattr(sh.Grid,GN)(); out=[]
  for L in (32,60,137):
    for S in (2,6,12,16,20,24,30):
      for Sz in (2,6,12,16,20,30):
        nc=min(2*Sz+1,L-1)+1; ls=sp._max_lon_shift(S)
        src=sp._Source(np.zeros((10,L,1,1),np.float32),np.linspace(0,1,L),'cubic',0,np.zeros(L))
        try: r=sp._slab_levels([src],L,g,'cubic',S,Sz)
        except Exception as e: r=type(e).__name__
        out.append((L,S,Sz,r))
  print(GN,'none:',[(a,b,c) for a,b,c,r in out if r is None],'err',[o for o in out if isinstance(o[3],str)][:3])
