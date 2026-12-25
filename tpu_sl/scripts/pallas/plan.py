import sys,numpy as np
from dinosaur import semi_lagrangian_pallas as sp, spherical_harmonic as sh
import dataclasses
def lay(n_lon,n_lat,L,C,S,Sz,lim=True,ref=False,order='cubic',vo='cubic'):
  g=sh.Grid(longitude_wavenumbers=8,total_wavenumbers=9,longitude_nodes=n_lon,latitude_nodes=n_lat)
  src=sp._Source(np.zeros((C,L,1,1),np.float32),np.linspace(0,1,L),vo,0 if lim else C,np.zeros(L) if ref else None)
  return sp._kernel_layout([src],L,g,order,S,Sz,sp._segments(g,S,sp._max_lon_shift(S)))
def est(l,adj):
  l=sp._fit_ring(l,adj); reg=sp._SCRATCH_BYTES//4096
  lo=0
  import unittest.mock as m
  # smallest budget for C channels
  C=sum(s.channels for s in l.sources)
  a,b=0,40000
  while a<b:
    c=(a+b)//2
    with m.patch.object(sp,'_SCRATCH_BYTES',c*4096): ok=sp._ring_channels(l,adj)>=C
    a,b=(a,c) if ok else (c+1,b)
  return l.compact,a
if __name__=='__main__':
  for n in (64,256):
    for adj in (False,True):
      for comp in (False,True):
        l=dataclasses.replace(lay(n,32,8,1,2,2),compact=comp)
        print(n,'adj',adj,'compact',comp,'bytes for 1 ch', [ (c, (lambda q: q)(est2)) for c,est2 in []] or None, sp._ring_channels(l,adj))
  for args in ((256,128,43,5,6,6),(256,128,55,3,6,6),(256,128,55,2,6,6),(256,128,55,5,6,6)):
    for adj in (False,True): print(args,'adj',adj,'(compact, registers of 4096)',est(lay(*args,ref=True),adj))
