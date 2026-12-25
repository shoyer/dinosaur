import plan,dataclasses; from unittest import mock; from dinosaur import semi_lagrangian_pallas as sp
for n in (64,96):
  for L,S,Sz in ((8,2,2),(8,3,2),(8,4,2)):
    for adj in (0,1):
      r=[]
      for c in (0,1):
        l=dataclasses.replace(plan.lay(n,32,L,1,S,Sz),compact=bool(c))
        with mock.patch.object(sp,'_fit_ring',lambda l,a:l): r.append(plan.est(l,bool(adj))[1])
      print(n,L,S,'adj',adj,'registers for one channel: extended',r[0],'compact',r[1])
