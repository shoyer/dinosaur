import re,plan,dataclasses; from unittest import mock; from dinosaur import semi_lagrangian_pallas as sp
O='$OPT/'
for line in open(O+'minmem.txt').read().splitlines()+open(O+'minmem2.txt').read().splitlines():
  m=re.match(r'RESULT \[(.*)\] (\w+) .*<= (\d+)',line)
  if not m: continue
  v=[int(x) for x in m[1].split(',')]; lim=m[2]=='True'
  l=dataclasses.replace(plan.lay(*v[:6],lim=lim,ref=lim),compact=bool(v[7]))
  with mock.patch.object(sp,'_fit_ring',lambda l,a:l): e=plan.est(l,bool(v[6]))[1]
  print(v,lim,'actual',m[3],'estimate',e,'ok' if e>=int(m[3]) else 'TOO LOW')
