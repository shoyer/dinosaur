"""Bytes received per chip by collectives and number of collectives per step, counting loop repetitions"""
import sys,re,collections,numpy as np; sys.path.insert(0,'../opt'); import hlocost as h
sz=dict(f32=4,s32=4,bf16=2,pred=1,u32=4)
def walk(c,name,mult,B,N,n):
  for nm,t in c[name]:
    if ' while(' in t:
      b=re.search(r'body=%?([\w.\-]+)',t).group(1); walk(c,b,mult*h.trips(c,b,re.search(r'condition=%?([\w.\-]+)',t).group(1)),B,N,n); continue
    q=re.match(r'(.*?) (all-gather|all-to-all|all-reduce|collective-permute|reduce-scatter)(-start)?\(',t)
    if not q: 
      m=re.search(r'calls=%?([\w.\-]+)',t)
      if m and m.group(1) in c: walk(c,m.group(1),mult,B,N,n)
      continue
    ch=re.search(r'channel_id=(\d+)',t)
    if ch and q.group(2)=="all-gather":
      if ch.group(1) in seen: continue
      seen.add(ch.group(1))
    b=sum(sz[ty]*int(np.prod([int(i) for i in d.split(',') if i] or [1])) for ty,d in re.findall(r'(f32|s32|bf16|pred|u32)\[([\d,]*)\]',q.group(1)))
    if q.group(3) and q.group(1).startswith('('): b/=2
    B[q.group(2)]+=mult*b*(1 if q.group(2) in('collective-permute','all-reduce') else (n-1)/n); N[q.group(2)]+=mult
for p in sys.argv[1:]:
  seen=set()
  c,e=h.parse(p); B,N=collections.Counter(),collections.Counter(); walk(c,e,1,B,N,8); print(p,'MiB',round(sum(B.values())/2**20,1),'ops',sum(N.values()),{k:(round(v/2**20,1),N[k]) for k,v in B.items()})
