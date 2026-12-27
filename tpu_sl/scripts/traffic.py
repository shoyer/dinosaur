"""traffic.py HLO...: MiB of collectives per step, with loops multiplied by their trip counts"""
import re,sys,collections,math
import hlocost
sz=dict(f32=4,s32=4,bf16=2,pred=1,u32=4)
def chains(c,seen):
  # Collectives spread over several fusions: one per (computation chain, kind, shape).
  B=collections.Counter(); n=0
  for name,L in c.items():
    for _,x in L:
      q=re.match(r'(.*?) (all-gather|all-to-all|all-reduce|collective-permute|reduce-scatter)(-start)?\(',x); h=re.search(r'chain_id="(\d+)"',x)
      if q and h:
        k=(h.group(1),q.group(2),re.sub(r'\{.*?\}','',q.group(1)))
        if k in seen: continue
        seen.add(k); n+=1; B[q.group(2)]+=sum(sz[a]*math.prod([int(i) for i in d.split(',') if i] or [1]) for a,d in re.findall(r'(f32|s32|bf16|pred|u32)\[([\d,]*)\]',q.group(1)))
  return B,n
def walk(c,name,mult,B,R):
  for n,t in c.get(name,[]):
    if ' while(' in t:
      b=re.search(r'body=%?([\w.\-]+)',t).group(1); k=hlocost.trips(c,b,re.search(r'condition=%?([\w.\-]+)',t).group(1)); walk(c,b,mult*k,B,R); continue
    q=re.match(r'(.*?) (all-gather|all-to-all|all-reduce|collective-permute|reduce-scatter)(-start)?\(',t)
    if not q:
      for x in re.findall(r'(?:calls|to_apply)=%?([\w.\-]+)',t) if ' call(' in t or 'async-start' in t else []: walk(c,x,mult,B,R)
      continue
    b=sum(sz[a]*math.prod([int(i) for i in d.split(',') if i] or [1]) for a,d in re.findall(r'(f32|s32|bf16|pred|u32)\[([\d,]*)\]',q.group(1)))
    if q.group(3) and q.group(1).startswith('('): b/=2
    B[q.group(2)]+=b*mult; R[mult]+=1
for p in sys.argv[1:]:
  c,e=hlocost.parse(p); B=collections.Counter(); R=collections.Counter(); walk(c,e,1,B,R); X,n=chains(c,set()); direct=sum('chain_id' in x for _,x in c[e]); B+=X; print(p.replace('.txt',''),'total',round(sum(B.values())/2**20,1),{k:round(v/2**20,1) for k,v in B.items()},'by trip count',dict(R),'chains',n,'chains in entry',direct)
