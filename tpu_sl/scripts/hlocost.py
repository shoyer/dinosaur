"""Sums XLA:TPU's own estimated_cycles over an optimised HLO file, multiplying by loop trip counts. usage: hlocost.py FILE [TOP]"""
import re,sys,collections
def parse(path):
  comps={};cur=None;entry=None
  for l in open(path):
    m=re.match(r'(ENTRY )?%?([\w.\-]+) \(.*\{\s*$',l)
    if m and not l.startswith(' '): cur=m.group(2); comps[cur]=[]; entry=cur if m.group(1) else entry; continue
    m=re.match(r'\s+(?:ROOT )?%?([\w.\-]+) = (.*)',l)
    if m and cur: comps[cur].append((m.group(1),m.group(2)))
  return comps,entry
def trips(comps,body,cond):
  k=[int(m.group(1)) for _,t in comps[cond] for m in [re.search(r'constant\((\d+)\)',t)] if m]
  d=dict(comps[body]); root=comps[body][-1][1]; step=1
  try:
    x=re.search(r' tuple\(%([\w.\-]+)',root).group(1)
    while 'copy(' in d[x]: x=re.search(r'copy\(%([\w.\-]+)',d[x]).group(1)
    cs=[int(m.group(1)) for a in re.findall(r'%([\w.\-]+)',d[x]) if a in d for m in [re.search(r'constant\((\d+)\)',d[a])] if m]; step=cs[0] if cs else 1
  except (AttributeError,KeyError): pass
  return max(1,(max(k) if k else 1)//max(1,step))
def cost(comps,c,mult,acc):
  for n,t in comps[c]:
    op=re.search(r'\s([a-z][\w\-]*)\(',' '+re.sub(r'^\(.*?\)\s','X ',t) if t.startswith('(') else ' '+t.split(' ',1)[1] if ' ' in t else t); op=op.group(1) if op else '?'
    if ' while(' in t:
      b=re.search(r'body=%?([\w.\-]+)',t).group(1); cost(comps,b,mult*trips(comps,b,re.search(r'condition=%?([\w.\-]+)',t).group(1)),acc); continue
    e=re.search(r'"estimated_cycles":"(\d+)"',t)
    if e and int(e.group(1))<1<<62: acc.append((mult*int(e.group(1)),mult,n,op,t[:170],(re.search(r'op_name="([^"]*)"',t) or [0,''])[1][-70:]))
def summary(path):
  c,e=parse(path); a=[]; cost(c,e,1,a); return sorted(a,reverse=True)
if __name__=='__main__':
  a=summary(sys.argv[1]); T=sum(x[0] for x in a); print(f'{T/1e6:.2f} Mcycles = {T/1.5e9*1e3:.2f} ms at 1.5 GHz')
  for x in a[:int(sys.argv[2]) if len(sys.argv)>2 else 12]: print(f'{x[0]/1.5e6:7.3f} ms x{x[1]:<5} {x[2]:<28} {x[4]} | {x[5]}')
