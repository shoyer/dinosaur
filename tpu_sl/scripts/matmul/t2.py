import sys,json
from xprof.convert import raw_to_tool_data as r
f=sys.argv[1]
d,_=r.xspace_to_tool_data([f],'hlo_stats',{}); d=json.loads(d); print([c['id'] for c in d['cols']])
for t,p in [('graph_viewer',dict(graph_viewer_options=dict(type='long_txt',format='long_txt',module_name=sys.argv[2],program_id=''))),('memory_viewer',dict(module_name=sys.argv[2]))]:
  try:
    d,c=r.xspace_to_tool_data([f],t,p); print('==',t,c,len(d) if d else d); print((d if isinstance(d,str) else d.decode() if d else '')[:3000])
  except Exception as e: print('==',t,'ERR',repr(e)[:300])
