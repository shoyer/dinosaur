import sys
from xprof.convert import raw_to_tool_data as r
f=sys.argv[1]
print(r.xspace_to_tool_names([f]))
for t in ['op_profile','hlo_op_profile','framework_op_stats','roofline_model','hlo_stats','overview_page','memory_profile','perf_counters','utilization_viewer']:
  try:
    d,c=r.xspace_to_tool_data([f],t,{}); print('==',t,c,len(d) if d else d); print((d if isinstance(d,str) else d.decode() if d else '')[:1500])
  except Exception as e: print('==',t,'ERR',repr(e)[:300])
