import sys,json
from xprof.convert import raw_to_tool_data as r
f=sys.argv[1]
d,c=r.xspace_to_tool_data([f],'graph_viewer',dict(graph_viewer_options=dict(type='long_txt',module_name=sys.argv[2]))); print((d if isinstance(d,str) else d.decode())[:3000])
