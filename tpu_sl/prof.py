"""Where does the time go in a JAX TPU (or GPU) profile? A text version of xprof's op tables.

usage: prof.py PATH [--top N] [--steps N] [--by scope|func|line|cat|op] [--match REGEX] [--groups FILE.json] [--raw OUT.json]

PATH is an .xplane.pb file or any directory above one. If that directory holds `module.hlo.txt` (the compiled
function's `as_text()`) each op is also attributed to its Python call stack, and `meta.json` ({"steps": N}) gives
the number of model steps profiled, so that times are per step. Run it with any python: it re-executes itself in opt/xp.
"""
import argparse, collections, glob, json, os, re, shutil, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); XP = f'{HERE}/xp/bin/python'
try: import xprof
except ImportError: os.execv(XP, [XP, *sys.argv])
fd = os.dup(2); os.dup2(os.open(os.devnull, os.O_WRONLY), 2)  # xprof logs a page of INFO lines
from xprof.convert import raw_to_tool_data as rt

# Python functions that name a part of the SL step, innermost match wins. Override with --groups.
GROUPS = [
    ('departure: midpoint interp', r'_matmul_3d_wind_and_sigma_dot_local|interpolate_3d_wind_and_sigma_dot'),
    ('ln(ps) 2-D interp', r'_matmul_2d_local|interpolate_2d_grid|_transport_log_surface_pressure'),
    ('transport interp', r'_matmul_3d_|_eval_level_block|_project_lat_window|interpolate_3d|_interpolate_3d_mixed'),
    ('transport: other', r'transport_wind_and_scalars|_finish_wind_transport|_transport_winds'),
    ('departure: other', r'departure_points'),
    ('spherical transforms', r'to_nodal|to_modal|_transform|inverse_transform|spherical_harmonic|vor_div_to_uv|uv_nodal_to|cos_lat_grad'),
    ('vertical implicit solve', r'implicit_inverse|implicit_terms'),
    ('explicit terms', r'nonadvective|explicit_terms|nodal_velocities|compute_diagnostic|_tendenc'),
    ('filters', r'step_with_filters|exponential_step_filter|filter'),
]


def tool(path, name, params=None):
  try:
    d, _ = rt.xspace_to_tool_data([path], name, params or {})
  except Exception as e:  # pylint: disable=broad-except
    return None
  if d is None: return None
  try: return json.loads(d)
  except ValueError: return None


def rows(table):
  ids = [c['id'] for c in table['cols']]
  return [dict(zip(ids, [c.get('v') if c else None for c in r['c']])) for r in table['rows']]


def read_stacks(path):
  """HLO text -> {instruction name: [(function, file, line), ...] outermost first}, {name: text}, {name: fused computation}."""
  names, funcs, locs, frames = {}, {}, {}, {}; table = None; instr, text, calls, comp_ops = {}, {}, {}, collections.defaultdict(list); comp = None
  for l in open(path):
    s = l.strip()
    if s in ('FileNames', 'FunctionNames', 'FileLocations', 'StackFrames'): table = s; continue
    if table and not s: table = None; continue
    if table:
      k, v = s.split(' ', 1); k = int(k)
      if table == 'FileNames': names[k] = v.strip('"')
      elif table == 'FunctionNames': funcs[k] = v.strip('"')
      else:
        d = {a: int(b) for a, b in re.findall(r'(\w+)=(\d+)', v)}; (locs if table == 'FileLocations' else frames)[k] = d
      continue
    m = re.match(r'(?:ENTRY )?%?([\w.\-]+) \(.*\{$', s)
    if m and not l.startswith(' '): comp = m.group(1); continue
    m = re.match(r'(?:ROOT )?%?([\w.\-]+) = ', s)
    if m:
      n = m.group(1); f = re.search(r'stack_frame_id=(\d+)', s); instr[n] = int(f.group(1)) if f else 0; text[n] = s; comp_ops[comp].append(n)
      c = re.search(r'calls=%?([\w.\-]+)', s)
      if c: calls[n] = c.group(1)
  off = 1 if frames and frames.get(1, {}).get('parent_frame_id') == 1 else 0
  def stack(i):
    out = []
    while i and i in frames:
      f = frames[i]; loc = locs[f['file_location_id']]
      out.append((funcs[loc['function_name_id']], names[loc['file_name_id']], loc['line'])); p = f.get('parent_frame_id', 0) - off
      if p == i: break
      i = p
    return out[::-1]
  cache = {}
  st = lambda i: cache.setdefault(i, stack(i))
  # A fusion without its own frame takes the most common one inside it.
  res = {}
  for n, i in instr.items():
    if not i and n in calls:
      c = collections.Counter(instr[m] for m in comp_ops[calls[n]] if instr[m]); i = c.most_common(1)[0][0] if c else 0
    res[n] = st(i)
  return res, text, calls, comp_ops


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('path'); ap.add_argument('--top', type=int, default=25); ap.add_argument('--steps', type=int, default=0)
  ap.add_argument('--by', default='group,cat,line,op', help='comma-separated tables: group,cat,func,line,scope,op')
  ap.add_argument('--match', default=''); ap.add_argument('--groups'); ap.add_argument('--raw'); ap.add_argument('--module', default='')
  a = ap.parse_args()
  xs = [a.path] if a.path.endswith('.pb') else sorted(glob.glob(f'{a.path}/**/*.xplane.pb', recursive=True))
  if not xs: sys.exit(f'no .xplane.pb under {a.path}')
  if len(xs) > 1: print('several profiles, using the first; others:', *xs[1:])
  x = xs[0]; up = [os.path.dirname(x)] + [os.path.dirname(x) + '/..' * i for i in (1, 2, 3)]
  find = lambda n: next((f'{d}/{n}' for d in up if os.path.exists(f'{d}/{n}')), None)
  hlo = find('module.hlo.txt'); meta = find('meta.json'); steps = a.steps or (json.load(open(meta))['steps'] if meta else 1)
  with tempfile.TemporaryDirectory() as td:  # xprof caches next to its input
    y = f'{td}/plugins/profile/run/vm.xplane.pb'; os.makedirs(os.path.dirname(y)); shutil.copy(x, y)
    tools = rt.xspace_to_tool_names([y]); H = rows(tool(y, 'hlo_stats') or {'cols': [], 'rows': []}); over = tool(y, 'overview_page') or []
    roof = tool(y, 'roofline_model') or []; pc = tool(y, 'perf_counters'); uv = tool(y, 'utilization_viewer'); op = tool(y, 'op_profile') or {}
    if a.raw: json.dump(dict(hlo_stats=H, overview=over, roofline=roof, perf_counters=pc, utilization=uv, op_profile=op), open(a.raw, 'w'))
  if not H: sys.exit(f'no device ops in {x} (tools: {tools}); was the trace captured on a TPU or GPU?')
  prof = roof[0].get('p', {}) if roof else {}
  stacks, text, calls, comp_ops = read_stacks(hlo) if hlo else ({}, {}, {}, {})
  groups = json.load(open(a.groups)) if a.groups else GROUPS
  def group(r):
    st = stacks.get(r['hlo_op_name'], [])
    for f, _, _ in reversed(st):
      for g, p in groups:
        if re.search(p, f): return g
    for part in reversed((r['tf_op_name'] or '').split('/')):
      for g, p in groups:
        if re.search(p, part): return g
    return '(unattributed)'
  def line(r):
    st = [s for s in stacks.get(r['hlo_op_name'], []) if 'site-packages' not in s[1] and 'dist-packages' not in s[1]]
    if not st: return r.get('source_info') and re.sub('<[^>]*>', '', r['source_info'])[-60:] or '(none)'
    # skip thin wrappers so the caller of a generic helper shows
    f, p, n = st[-1]
    if len(st) > 1 and ('jax_numpy_utils' in p): g, q, m = st[-2]; return f'{os.path.basename(q)}:{m} {g} > {f}'
    return f'{os.path.basename(p)}:{n} {f}'
  def func(r):
    st = [s for s in stacks.get(r['hlo_op_name'], []) if 'site-packages' not in s[1] and 'dist-packages' not in s[1]]
    return ' > '.join(s[0].split('.')[-1] for s in st[-4:]) or '(none)'
  keyf = dict(group=group, line=line, func=func, cat=lambda r: r['category'], scope=lambda r: re.sub(r'(while/body/)+', '', r['tf_op_name'] or '(none)')[-90:], op=lambda r: r['hlo_op_name'])
  if a.match: H = [r for r in H if re.search(a.match, ' '.join([str(r['hlo_op_name']), str(r['category']), str(r['tf_op_name']), str(r['hlo_op_expression']), group(r), line(r)]))]
  ov = next((t['p'] for t in over if 'mxu_utilization_percent' in t.get('p', {})), {})
  idle = sum(r['total_self_time'] for r in H if r['category'] == 'IDLE' or r['hlo_op_name'] == 'IDLE'); H = [r for r in H if r['hlo_op_name'] != 'IDLE' and r['category'] != 'IDLE']
  T = sum(r['total_self_time'] for r in H)
  print(f'{x}\nbusy {T / 1e3 / steps:.3f} ms/step over {steps} step(s)' + (f', idle {idle / 1e3 / steps:.3f} ms/step' if idle else ''))
  print('overview:', ', '.join(f'{k}={v}' for k, v in ov.items() if re.search('mxu|idle_time|flop_rate_util|memory_bw_util|duty', k)))
  if prof: print('peaks:', ', '.join(f'{k}={v}' for k, v in prof.items() if v not in ('', '0', None))[:900])
  pf = float(prof.get('peak_flop_rate') or 0); pm = float(prof.get('peak_hbm_bw') or prof.get('peak_memory_bw') or 0)
  num = lambda v: float(v or 0)
  def table(key, title):
    d = collections.defaultdict(lambda: [0., 0., 0., 0., 0, 0., collections.Counter(), None])
    for r in H:
      e = d[keyf[key](r)]; t = r['total_self_time']; e[0] += t; e[1] += t * num(r['normalized_flop_rate']); e[2] += t * num(r['hbm_bw'] or r['measured_memory_bw']); e[3] += t * (num(r['cmem_read_bw']) + num(r['cmem_write_bw'])); e[4] += r['occurrences']; e[5] += t * num(r['dma_stall_percent']); e[6][r['bound_by']] += t; e[7] = r
    print(f'\n== {title}\n{"ms/step":>8} {"%":>5} {"cum%":>5} {"calls":>7} {"TFLOP/s":>8} {"%peak":>5} {"HBM GiB/s":>9} {"DMA%":>5} {"bound":>8}  name'); cum = 0.
    for k, e in sorted(d.items(), key=lambda kv: -kv[1][0])[:a.top]:
      t = e[0]; cum += t
      extra = ''
      if key == 'op': r = e[7]; extra = f'  [{group(r)}] {line(r)}\n{"":>60}{re.sub(chr(37), "", (r["hlo_op_expression"] or ""))[:230]}'
      print(f'{t / 1e3 / steps:8.3f} {100 * t / T:5.1f} {100 * cum / T:5.1f} {e[4] / steps:7.0f} {e[1] / t / 1e3 if t else 0:8.2f} {100 * e[1] / t / pf if pf and t else 0:5.1f} {e[2] / t if t else 0:9.0f} {e[5] / t if t else 0:5.1f} {str(e[6].most_common(1)[0][0]):>8}  {k}{extra}')
  titles = dict(group='part of the step (from the Python call stack)', cat='HLO category', line='source line', func='innermost Python functions', scope='JAX name scope', op='HLO op')
  for k in a.by.split(','): table(k, titles[k])
  for n, t in (('perf_counters', pc), ('utilization_viewer', uv)):
    print(f'\n{n}: ' + (f'{len(t["rows"])} rows' if t and t.get('rows') else 'not available in this profile'))
    if n == 'utilization_viewer' and t:
      for r in rows(t)[:40]: print('  ', r)


if __name__ == '__main__': main()
