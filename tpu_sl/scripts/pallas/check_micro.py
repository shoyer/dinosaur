import aot,micro1,jax
for n,(f,o) in micro1.bodies().items():
  try: c=aot.compile(micro1.make(f,1<<17),*micro1.args()); print(n,'ok',{k:v for k,v in (c.cost_analysis() or {}).items() if 'sec' in k})
  except Exception as e: print(n,str(e)[:800])
