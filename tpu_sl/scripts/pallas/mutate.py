import subprocess,shutil,os,sys
O='$OPT'; SRC='/home/user/src/dinosaur-pallas-clean'
P='dinosaur/semi_lagrangian_pallas.py'; K='dinosaur/semi_lagrangian_pallas_test.py'; H='dinosaur/semi_lagrangian_pallas_sharding_test.py'
M=[('no level halo','  return level_shift + 2\n','  return 0\n',[(K,'slabs'),(H,'values_and_gradients')]),
('no polar reorder','.swapaxes(1, 2)\n      kept_lons = lift.num_lons','\n      kept_lons = lift.num_lons',[(K,'gather1')]),
('rotation off by a lane','  return jnp.where(lane < lanes - shift, rolled, wrapped)','  return jnp.where(lane <= lanes - shift, rolled, wrapped)',[(K,'less_memory')]),
('z slice off by one','          first_level - level_halo,\n','          first_level - level_halo + 1,\n',[(H,'test_values2')]),
('y slice off by one','first_row - lat_shift, num_rows','first_row - lat_shift + 1, num_rows',[(H,'test_values1')]),
('adjoint row lost','    @pl.when(step >= layout.window_rows - 1)\n    def _():\n      finish_row','    @pl.when(step >= layout.window_rows)\n    def _():\n      finish_row',[(K,'clamped')]),
]; M=eval(open(sys.argv[1]).read()) if len(sys.argv)>1 else M
for name,a,b,tests in M:
  d=O+'/pallas/mut'; shutil.rmtree(d,ignore_errors=True); os.makedirs(d); shutil.copytree(SRC+'/dinosaur',d+'/dinosaur',ignore=shutil.ignore_patterns('__pycache__')); shutil.copy(SRC+'/conftest.py',d)
  s=open(d+'/'+P).read()
  if s.count(a)!=1: print(name,'PATTERN',s.count(a)); continue
  open(d+'/'+P,'w').write(s.replace(a,b))
  for f,k in tests:
    r=subprocess.run([sys.executable,'-m','pytest','-q','-p','no:cacheprovider',f,'-k',k],cwd=d,env=dict(os.environ,JAX_PLATFORMS='cpu',PYTHONPATH=d),capture_output=True,text=True)
    print(name,'|',k,'|','CAUGHT' if r.returncode==1 else 'MISSED','|',r.stdout.strip().splitlines()[-1],flush=True)
