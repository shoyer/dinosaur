"""Gradients with ring transforms split in two crash the CPU compiler of JAX 0.11.2 (0.10.2 is fine). ring_gradient_crash.py rt 1,2; XLA_FLAGS=--xla_force_host_platform_device_count=8, JAX_PLATFORMS=cpu."""
import sys,functools,dataclasses,jax,jax.numpy as jnp,numpy as np
import dinosaur; from dinosaur import spherical_harmonic as sh, coordinate_systems as cs, sigma_coordinates as sc, primitive_equations as pe, primitive_equations_states as pes, time_integration as ti, units, scales, xarray_utils as xu
what=sys.argv[1]; x,y=map(int,sys.argv[2].split(',')); N=int(sys.argv[3]) if len(sys.argv)>3 else 0
mesh=jax.sharding.Mesh(np.array(jax.devices()[:x*y]).reshape(1,x,y),('z','x','y'))
kw=dict(longitude_wavenumbers=22,total_wavenumbers=23,longitude_nodes=64,latitude_nodes=32)
g=sh.Grid(spmd_mesh=mesh,spherical_harmonics_impl=sh.FastSphericalHarmonics,**kw); K=8
if what=='rt':
  f=lambda a: g.to_modal(g.to_nodal(a)**2)
  a=jnp.ones((K,)+g.modal_shape,jnp.float32)
else:
  specs=units.SimUnits.from_si(); c=cs.CoordinateSystem(g,sc.SigmaCoordinates.equidistant(K),spmd_mesh=mesh)
  st,aux=pes.steady_state_jw(c,specs); a=jax.tree.map(lambda q:jnp.asarray(q,jnp.float32),st())
  eq=pe.PrimitiveEquations(aux[xu.REF_TEMP_KEY],pe.truncated_modal_orography(aux[xu.OROGRAPHY],c),c,specs); dt=float(specs.nondimensionalize(6*scales.units.minute))
  f=eq.explicit_terms if what=='exp' else ti.imex_rk_sil3(eq,dt)
def G(a): y,v=jax.vjp(f,a); return v(y)[0]
def L(a): return jax.lax.scan(lambda q,_:(G(q),None),a,length=N)[0]
F=jax.jit(L if N else G).lower(a).compile(); print('compiled',jax.__version__,what,sys.argv[2:],flush=True); jax.block_until_ready(F(a)); print('ran',flush=True)
