"""Corrector iterations and variants of the RK2 semi-Lagrangian step"""
import jax
from dinosaur import time_integration as ti
tm=jax.tree_util.tree_map
def rk(eq,dt,n=1,vmode='avg',pred='rk'):
  a=.5*dt
  def step(x0):
    n0,v0=eq.nonadvective_terms_and_velocities(x0); l0=eq.implicit_terms(x0); D=eq.departure_points(v0,dt); D1=D
    xs=eq.implicit_inverse(eq.semi_lagrangian_transport(tm(lambda x,l,n:x+a*l+dt*n,x0,l0,n0),D),a)
    if pred=='same':  # predictor that treats N like the corrector: N0 at the departure and at the arrival point
      T=eq.semi_lagrangian_transport(tm(lambda x,l,n:x+a*(l+n),x0,l0,n0),D); xs=eq.implicit_inverse(tm(lambda t,n:t+a*n,T,n0),a)
    for _ in range(n):
      ns,vs=eq.nonadvective_terms_and_velocities(xs); vm=tm(lambda p,q:.5*(p+q),v0,vs); D=eq.departure_points(vm,dt,initial_guess=D)
      T=eq.semi_lagrangian_transport(tm(lambda x,l,n:x+a*(l+n),x0,l0,n0),D); xs=eq.implicit_inverse(tm(lambda t,n:t+a*n,T,ns),a)
    return xs
  return step
