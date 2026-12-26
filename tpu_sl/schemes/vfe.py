"""Vertical finite elements after Untch & Hortal (2004): integral operator from cubic splines with Galerkin projection, and the hydrostatic equations in the IFS form."""
import functools, numpy as np
from scipy.interpolate import BSpline
def integral_operator(nodes,top=0.,bottom=1.,k=3,project=True):
  """Matrix [N+1,N]: integrals from `top` to every node and to `bottom` of a function given at the nodes. Integrand: interpolating spline, with zero second derivative at both ends; integral: L2 projection on splines that vanish at the top."""
  x=np.asarray(nodes,float); n=len(x); br=np.r_[top,x,bottom]; t=np.r_[[top]*k,br,[bottom]*k]; m=len(t)-k-1; C=np.eye(m); ev=lambda y,d=0:np.stack([BSpline(t,C[i],k)(y,nu=d) for i in range(m)],-1)
  jump=lambda y:(np.stack([BSpline(t,C[i],k)(y+1e-9*(bottom-top),nu=3)-BSpline(t,C[i],k)(y-1e-9*(bottom-top),nu=3) for i in range(m)],-1))
  rows=[ev(x),ev(np.array([top,bottom]),2)*1e-3,jump(np.array([x[0],x[-1]]))*1e-5]; rhs=np.zeros((n+4,n)); rhs[:n]=np.eye(n); coef=np.linalg.solve(np.concatenate(rows),rhs)
  prim=[BSpline(t,C[i],k).antiderivative() for i in range(m)]; out=np.r_[x,bottom]; P=lambda y:np.stack([p(y)-p(top) for p in prim],-1)
  if not project: return P(out)@coef
  gx,gw=np.polynomial.legendre.leggauss(8); q=np.concatenate([(a+b)/2+(b-a)/2*gx for a,b in zip(br[:-1],br[1:])]); w=np.concatenate([(b-a)/2*gw for a,b in zip(br[:-1],br[1:])])
  D=ev(q)[:,1:]; A=D.T@(w[:,None]*D); B=D.T@(w[:,None]*P(q)); F=np.linalg.solve(A,B@coef); return ev(out)[:,1:]@F
if __name__=='__main__':
  for N in(60,90,120):  # Table 1 of the paper: relative error (%) of integrals between nodes, sin(6 pi x), middle wavelength
    x=(np.arange(N)+.5)/N; f=np.sin(6*np.pi*x); ex=lambda y:(1-np.cos(6*np.pi*y))/(6*np.pi); sel=(x[:-1]>1/3)&(x[1:]<2/3); true=np.diff(ex(x)); e=[]
    for pr in(True,False): I=integral_operator(x,project=pr)@f; e.append(100*np.mean(np.abs(np.diff(I[:-1])-true)[sel])/np.mean(np.abs(true[sel])))
    fd=np.cumsum(f)/N-f/2/N; print(N,'FD %.2e cubic FE %.2e collocation %.2e'%(100*np.mean(np.abs(np.diff(fd)-true)[sel])/np.mean(np.abs(true[sel])),*e))
