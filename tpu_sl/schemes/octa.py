"""Transforms on ring grids at T126 against full grids, v5e. octa.py; PREC env as in common. Times one inverse+forward of nf fields of 32 levels, per field."""
import os,sys,time,json; import numpy as np, jax, jax.numpy as jnp
from dinosaur import associated_legendre as al, spherical_harmonic as sh, fourier
PR={'tf32':jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3,'high':jax.lax.Precision.HIGHEST}
if jax.default_backend()=='cpu': PR={'high':None}
M=127; L=128; NF=int(os.environ.get('NF','8')); K=32
def ein(s,a,b,p): return jnp.einsum(s,a,b,precision=p)
def leg(nl):
  x,w=np.polynomial.legendre.leggauss(nl); return x,w,al.evaluate(n_m=M,n_l=L,x=x)
class Full:
  def __init__(s,nl):
    s.nl=nl; s.n=2*nl; x,w,p=leg(nl); s.p=p.astype(np.float32); s.f=fourier.real_basis_with_zero_imag(wavenumbers=M,nodes=s.n).reshape((s.n,2,M),order='F').astype(np.float32); s.w=(w*2*np.pi/s.n).astype(np.float32); s.size=nl*s.n
  def inverse(s,x,p): return ein('ism,...smj->...ij',s.f,ein('mjl,...sml->...smj',s.p,x,p),p)
  def forward(s,y,p): return ein('mjl,...smj->...sml',s.p,ein('ism,...ij->...smj',s.f,y*s.w,p),p)
class Octa:
  """20+4j points on ring j. One Legendre product; the Fourier product of a ring and its mirror image pads to the widest ring of its band of `band` rings, one matrix per ring."""
  def __init__(s,nl,band):
    s.nl=nl; h=nl//2; x,w,p=leg(nl); n=20+4*np.arange(h); s.size=int(2*n.sum()); order=np.stack([np.arange(h),nl-1-np.arange(h)],1).reshape(-1); keep=np.minimum(M,(n-1)//2+1)
    kk=np.repeat(keep,2); s.p=(p[:,order]*(np.arange(M)[:,None]<kk)[...,None]).astype(np.float32); s.bands=[]
    for a in range(0,h,band):
      J=np.arange(a,min(h,a+band)); N=int(n[J[-1]]); N=-(-N//8)*8; mb=int(keep[J[-1]]); F=np.zeros((len(J),N,2,mb),np.float32)
      for q,j in enumerate(J): F[q,:n[j]]=fourier.real_basis_with_zero_imag(wavenumbers=mb,nodes=N).reshape((N,2,mb),order='F')[:n[j]]*0 + basis(mb,n[j],keep[j])
      W=np.zeros((len(J),N),np.float32); 
      for q,j in enumerate(J): W[q,:n[j]]=w[j]*2*np.pi/n[j]
      s.bands.append(dict(a=2*a,b=2*(J[-1]+1),N=N,m=mb,F=F,W=W))
  def inverse(s,x,p):
    h=ein('mjl,...sml->...smj',s.p,x,p); out=[]
    for b in s.bands: y=h[...,:b['m'],b['a']:b['b']]; y=y.reshape(y.shape[:-1]+(-1,2)); out.append(ein('jism,...smjh->...jih',b['F'],y,p))
    return tuple(out)
  def forward(s,ys,p):
    out=[]
    for b,y in zip(s.bands,ys):
      z=ein('jism,...jih->...smjh',b['F'],y*b['W'][...,None],p); z=z.reshape(z.shape[:-2]+(-1,)); out.append(jnp.pad(z,[(0,0)]*(z.ndim-2)+[(0,M-b['m']),(0,0)]))
    return ein('mjl,...smj->...sml',s.p,jnp.concatenate(out,-1),p)
_B=fourier.real_basis_with_zero_imag(wavenumbers=3,nodes=16).reshape((16,2,3),order='F'); A0=float(_B[0,0,0]); A1=float(np.abs(_B[0,0,1])); SG=float(np.sign(_B[1,1,1]))
def basis(mb,n,k):
  m=np.arange(mb); t=2*np.pi*np.arange(n)[:,None]/n*m; c=np.stack([np.cos(t),SG*np.sin(t)],1)*np.where(m==0,A0,A1); return c*(m<k)
G=dict(full_lin=lambda:Full(128),full_quad=lambda:Full(192),full_cub=lambda:Full(256),octa_quad16=lambda:Octa(190,16),octa_quad8=lambda:Octa(190,8),octa_quad32=lambda:Octa(190,32),octa_quad95=lambda:Octa(190,95),octa_cub32=lambda:Octa(256,32),octa_cub16=lambda:Octa(256,16),octa_lin16=lambda:Octa(128,16))
rng=np.random.default_rng(0); l=np.arange(L); mm=np.arange(M); X=rng.standard_normal((K,2,M,L))*(l>=mm[:,None])*(1.+l)**-1.5; X[:,1,0]=0; X=X.astype(np.float32); nr=lambda a:float(np.sqrt((np.asarray(a,float)**2).sum())); Q=None
for name in (sys.argv[1:] or G):
  g=G[name](); 
  for pn,p in PR.items():
    y=g.inverse(X,p); z=g.forward(y,p); sq=g.forward(jax.tree.map(lambda a:a*a,y),p); r=dict(grid=name,points=g.size,prec=pn,round_trip=float(f'{nr(z-X)/nr(X):.2g}'))
    if name=='full_quad' and pn=='high': Q=sq
    if Q is not None: r['square_err']=float(f'{nr(sq-Q)/nr(Q):.2g}')
    N=32; step=lambda x:jax.tree.map(lambda q:g.forward(jax.tree.map(lambda a:a*(1+1e-6*a),g.inverse(q,p)),p),x); x={i:jnp.asarray(X*(1+.01*i)) for i in range(NF)}
    def grad(x): y,v=jax.vjp(step,x); return v(y)[0]
    if jax.default_backend()!='cpu':
      for k,h in(('fwd_us',step),('grad_us',grad)):
        F=jax.jit(lambda x:jax.lax.scan(lambda x,_:(h(x),None),x,length=N)[0]); jax.device_get(F(x)[0].ravel()[0]); R=[]
        for _ in range(9): t=time.perf_counter(); jax.device_get(F(x)[0].ravel()[0]); R.append((time.perf_counter()-t)/N*1e6/NF)
        r[k]=round(float(np.median(R)),1)
    print(json.dumps(r),flush=True)
