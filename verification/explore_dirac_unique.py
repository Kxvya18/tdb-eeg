import numpy as np
rng=np.random.default_rng(3)
def cayley(A,h): I=np.eye(len(A)); return np.linalg.solve(I-h*A/2, I+h*A/2)
def f(Q,lam,nu,Om,b): G=np.linalg.inv(np.eye(len(Q))-lam*np.exp(-1j*nu)*Q); return (b.conj()@G.conj().T@Om@G@b).real
n=6; links=[(0,1),(1,2),(2,3),(3,4),(4,5),(0,2),(1,4)]; m=len(links)
B=np.zeros((n,m))
for l,(i,j) in enumerate(links): B[i,l]=-1;B[j,l]=1
Bab=np.abs(B); kv=rng.uniform(0.5,2,m); lam,nu=0.8,0.7
P=np.vstack([np.eye(n),np.zeros((m,n))])
def dirac_D(h,kap,l):
    K=np.diag(kv); A=np.zeros((n+m,n+m)); A[:n,n:]=B@K; A[n:,:n]=-K@B.T; Q=cayley(A,h)
    C=np.zeros((n,m)); C[:,l]=0.5*Bab[:,l]; Om=np.zeros((n+m,n+m)); Om[:n,n:]=C; Om=(Om+Om.T)/2
    b=P@np.exp(-1j*kap); return f(Q,lam,nu,Om,b)-f(Q,lam,-nu,Om,b)
l=2; i,j=links[l]
kap=rng.normal(size=n)
pred=lambda h,kap: 4*h*kv[l]*lam*np.sin(nu)*np.sin(kap[j]-kap[i])/abs(1-lam*np.exp(-1j*nu))**4
# note Om symmetrised -> factor 1/2 of the cross term: check ratio
for h in [1e-1,1e-2,1e-3,1e-4]:
    print(f"Dirac h={h:g}: D_l={dirac_D(h,kap,l):.6e}  formula={pred(h,kap):.6e}  ratio={dirac_D(h,kap,l)/pred(h,kap):.6f}")
# locality: change phases of all nodes except i,j; first-order D/h should not change
kap2=kap.copy(); others=[t for t in range(n) if t not in (i,j)]; kap2[others]=rng.normal(size=len(others))
h=1e-4; print("Dirac locality: D/h before", dirac_D(h,kap,l)/h, " after changing other nodes' phases", dirac_D(h,kap2,l)/h)
# Diffusion node-only, symmetric link readout x_i x_j, coupling eps
Adj=np.zeros((n,n))
for a_,b_ in links: Adj[a_,b_]=Adj[b_,a_]=1
def diff_D(eps,kap):
    S=np.eye(n)+eps*(Adj-np.diag(Adj.sum(1)))  # I - eps*L, symmetric
    Om=np.zeros((n,n)); Om[i,j]=Om[j,i]=0.5
    b=np.exp(-1j*kap); return f(S,lam,nu,Om,b)-f(S,lam,-nu,Om,b)
for eps in [1e-1,1e-2,1e-3]:
    print(f"Diffusion eps={eps:g}: D/eps before {diff_D(eps,kap)/eps:.6e}  after changing other nodes' phases {diff_D(eps,kap2)/eps:.6e}")
print("Diffusion eps=0:", diff_D(0.0,kap))
