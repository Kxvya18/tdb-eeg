import numpy as np
rng=np.random.default_rng(2)
def cayley(A,h): I=np.eye(len(A)); return np.linalg.solve(I-h*A/2, I+h*A/2)
def G_of(Q,lam,nu): I=np.eye(len(Q)); return np.linalg.inv(I-lam*np.exp(-1j*nu)*Q)
def D(G,Gm,Om,b): f=lambda G:(b.conj()@G.conj().T@Om@G@b).real; return f(G)-f(Gm)
n=6; links=[(0,1),(1,2),(2,3),(3,4),(4,5),(0,2),(1,4)]; m=len(links)
B=np.zeros((n,m))
for l,(i,j) in enumerate(links): B[i,l]=-1;B[j,l]=1
kap=rng.normal(size=n); a=np.exp(-1j*kap); nu,lam,h=0.7,0.8,0.9
K=np.diag(rng.uniform(0.5,2,m)); A=np.zeros((n+m,n+m)); A[:n,n:]=B@K; A[n:,:n]=-K@B.T
Q=cayley(A,h); G,Gm=G_of(Q,lam,nu),G_of(Q,lam,-nu); P=np.vstack([np.eye(n),np.zeros((m,n))]); b=P@a
mx=0
for t in range(200):
    Mn=rng.normal(size=(n,n));Me=rng.normal(size=(m,m))
    Om=np.zeros((n+m,n+m));Om[:n,:n]=Mn+Mn.T;Om[n:,n:]=Me+Me.T
    mx=max(mx,abs(D(G,Gm,Om,b)))
print("Dirac, random block-diagonal readouts: max |D| =",mx)
# edge input injection too (inputs on edges = B^T u)
P2=np.vstack([np.eye(n),B.T]); b2=P2@a
Om=np.eye(n+m); print("Dirac energy readout with edge injection B^T u: D =",D(G,Gm,Om,b2))
# separate decay node/edge (non-normal propagator)
Lam=np.diag([0.8]*n+[0.5]*m); G2=np.linalg.inv(np.eye(n+m)-np.exp(-0.7j)*Lam@Q); G2m=np.linalg.inv(np.eye(n+m)-np.exp(0.7j)*Lam@Q)
print("Dirac energy readout, separate node/edge decay: D =",D(G2,G2m,np.eye(n+m),b))
# diffusion node-only with various permutation-invariant readouts
Adj=np.zeros((n,n))
for i,j in links: Adj[i,j]=Adj[j,i]=1
Dg=np.diag(1/np.sqrt(Adj.sum(1)+1)); S=Dg@(Adj+np.eye(n))@Dg; L=np.diag(Adj.sum(1))-Adj
Gs,Gsm=G_of(S,lam,nu),G_of(S,lam,-nu)
for name,Om in [("energy",np.eye(n)),("I-S",np.eye(n)-S),("combinatorial Laplacian",L),("random diag node weights",np.diag(rng.normal(size=n)))]:
    print("Diffusion",name,"D =",D(Gs,Gsm,Om,a))
