import numpy as np
rng=np.random.default_rng(0)
def cayley(A,h):
    I=np.eye(len(A)); return np.linalg.solve(I-h*A/2, I+h*A/2)
def v_of(Q,P,a,lam,nu):
    I=np.eye(len(Q)); return np.linalg.solve(I-lam*np.exp(-1j*nu)*Q, P@a)
# random graph
n=6; links=[(0,1),(1,2),(2,3),(3,4),(4,5),(0,2),(1,4)]; m=len(links)
B=np.zeros((n,m))
for l,(i,j) in enumerate(links): B[i,l]=-1;B[j,l]=1
pos=rng.normal(size=(n,2)); kvec=np.array([1.3,0.4]); kap=pos@kvec
a=np.exp(-1j*kap); P=np.vstack([np.eye(n),np.zeros((m,n))])
nu=0.7; lam=0.8; h=0.9
# Dirac
K=np.diag(rng.uniform(0.5,2,m))
A=np.zeros((n+m,n+m)); A[:n,n:]=B@K; A[n:,:n]=-K@B.T
assert np.allclose(A,-A.T)
Q=cayley(A,h); print("orth err",np.abs(Q.T@Q-np.eye(n+m)).max())
for name,Om in [("total energy",np.eye(n+m)),("edge energy",np.diag([0]*n+[1]*m)),("node energy",np.diag([1]*n+[0]*m))]:
    v=v_of(Q,P,a,lam,nu); w=v_of(Q,P,a,lam,-nu)
    print("Dirac",name, (v@Om@v.conj()).real, (w@Om@w.conj()).real)
# diffusion symmetric
Adj=np.zeros((n,n))
for i,j in links: Adj[i,j]=Adj[j,i]=1
D=np.diag(1/np.sqrt(Adj.sum(1)+1)); S=D@(Adj+np.eye(n))@D
for name,Om in [("energy",np.eye(n)),("dirichlet",np.eye(n)-S),("random sym",(lambda M:M+M.T)(rng.normal(size=(n,n))))]:
    v=v_of(S,np.eye(n),a,lam,nu); w=v_of(S,np.eye(n),a,lam,-nu)
    print("Diffusion",name,(v@Om@v.conj()).real,(w@Om@w.conj()).real)
