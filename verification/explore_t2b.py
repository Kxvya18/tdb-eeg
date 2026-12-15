import numpy as np
rng=np.random.default_rng(1)
def cayley(A,h):
    I=np.eye(len(A)); return np.linalg.solve(I-h*A/2, I+h*A/2)
def G_of(Q,lam,nu): I=np.eye(len(Q)); return np.linalg.inv(I-lam*np.exp(-1j*nu)*Q)
n=6; links=[(0,1),(1,2),(2,3),(3,4),(4,5),(0,2),(1,4)]; m=len(links)
B=np.zeros((n,m))
for l,(i,j) in enumerate(links): B[i,l]=-1;B[j,l]=1
Bab=np.abs(B)
pos=rng.normal(size=(n,2)); kap=pos@np.array([1.3,0.4]); a=np.exp(-1j*kap)
P=np.vstack([np.eye(n),np.zeros((m,n))]); nu=0.7; lam=0.8; h=0.9
K=np.diag(rng.uniform(0.5,2,m)); A=np.zeros((n+m,n+m)); A[:n,n:]=B@K; A[n:,:n]=-K@B.T
Q=cayley(A,h); G=G_of(Q,lam,nu); Gm=G_of(Q,lam,-nu)
wl=rng.normal(size=m)
C=0.5*Bab@np.diag(wl)            # flux readout: sum_l w_l E_l (x_i+x_j)/2  -> z^T Om z
Om=np.zeros((n+m,n+m)); Om[:n,n:]=C; Om=(Om+Om.T)/2
b=P@a
f=lambda G: (b.conj()@G.conj().T@Om@G@b).real
print("Dirac flux readout fwd/bwd:", f(G), f(Gm))
# criterion: D = b^H (H - conj H) b  with H=G^H Om G
H=G.conj().T@Om@G; c,d=b.real,b.imag
print("D direct", f(G)-f(Gm), " criterion 4 c^T ImH d", 4*c@H.imag@d, " b^H(H-Hbar)b", (b.conj()@(H-H.conj())@b).real)
# Monte-Carlo time simulation check of steady state limit with linear encoder (cos input)
W=200000; phi=rng.uniform(0,2*np.pi)
z=np.zeros(n+m); acc=0; accR=0
U=np.cos(nu*np.arange(W)[:,None]-kap[None,:]+phi)
for w in range(W):
    z=lam*Q@z+P@U[w]; acc+=z@Om@z
print("sim time-avg fwd", acc/W, " theory 0.5*f", 0.5*f(G))
UR=U[::-1]; z=np.zeros(n+m)
for w in range(W):
    z=lam*Q@z+P@UR[w]; accR+=z@Om@z
print("sim time-avg reversed input", accR/W, " theory 0.5*f(-nu)", 0.5*f(Gm))
