import numpy as np
rng=np.random.default_rng(4); n=6; nu=0.7
def f(Q,lam,nu,Om,b): G=np.linalg.inv(np.eye(len(Q))-lam*np.exp(-1j*nu)*Q); return (b.conj()@G.conj().T@Om@G@b).real
# node-only, two channels per node with different decays, NO graph coupling
lam1,lam2=0.8,0.5; Q=np.diag([lam1/0.8]*n+[lam2/0.8]*n)  # lam*Q gives per-channel decays
kap=rng.normal(size=n); b=np.concatenate([np.exp(-1j*kap)]*2)
i,j=1,3
def readout(sign):
    Om=np.zeros((2*n,2*n)); Om[i,n+j]=Om[n+j,i]=0.5; Om[j,n+i]=Om[n+i,j]=0.5*sign; return Om
for name,s in [("symmetric x_i^1 x_j^2 + x_j^1 x_i^2",1),("antisymmetric x_i^1 x_j^2 - x_j^1 x_i^2",-1)]:
    Om=readout(s); print(name, "D =", f(Q,0.8,nu,Om,b)-f(Q,0.8,-nu,Om,b))
