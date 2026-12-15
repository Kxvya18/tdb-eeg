"""Exact checks of the final Theorem 2, its corollaries, and Theorem 3 / Proposition 4.
Stationary VAR(1) inputs; steady-state expectations computed exactly by discrete Lyapunov
equations (no simulation noise), spectral integrals by trapezoid rule on a fine periodic grid."""
import numpy as np
from scipy.linalg import solve_discrete_lyapunov as dlyap
rng=np.random.default_rng(7)
NU=np.linspace(-np.pi,np.pi,8192,endpoint=False); dnu=NU[1]-NU[0]
def cayley(A,h): I=np.eye(len(A)); return np.linalg.solve(I-h*A/2,I+h*A/2)
def var_spec(Phi,Sig,nu):  # S(nu)=F Sig F^H, F=(I-Phi e^{-i nu})^{-1}
    F=np.linalg.inv(np.eye(len(Phi))-Phi*np.exp(-1j*nu)); return F@Sig@F.conj().T
def exact_readout(lamQ,P,Phi,Sig,Om):   # steady state E[z^T Om z] for z_w=lamQ z_{w-1}+P u_w, u VAR(1)
    N,n=P.shape; A=np.block([[lamQ,P@Phi],[np.zeros((n,N)),Phi]]); Bm=np.vstack([P,np.eye(n)])
    C=dlyap(A,Bm@Sig@Bm.T); return np.trace(Om@C[:N,:N])
def reversed_var(Phi,Sig):              # backward representation: reversed series is VAR(1) with these
    G0=dlyap(Phi,Sig); Pb=G0@Phi.T@np.linalg.inv(G0); return Pb, G0-Pb@G0@Pb.T
def spectral_readout(lamQ,P,Phi,Sig,Om,transpose=False):
    tot=0
    for nu in NU:
        G=np.linalg.inv(np.eye(len(lamQ))-lamQ*np.exp(-1j*nu)); S=var_spec(Phi,Sig,nu)
        if transpose: S=S.T
        tot+=np.trace(P.T@G.conj().T@Om@G@P@S).real
    return tot*dnu/(2*np.pi)
def delta_kernel_formula(lamQ,P,Phi,Sig,Om):  # Theorem 2: (1/pi) int <J, Im S>
    tot=0
    for nu in NU:
        G=np.linalg.inv(np.eye(len(lamQ))-lamQ*np.exp(-1j*nu)); J=(P.T@G.conj().T@Om@G@P).imag
        tot+=np.sum(J*var_spec(Phi,Sig,nu).imag)
    return tot*dnu/np.pi
# ---- graph, input process with directional lags
n=6; links=[(0,1),(1,2),(2,3),(3,4),(4,5),(0,2),(1,4)]; m=len(links)
B=np.zeros((n,m))
for l,(i,j) in enumerate(links): B[i,l]=-1;B[j,l]=1
Phi=0.5*np.eye(n)+0.35*np.diag(np.ones(n-1),-1)+0.05*rng.normal(size=(n,n))  # i -> i+1 coupling
assert max(abs(np.linalg.eigvals(Phi)))<1
L_=rng.normal(size=(n,n)); Sig=L_@L_.T/n+np.eye(n)*0.2
Pb,Sb=reversed_var(Phi,Sig)
ok=lambda a,b,t=1e-6: "OK " if abs(a-b)<=t*max(1,abs(a),abs(b)) else "FAIL"
print("== Theorem 2 (general criterion)")
for trial in range(3):
    N=n+m; Qr=np.linalg.qr(rng.normal(size=(N,N)))[0]*rng.uniform(0.3,1.0,N)  # arbitrary real Q
    lamQ=0.8*Qr/max(abs(np.linalg.eigvals(Qr))); P=rng.normal(size=(N,n)); Om=(lambda M:M+M.T)(rng.normal(size=(N,N)))
    fwd=exact_readout(lamQ,P,Phi,Sig,Om); rev=exact_readout(lamQ,P,Pb,Sb,Om)
    print(f" trial {trial}: Lyapunov fwd {fwd:.8f} = spectral {spectral_readout(lamQ,P,Phi,Sig,Om):.8f} {ok(fwd,spectral_readout(lamQ,P,Phi,Sig,Om))};"
          f" reversed {rev:.8f} = spectral(S^T) {spectral_readout(lamQ,P,Phi,Sig,Om,True):.8f} {ok(rev,spectral_readout(lamQ,P,Phi,Sig,Om,True))};"
          f" Delta {fwd-rev:.8f} = kernel formula {delta_kernel_formula(lamQ,P,Phi,Sig,Om):.8f} {ok(fwd-rev,delta_kernel_formula(lamQ,P,Phi,Sig,Om))}")
print("== Corollary 2a: symmetric Q, readout commuting with Q -> Delta = 0")
Adj=np.zeros((n,n))
for i,j in links: Adj[i,j]=Adj[j,i]=1
Dg=np.diag(1/np.sqrt(Adj.sum(1)+1)); S=Dg@(Adj+np.eye(n))@Dg
for name,Om in [("energy",np.eye(n)),("I-S",np.eye(n)-S),("S^2+3S",S@S+3*S)]:
    d=exact_readout(0.8*S,np.eye(n),Phi,Sig,Om)-exact_readout(0.8*S,np.eye(n),Pb,Sb,Om); print(f" {name}: Delta={d:.2e}")
Lc=np.diag(Adj.sum(1))-Adj
d=exact_readout(0.8*S,np.eye(n),Phi,Sig,Lc)-exact_readout(0.8*S,np.eye(n),Pb,Sb,Lc); print(f" (non-commuting) combinatorial Laplacian: Delta={d:.4f}  -> condition is needed")
print("== Corollary 2b: Dirac (bipartite skew, Cayley), node input, Om in span{Pi_N, Pi_E} -> Delta = 0; p=3 channels, random M")
p=3; M=rng.normal(size=(p,p)); K=np.diag(rng.uniform(0.5,2,m))
A=np.zeros(((n+m)*p,)*2); A[:n*p,n*p:]=np.kron(B@K,M); A[n*p:,:n*p]=-np.kron(K@B.T,M.T); assert np.allclose(A,-A.T)
Q=cayley(A,0.9); Pd=np.vstack([np.kron(np.eye(n),rng.normal(size=(p,1))),np.zeros((m*p,n))])
PiN=np.diag([1]*(n*p)+[0]*(m*p)); PiE=np.eye((n+m)*p)-PiN
for name,Om in [("node energy",PiN),("edge energy",PiE),("2*node-0.7*edge",2*PiN-0.7*PiE)]:
    d=exact_readout(0.8*Q,Pd,Phi,Sig,Om)-exact_readout(0.8*Q,Pd,Pb,Sb,Om); print(f" {name}: Delta={d:.2e}")
Mn=rng.normal(size=(n*p,n*p)); Omb=np.zeros_like(A); Omb[:n*p,:n*p]=Mn+Mn.T
d=exact_readout(0.8*Q,Pd,Phi,Sig,Omb)-exact_readout(0.8*Q,Pd,Pb,Sb,Omb); print(f" (general block-diagonal readout) Delta={d:.4f} -> condition is needed")
print("== Theorem 3: first-order Dirac flux on link l, p=1")
lam=0.8; kv=rng.uniform(0.5,2,m); l=2; i,j=links[l]
A=np.zeros((n+m,n+m)); A[:n,n:]=B@np.diag(kv); A[n:,:n]=-np.diag(kv)@B.T
P1=np.vstack([np.eye(n),np.zeros((m,n))]); Om=np.zeros((n+m,n+m)); Om[[i,j],n+l]=0.25; Om[n+l,[i,j]]=0.25
def thm3(Phi,Sig):
    tot=0
    for nu in NU:
        S_=var_spec(Phi,Sig,nu); q=abs(1-lam*np.exp(-1j*nu))**4
        tot+=0.5*lam*(np.cos(nu)-lam)/q*(S_[i,i]-S_[j,j]).real+lam*np.sin(nu)/q*S_[i,j].imag
    return kv[l]*tot*dnu/(2*np.pi)
for h in [1e-2,1e-3,1e-4]:
    Q=cayley(A,h); fwd=exact_readout(lam*Q,P1,Phi,Sig,Om)/h; rev=exact_readout(lam*Q,P1,Pb,Sb,Om)/h
    print(f" h={h:g}: E[flux]/h fwd {fwd:.6f} vs formula {thm3(Phi,Sig):.6f};  reversed {rev:.6f} vs formula(S^T) {thm3(Pb,Sb):.6f}")
# locality: change the input process away from i,j (rows/cols of other channels) keeping (i,j) block of S fixed is hard
# in a VAR; instead check that the formula's integrand uses only S_ii,S_jj,S_ij and that exact/h matches it (above).
print("== Proposition 4a: node-only, zero coupling, shared channel dynamics, endpoint-symmetric readout -> Delta = 0")
pc=3; Qc=0.9*np.linalg.qr(rng.normal(size=(pc,pc)))[0]; Gam=(lambda M:M+M.T)(rng.normal(size=(pc,pc)))
Qn=np.kron(np.eye(n),Qc); Pn=np.kron(np.eye(n),rng.normal(size=(pc,1)))
Eij=np.zeros((n,n)); Eij[i,j]=Eij[j,i]=0.5; Om=np.kron(Eij,Gam)
d=exact_readout(0.8*Qn,Pn,Phi,Sig,Om)-exact_readout(0.8*Qn,Pn,Pb,Sb,Om); print(f" endpoint-symmetric, 3 channels: Delta={d:.2e}")
Ea=np.zeros((n,n)); Ea[i,j]=0.5; Ea[j,i]=-0.5; Oma=np.kron(Ea,Gam-Gam.T+rng.normal(size=(pc,pc)))
Oma=(Oma+Oma.T)/2
d=exact_readout(0.8*Qn,Pn,Phi,Sig,Oma)-exact_readout(0.8*Qn,Pn,Pb,Sb,Oma); print(f" (orientation-odd cross-channel readout) Delta={d:.4f} -> engineered node-only models can see direction")
print("== Proposition 4b: node-only, first order in coupling eps: kernel eps|g|^2 Im(c) [Om,S1]")
S1=Adj-np.diag(Adj.sum(1)); OmN=Eij
def p4b(Phi,Sig):
    tot=0; Cm=OmN@S1-S1@OmN
    for nu in NU:
        g2=1/abs(1-lam*np.exp(-1j*nu))**2; c=lam*np.exp(-1j*nu)/(1-lam*np.exp(-1j*nu))
        tot+=np.sum(g2*c.imag*Cm*var_spec(Phi,Sig,nu).imag)
    return tot*dnu/np.pi
for eps in [1e-2,1e-3,1e-4]:
    Qe=np.eye(n)+eps*S1; d=(exact_readout(lam*Qe,np.eye(n),Phi,Sig,OmN)-exact_readout(lam*Qe,np.eye(n),Pb,Sb,OmN))/eps
    print(f" eps={eps:g}: Delta/eps {d:.6f} vs formula {p4b(Phi,Sig):.6f}")
Cm=OmN@S1-S1@OmN; nz=[(a,b) for a in range(n) for b in range(n) if abs(Cm[a,b]-Cm[b,a])>1e-12 and a<b]
print(" pairs (a,b) whose lag enters the link-(i,j) statistic at first order:",nz," link is",(i,j))
