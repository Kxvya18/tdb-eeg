"""Checks for Proposition 1(b) linear detrending and (c) DPSS symmetry, Lemma 1 (encoder of reversed
recording) and Proposition 3 (direction-flip surrogates)."""
import numpy as np
from scipy.signal import windows, detrend
rng=np.random.default_rng(11); n,L=5,1920
x=rng.normal(size=(n,L)).cumsum(1)*0.05+rng.normal(size=(n,L))
# Prop 1(b) with linear detrend per segment, symmetric segmentation
s,eta=384,192; assert (L-s)%eta==0
w=windows.hann(s,sym=True)
def welch_lin(x):
    out=0
    for o in range(0,L-s+1,eta):
        seg=detrend(x[:,o:o+s],axis=1,type='linear')*w; F=np.fft.rfft(seg,axis=1); out=out+np.einsum('if,jf->ijf',F,F.conj())
    return out
A,Ar=welch_lin(x),welch_lin(x[:,::-1].copy())
print("Prop1(b) linear detrend: |S| err",np.abs(np.abs(A)-np.abs(Ar)).max()/np.abs(A).max()," Re err",np.abs(A.real-Ar.real).max()/np.abs(A).max()," Im flips err",np.abs(A.imag+Ar.imag).max()/np.abs(A.imag).max())
T=windows.dpss(L,3,6); print("DPSS w_k(L-1-t)=(-1)^k w_k(t):",[float(np.abs(T[k][::-1]-(-1)**k*T[k]).max()) for k in range(6)])
# Lemma 1
W=10; s=L//W; c=rng.normal(size=s)
enc=lambda x,c: np.stack([x[:,w*s:(w+1)*s]@c for w in range(W)],0)   # W x n
uR=enc(x[:,::-1].copy(),c); ut=enc(x,c[::-1])
print("Lemma 1: encoder(Rx)_w == encoder_reversedtaps(x)_{W-1-w}:",np.abs(uR-ut[::-1]).max())
# Prop 3 surrogates
X=np.fft.rfft(x,axis=1); F=X.shape[1]
psi=rng.uniform(-np.pi,np.pi,F); psi[0]=0; psi[-1]=0   # L even: last bin is Nyquist
xp=np.fft.irfft(X*np.exp(1j*psi),n=L,axis=1); xm=np.fft.irfft(X.conj()*np.exp(1j*psi),n=L,axis=1)
Xp,Xm=np.fft.rfft(xp,axis=1),np.fft.rfft(xm,axis=1)
Cp=np.einsum('if,jf->ijf',Xp,Xp.conj()); Cm=np.einsum('if,jf->ijf',Xm,Xm.conj())
print("Prop3: periodograms equal",np.abs(np.abs(Xp)-np.abs(Xm)).max()," Re cross equal",np.abs(Cp.real-Cm.real).max()," Im cross opposite",np.abs(Cp.imag+Cm.imag).max()," scale",np.abs(Cp).max())
# single-channel law: compare distribution of a time-asymmetry statistic over many surrogate draws
def asym(v): d=np.diff(v); return np.mean(d**3)/np.mean(d**2)**1.5
ap,am=[],[]
for _ in range(4000):
    psi=rng.uniform(-np.pi,np.pi,F); psi[0]=0; psi[-1]=0
    ap.append(asym(np.fft.irfft(X[0]*np.exp(1j*psi),n=L))); am.append(asym(np.fft.irfft(X[0].conj()*np.exp(1j*psi),n=L)))
from scipy.stats import ks_2samp
print("Prop3 single-channel law (time-asymmetry statistic): KS p-value",ks_2samp(ap,am).pvalue)
