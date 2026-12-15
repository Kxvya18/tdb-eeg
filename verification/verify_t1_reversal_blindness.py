"""Theorem 1 check: spectral and covariance features are invariant under time reversal,
and time reversal maps a plane wave with wave vector k to one with -k (exactly)."""
import numpy as np
from scipy.signal import welch, csd, windows
from scipy.linalg import eigh
rng=np.random.default_rng(0); n,L,fs=14,19200,128
x=rng.normal(size=(n,L)).cumsum(1)*0.01+rng.normal(size=(n,L)); xr=x[:,::-1].copy()
def per(x): return np.abs(np.fft.rfft(x,axis=1))**2
def welch_sym(x): return welch(x,fs,nperseg=512,noverlap=256,window=windows.hann(512,sym=True),detrend='constant')[1]  # (L-512) % 256 == 0
def welch_asym(x): return welch(x,fs,nperseg=500,noverlap=250,window='hann',detrend='constant')[1] # (L-500) % 250 != 0
def mtap(x):
    T=windows.dpss(L,3,5); return sum(np.abs(np.fft.rfft(x*t,axis=1))**2 for t in T)
def cov(x): xc=x-x.mean(1,keepdims=True); return xc@xc.T/L
def tangent(x):
    C=cov(x); w,V=eigh(C); return V@np.diag(np.log(w))@V.T
def cross(x):
    f,S=csd(x[:,None,:],x[None,:,:],fs,nperseg=512,noverlap=256,window=windows.hann(512,sym=True)); return S
rel=lambda a,b: np.abs(a-b).max()/np.abs(a).max()
print("periodogram          ", rel(per(x),per(xr)))
print("welch, symmetric seg ", rel(welch_sym(x),welch_sym(xr)))
print("welch, NON-sym seg   ", rel(welch_asym(x),welch_asym(xr)), "(condition violated -> not exact)")
print("multitaper DPSS      ", rel(mtap(x),mtap(xr)))
print("zero-lag covariance  ", rel(cov(x),cov(xr)))
print("Riemannian tangent   ", rel(tangent(x),tangent(xr)))
S,Sr=cross(x),cross(xr)
print("|cross-spectrum|     ", rel(np.abs(S),np.abs(Sr)))
print("Im cross-spectrum: max|Im S + Im S_rev| / max|Im S| =", np.abs(S.imag+Sr.imag).max()/np.abs(S.imag).max(), "(sign flips)")
# plane wave reversal identity
pos=rng.normal(size=(n,2)); k=np.array([2.0,-1.0]); kap=pos@k; om=2*np.pi*10/fs; phi=0.3; t=np.arange(L)
pw=np.cos(om*t[None,:]-kap[:,None]+phi)
phiR=-phi-om*(L-1); pwR_formula=np.cos(om*t[None,:]+kap[:,None]+phiR)
print("plane-wave reversal = wave with -k:", np.abs(pw[:,::-1]-pwR_formula).max())
