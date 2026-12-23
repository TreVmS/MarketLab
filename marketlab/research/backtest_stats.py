'Research reference: probability, deflated Sharpe and probability of overfitting.'
import numpy as np, itertools

from scipy.stats import norm

EG=0.5772156649

def moments(r):
    r=np.asarray(r,float); m=r.mean(); s=r.std(ddof=1)
    z=(r-m)/s; return m/s, np.mean(z**3), np.mean(z**4), len(r)

def psr(r,sr0=0.0):
    sr,g3,g4,T=moments(r); den=np.sqrt(max(1e-12,1-g3*sr+(g4-1)/4*sr*sr))
    return norm.cdf((sr-sr0)*np.sqrt(T-1)/den)

def expected_max_sr(var_sr,N):
    return np.sqrt(var_sr)*((1-EG)*norm.ppf(1-1/N)+EG*norm.ppf(1-1/(N*np.e)))

def dsr(best,all_srs):
    N=len(all_srs); return psr(best,expected_max_sr(np.var(all_srs,ddof=1),N)) if N>1 else psr(best)

def mintrl(r,sr0=0.0,alpha=0.05):
    sr,g3,g4,T=moments(r)
    if sr<=sr0: return float('inf')
    return 1+(1-g3*sr+(g4-1)/4*sr*sr)*(norm.ppf(1-alpha)/(sr-sr0))**2

def pbo(M,S=16):
    """M: T x N returns of N strategy variants. CSCV probability of backtest overfitting."""
    T,N=M.shape; blocks=np.array_split(np.arange(T),S); lam=[]
    for IS in itertools.combinations(range(S),S//2):
        OS=[b for b in range(S) if b not in IS]
        i=np.concatenate([blocks[b] for b in IS]); o=np.concatenate([blocks[b] for b in OS])
        sri=M[i].mean(0)/M[i].std(0,ddof=1); sro=M[o].mean(0)/M[o].std(0,ddof=1)
        best=np.argmax(sri); rank=(sro<sro[best]).sum()+0.5; w=rank/N
        lam.append(np.log(w/(1-w)))
    lam=np.array(lam); return float(np.mean(lam<=0)), len(lam)
