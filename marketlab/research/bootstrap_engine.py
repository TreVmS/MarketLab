'Reference filtered-bootstrap implementation on regularly spaced synthetic bars.'
import numpy as np

from scipy.signal import lfilter

from scipy.optimize import minimize

def hour_of_day(ts): return ((ts//3600)%24).astype(int)

def seasonality(r, hours, shrink=60.0):
    """Hour-of-day scale of |r|, shrunk toward 1 by sample size."""
    ok=np.isfinite(r); a=np.abs(r[ok]); h=hours[ok]; m=a.mean() if len(a) else 1.0
    s=np.ones(24)
    if not len(a) or m<=0: return s
    for k in range(24):
        v=a[h==k]; n=len(v)
        if n: s[k]=(n*(v.mean()/m)+shrink*1.0)/(n+shrink)
    return s/np.sqrt(np.mean(s**2))

def garch_filter(x, omega, alpha, beta, v0):
    x2=np.r_[v0, x[:-1]**2]  # sigma2_t uses x_{t-1}
    drive=omega+alpha*x2
    zi=[beta*v0]
    s2,_=lfilter([1.0],[1.0,-beta],drive,zi=zi)
    return s2

def fit_garch(x):
    x=x[np.isfinite(x)]; v=np.var(x)
    def unpack(th):
        p=0.5+0.4999/(1+np.exp(-th[0]))*1.0  # persistence in (0.5,0.9999)
        p=min(p,0.9999); s=1/(1+np.exp(-th[1])); a=p*s*0.5; b=p-a
        return a,b
    def nll(th):
        a,b=unpack(th); om=(1-a-b)*v
        s2=garch_filter(x,om,a,b,v); s2=np.maximum(s2,1e-20)
        return 0.5*np.sum(np.log(s2)+x*x/s2)/len(x)
    best=None
    for start in ([3.0,-1.0],[5.0,0.0],[2.0,-2.0]):
        res=minimize(nll,start,method='Nelder-Mead',options={'xatol':1e-3,'fatol':1e-7,'maxiter':400})
        if best is None or res.fun<best.fun: best=res
    a,b=unpack(best.x); return (1-a-b)*v,a,b,v

def prep(c,h,l,ts):
    """Bar triples relative to previous close: r, up excursion, down excursion."""
    pc=c[:-1]; r=np.log(c[1:]/pc); u=np.log(h[1:]/pc); d=np.log(l[1:]/pc)
    u=np.maximum(u,np.maximum(r,0)); d=np.minimum(d,np.minimum(r,0))
    return r,u,d,ts[1:]

class FHS:
    def __init__(self, r,u,d,ts, mode='garch', lam=0.985, block=1, season=True, demean=False):
        ok=np.isfinite(r)&np.isfinite(u)&np.isfinite(d)
        hours=hour_of_day(ts)
        self.s=seasonality(r,hours) if season else np.ones(24)
        sc=self.s[hours]
        x=np.where(ok, r/sc, 0.0)
        xv=x[ok]
        self.mode=mode
        if mode=='garch':
            om,a,b,v=fit_garch(xv); self.p=(om,a,b)
            s2=garch_filter(np.where(ok,x,0.0),om,a,b,v)
            last=om+a*x[-1]**2+b*s2[-1]
        else:
            v=np.var(xv); w=(1-lam)*lam**np.arange(len(x))[::-1]
            # EWMA via filter
            s2=lfilter([1-lam],[1,-lam],np.r_[v,(np.where(ok,x,0.0)**2)[:-1]],zi=[lam*v])[0]
            last=lam*s2[-1]+(1-lam)*x[-1]**2; self.p=(lam,)
        sd=np.sqrt(np.maximum(s2,1e-20))
        den=sd*sc
        self.Z=(r/den)[ok]; self.U=(u/den)[ok]; self.D=(d/den)[ok]
        if demean:
            mz=self.Z.mean(); self.Z=self.Z-mz; self.U=self.U-mz; self.D=self.D-mz
        self.last=last; self.block=block; self.v=np.var(xv)
    def simulate(self, future_ts, paths, rng):
        H=len(future_ts); hrs=hour_of_day(future_ts); n=len(self.Z)
        if self.block>1:
            nb=(H+self.block-1)//self.block
            st=rng.integers(0,n-self.block+1,size=(paths,nb))
            idx=(st[:,:,None]+np.arange(self.block)).reshape(paths,-1)[:,:H]
        else: idx=rng.integers(0,n,size=(paths,H))
        s2=np.full(paths,self.last); X=np.zeros(paths); mx=np.zeros(paths); mn=np.zeros(paths)
        for j in range(H):
            i=idx[:,j]; sd=np.sqrt(s2); sc=self.s[hrs[j]]
            z=self.Z[i]
            hi=X+sc*sd*self.U[i]; lo=X+sc*sd*self.D[i]
            mx=np.maximum(mx,hi); mn=np.minimum(mn,lo)
            X=X+sc*sd*z
            if self.mode=='garch':
                om,a,b=self.p; s2=om+a*(sd*z)**2+b*s2
        return X,mx,mn

class Bootstrap:
    """Current Labs model: block bootstrap of raw bar triples."""
    def __init__(self,r,u,d,ts,block=6,demean=False):
        ok=np.isfinite(r)&np.isfinite(u)&np.isfinite(d)
        self.R=r[ok];self.U=u[ok];self.D=d[ok];self.block=block
        if demean:
            m=self.R.mean(); self.R=self.R-m; self.U=self.U-m; self.D=self.D-m
    def simulate(self,future_ts,paths,rng):
        H=len(future_ts); n=len(self.R); nb=(H+self.block-1)//self.block
        st=rng.integers(0,n-self.block+1,size=(paths,nb))
        idx=(st[:,:,None]+np.arange(self.block)).reshape(paths,-1)[:,:H]
        R=self.R[idx]; cum=np.cumsum(R,axis=1); prev=np.c_[np.zeros(paths),cum[:,:-1]]
        mx=np.maximum(0,(prev+self.U[idx]).max(axis=1)); mn=np.minimum(0,(prev+self.D[idx]).min(axis=1))
        return cum[:,-1],mx,mn
