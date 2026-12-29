from pathlib import Path
import json
import numpy as np
from sklearn.datasets import load_digits
P=Path(__file__).resolve().parent;D=P/'data'; R=P/'results'
R.mkdir(exist_ok=True)
X=load_digits().data/16
IDX=np.load(D/'indices.npz'); FIT=IDX['fit'];VAL=IDX['validation']; TEST=IDX['test']
OLD=json.loads((D/'block.json').read_text())
names=sorted(p.stem for p in D.glob('base_*.npz'))
def load(tag,r=0):
    fn=D/(tag+'.npz') if not r else D/'low'/(tag+'_data'+str(r)+'.npz')
    with np.load(fn) as f:return {k:v.astype(float) for k,v in f.items()}
def common(z):
    W,b=(z['W']/2,z['b']/2) if 'W' in z else (z['A']@z['B'],z['b'])
    V=z['V']; n=len(b)
    C=(z['Q']@((-1j)**np.arange(8)))/128
    return W,b,V,C
def arrays(z,x):
    W,b,V,C=common(z)
    t=x@W+b
    phase=(t-1j)/(t+1j)
    h=C*phase**4
    return h.real,-8*h.imag/(1+t*t),phase,t
def extrem(t,rho,C):
    # Exact in principle, approximate in floating point. Widths are not clipped at pixel boundaries.
    l=np.angle(C)+8*np.arctan(t-rho)
    r=np.angle(C)+8*np.arctan(t+rho)
    f,g=np.cos(l),np.cos(r)
    lo=np.where(np.ceil((l-np.pi)/(2*np.pi))<=np.floor((r-np.pi)/(2*np.pi)),-1,np.minimum(f,g))
    hi=np.where(np.ceil(l/(2*np.pi))<=np.floor(r/(2*np.pi)),1,np.maximum(f,g))
    return lo*abs(C),hi*abs(C)
def summary(e,r):
    hi=(e+r).max(0);lo=(e-r).min(0)
    return (hi-lo).max()/2,(hi+lo)/2
class Panel:
    def __init__(self,z,x,eps=1/16):
        self.z=z;self.X=x;self.eps=eps
        self.W,b,self.V,self.C=common(z)
        self.E,self.G,self.p,self.t=arrays(z,x)
        self.r=abs(self.C);self.K=self.W.T@self.W; self.K2=self.K**2
        self.lens=np.sqrt(np.diag(self.K))
        self.cost=self.r[:,None]*abs(self.V)
        self.box=extrem(self.t,eps*self.lens,self.C)
    def get(self,I):
        i=np.array(I,int);v=self.V[i];K=self.K[np.ix_(i,i)]
        e=self.E[:,i]@v
        nom,_=summary(e,0)
        lo,hi=self.box
        box,_=summary((hi[:,i]+lo[:,i])@v/2,(hi[:,i]-lo[:,i])@abs(v)/2)
        g=self.G[:,i]
        m=self.cost[i]
        dg=np.stack([(g@ (k[:,None]*K)*g)@k for k in v.T],axis=1)
        d=self.eps*np.sqrt(np.maximum(0,dg))
        rem=32*self.eps**2*np.sqrt(np.sum(m*((K*K)@m),axis=0))
        rad,off=summary(e,d+rem)
        # lower bound for independent box from support points, when using the same harmonics
        lin=self.eps*abs(g)@(self.lens[i,None]*abs(v))
        disc,_=summary(e,lin+32*self.eps**2*np.diag(K)@m)
        full=m.sum(0).max()
        return np.array([full,nom,box,disc,rad]),off
