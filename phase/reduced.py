"""Direct all-real one-factor minimax reduction from P7/(1+x^2)^4 via certified radicals."""
from check_phase import I,iv,S,COS8,DATA,HERE,save,reduce4
from math import comb
from fractions import Fraction as F
import numpy as np

def solve(row):
    assert len(row)==8
    P=[iv(float(v)) for v in row]
    a=(P[0]-P[2]+P[4]-P[6])/128
    b=(-P[1]+P[3]-P[5]+P[7])/128
    assert a.l==a.u and b.l==b.u
    E=reduce4(a,b)
    U=[iv(0)]*9
    if a.l or b.l:
        sigma=-1 if a.l<0 else 1
        r=(a**2+b**2).sqrt()
        c2=((1+abs(a)/r)/2).sqrt()
        c1=((1+c2)/2).sqrt()
        t=-sigma*b/(r*4*c2*c1*(1+c1))
        K=(1+COS8)/2
        for j,w in enumerate([1,-32,160,-256,128]):
            scale=w*sigma*E*K**j
            for m in range(2*j+1):
                term=scale*((-1)**m*comb(2*j,m))*t**(2*j-m)
                for ell in range(5-j):
                    k=m+2*ell;U[k]=U[k]+term*comb(4-j,ell)
    H=[]
    for i in range(6):H.append(P[i]-U[i]-(H[i-2] if i>=2 else 0))
    remain=[P[6]-U[6]-H[4],P[7]-U[7]-H[5],U[8]]
    assert all(x.l<=0<=x.u for x in remain)
    assert all(x.u-x.l<10**12 for x in H)
    return H,E

def binary(H,E,dtype):
    coef=[float(dtype(x.mid())) for x in H]
    err=[F(abs(x-iv(y)).u,S) for x,y in zip(H,coef)]+[F(0)]*3
    loss=max((err[2*j]+(err[2*j-1]+err[2*j+1])/2)/comb(3,j) for j in range(4))
    upper=F(E.u,S)+loss
    return coef,loss,upper

def main():
    rows=[]
    for path in sorted(DATA.glob('base_*.npz')):
        with np.load(path) as f:Q=f['Q']
        for j,p in enumerate(Q):
            h,e=solve(p)
            accepted=e.u*50<S
            coeff,loss,bound=binary(h,e,np.float32)
            ok32=bound<F(1,50)
            if accepted and not ok32:coeff,loss,bound=binary(h,e,np.float64)
            assert (bound<F(1,50))==accepted
            rows.append([path.stem,j,int(accepted),int(ok32),e.mid(),float(loss),bound.numerator,bound.denominator,*coeff])
    save('reduced.csv','bank unit feasible certified32 real_opt coefficient_bound upper_num upper_den h0 h1 h2 h3 h4 h5'.split(),rows)
    print('Whole-line reductions, certified with binary32 coefficients',sum(t[2] for t in rows),sum(t[3] for t in rows))
    print('Largest coefficient effect',max(t[5] for t in rows))
if __name__=='__main__':main()
