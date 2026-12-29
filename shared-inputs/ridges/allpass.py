"""Exact real minimax enclosures and a stable fused numerator for the d=4 examples."""
from ridges import add,mul,power,nonneg_real,save,comb,F
from joint import divrem
import numpy as np
from math import lcm


def cprod(u,v):
    a,b=u
    c,d=v
    return add(mul(a,c),mul(b,d),-1),add(mul(a,d),mul(b,c))


def coeff(j,m,M):
    a,b=[(1,0),(0,-1),(-1,0),(0,1)][m%4]
    w=(-1)**(m-j)*comb(m,j)
    a,b=a*w,b*w
    for l in range(m+1):
        if l!=j:
            delta=l-j
            c=F(delta**2,delta**2+4*M*M)
            d=F(2*M*delta,delta**2+4*M*M)
            for _ in range(3):
                a,b=a*c-b*d,b*c+a*d
    return a,b


def certify(p,k):
    den=lcm(*[F(c).denominator for c in p])
    return nonneg_real([int(F(c)*den)*k**j for j,c in enumerate(p)])


def check(m,M):
    k=2*M
    A=[1,0,-1,0][m%4]
    B=[0,-1,0,1][m%4]
    N,Q=[0],[1]
    L=([0],[0])
    G=([1],[0])
    for j in range(m+1):
        w=(-1)**(m-j)*comb(m,j)
        p=[2*j-m,1]
        q=add(mul(p,p),[k**2])
        top=add([128*A*k**8],p,-128*B*k**7)
        if j==0:top=add(top,q,k**6)
        N=add(mul(N,power(q,4)),mul(top,power(Q,4)),w)
        a,b=coeff(j,m,M)
        root=(p,[-k])
        term=cprod(([a],[b]),cprod(root,root))
        L=tuple(add(mul(q,u),mul(Q,v)) for u,v in zip(L,term))
        Q=mul(Q,q)
        G=cprod(G,root)
    r,i=L
    assert len(r)==len(Q) and i[-1]==0
    upper=r[-1]
    lower=-r[0]/Q[0]
    assert 0<lower<=upper
    sq=mul(Q,Q)
    c1=add([upper**2*x for x in sq],add(mul(r,r),mul(i,i)),-1)
    c2=add(add(mul([-k*k,0,1],r),mul([0,-2*k],i)),mul([k*k,0,1],Q),-lower)
    n1,n2=certify(c1,k),certify(c2,k)
    # All-pass residual numerator and fused reduced quotient, exact over the rationals.
    T=L
    for _ in range(6):T=cprod(T,G)
    V,rem=divrem(add(N,T[0],-1),Q)
    assert not any(rem)
    Q3=power(Q,3)
    U=add(V,Q3,upper)
    assert U[-1]==0
    deg=6*(m+1)
    assert len(U)==len(Q3)==deg+1
    a=[F(v,k**(deg-j)) for j,v in enumerate(U[:-1])]
    b=[F(v,k**(deg-j)) for j,v in enumerate(Q3)]
    assert min(b[::2])>0 and not any(b[1::2])
    def err(v):return abs(F(float(np.float32(float(v))))-v)
    eps=list(map(err,a))+[F(0)]*3
    rounded=upper+err(upper)+max((eps[j]+(eps[j-1]+eps[j+1])/2)/b[j] for j in range(0,deg+1,2))
    return [m,M,float(lower),float(upper),float(upper/lower),str(lower),str(upper),n1,n2,float(rounded)],[-upper]+a


def main():
    if not __debug__:raise RuntimeError("Enable assertions.")
    rows=[];coeffs=[]
    for M in [64,128,256]:
        for m in range(1,9):
            r,a=check(m,M)
            rows.append(r);coeffs.extend([[m,M,j-1,str(v)] for j,v in enumerate(a)])
            if M==64:print(r[:5],r[-1])
    save("allpass.csv","order reciprocal_h lower upper ratio exact_lower exact_upper leaves_upper leaves_lower rounded_fused_bound",rows)
    save("allpass_coeffs.csv","order reciprocal_h degree coefficient",coeffs)


if __name__=="__main__":main()
