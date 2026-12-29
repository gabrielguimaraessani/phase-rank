"""Rational certificates for the free-bias minimax limits. No floating-point decisions."""
from fractions import Fraction as F
from math import factorial as fac, comb, lcm
from pathlib import Path
import csv
HERE=Path(__file__).resolve().parent
def add(a,b,c=1):
    t=a+[0]*max(0,len(b)-len(a))
    for j,x in enumerate(b): t[j]+=x*c
    return t
def mul(a,b):
    t=[0]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        if x:
            for j,y in enumerate(b):t[i+j]+=x*y
    return t
def pw(a,k):
    t=[1]
    for i in range(k): t=mul(a,t)
    return t
def rem(m,d,M,a,b):
    # Real variable x, centered shifts. P(x)=a+bx.
    N,Q=[0],[1]
    for j in range(m+1):
        u=[F(2*j-m,2*M),1];q=add([1],mul(u,u));p=add([a],u,b)
        N=add(mul(N,pw(q,d)),mul(p,pw(Q,d)),(-1)**(m-j)*comb(m,j))
        Q=mul(Q,q)
    assert Q[-1]==1
    while len(N)>=len(Q):
        k=len(N)-len(Q)
        v=N.pop()
        for i,w in enumerate(Q[:-1]):N[i+k]-=w*v
    return Q,N
def diff_sum(m,d,b):
    return sum(j**b*((-1)**j*fac(j)*fac(m-j))**(d-2) for j in range(m+1))
def checkparity(m,d):
    # P(i)=3+4i, absolute value 5. Scale before comparing polynomial coefficients.
    M=1<<72;e=m*(d-1);D=e+d;K=D-1
    odd=(m*d)%2
    Q,R=rem(m,d,M,3,4)
    S=diff_sum(m,d,odd)
    assert (diff_sum(m,d,0)==0)==bool(odd) and S
    W=(-1)**m*fac(m)*2**(e-1)*S
    a,b=3*W,4*W
    for j in range((e-1)%4):a,b=-b,a
    if odd:
        L=[a*(2-K),b*(4-K),-a*(K+2),-b*K]
        R0=mul(L,pw([1,0,1],m-1))
        amp=F(20*abs(W),2**(2*D+1))
        lo,hi=(D+1)*amp,(D+2)*amp
    else:
        R0=mul([-2*b,2*a],pw([1,0,1],m))
        lo=hi=F(10*abs(W),2**(2*D-1))
    rho=sum(map(abs,add(Q,pw([1,0,1],m+1),-1)))
    gap=sum(map(abs,add(R0,R,-M**(e+odd))))
    eps=(gap+rho*sum(map(abs,R0)))/(1-rho)
    l=(lo-eps)/(1+rho)**(d-1);u=(hi+eps)/(1-rho)**(d-1)
    assert 0<=rho<1 and l>lo*(1-F(1,10**8)) and u<hi*(1+F(1,10**8)),(m,d,float(rho),float(l/lo),float(u/hi),float(gap))
    return [m,d,e+odd,str(lo),str(hi),float(l),float(u)]
def compact(a,n):
    # A(x)/q^n as symmetric Laurent coefficients in exp(i phi).
    assert len(a)<=2*n+2 and not any(a[1::2])
    den=lcm(*(v.denominator for v in a))*4**n
    t=[0]*(2*n+1)
    for j,v in enumerate(a[::2]):
        if v:
            coeff=(v*den)//(4**n)
            t=add(t,mul(pw([1,2,1],j),pw([-1,2,-1],n-j)),coeff)
    assert t==t[::-1]
    return t,den
def finite(m,M,quot):
    # d=4, P(i)=128 i^m. Additional multiples of q do not affect R.
    D=3*m+4
    Q,R=rem(m,4,M,128*[1,0,-1,0][m%4],128*[0,1,0,-1][m%4])
    # Build 1-B and P=(R/q^m) q^(-D) directly as symmetric Laurent arrays.
    z,den=compact(Q,m+1); z=[-v for v in z];z[m+1]+=den
    rho=F(sum(map(abs,z)),den);assert rho<1
    p,S=compact(R,m);p=mul(p,pw([-1,2,-1],D));S*=4**D
    c=F(fac(m)*diff_sum(m,4,0),2**(3*m)*M**(3*m))
    eps=F(sum(map(abs,p)),S)/(1-rho)
    v=p;T=S;k=1;eps*=rho
    while eps>c*F(1,10**7):
        w=mul(v,z);T*=den
        start=(len(w)-len(p))//2
        for i,u in enumerate(p): w[i+start]+=u*(T//S)
        v=w;k+=1;eps*=rho
        assert k<=70
    mid=len(v)//2
    assert v==v[::-1]
    dual=F(2*abs(sum(v[mid+D::2*D])),T)
    tail=F(2*sum(map(abs,v[mid+D:])),T)
    lo=(dual-eps)/(1+rho)**3
    hi=(tail+eps)/(1-rho)**3
    assert 0<lo<=hi<quot
    return [m,M,k,float(rho),float(lo),float(hi),float(hi/lo),float(lo/c),float(hi/c),float(quot/hi),float(quot/lo)]
def save(name,head,records):
    with (HERE/name).open('w',newline='') as f:
        w=csv.writer(f);w.writerow(head.split());w.writerows(records)
def main():
    if not __debug__:raise RuntimeError('Enable assertions')
    p=[checkparity(m,d) for m in range(1,9) for d in range(2,6)]
    save('parity.csv','m d exponent limit_lower_exact limit_upper_exact scaled_lower_at_2m72 scaled_upper_at_2m72',p)
    with (HERE/'joint.csv').open() as f:
        q={(int(t['order']),int(t['reciprocal_h'])):F(t['joint_exact']) for t in csv.DictReader(f)}
    assert len(q)==32
    rows=[finite(m,M,q[m,M]) for M in (32,64,128,256) for m in range(1,9)]
    save('limit.csv','m reciprocal_h terms rho lower upper gap_factor lower_over_asymptotic upper_over_asymptotic quotient_ratio_low quotient_ratio_high',rows)
    print('Parity checks',len(p),'finite bounds',len(rows))
    for M in (32,64,128,256):
        print('h=1/'+str(M),'max certified gap',max(r[6] for r in rows if r[1]==M))
if __name__=='__main__':main()
