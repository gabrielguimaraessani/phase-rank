"""Integer polynomial witnesses for simultaneous refitting in coalescing ridge groups."""
from ridges import HERE, F, comb, add, mul, power, nonneg_real, save, example
import numpy as np


def divrem(n,d):
    assert d[-1]==1 and len(n)>=len(d)-1
    r=n.copy()
    q=[0]*(len(n)-len(d)+1)
    for j in range(len(q)-1,-1,-1):
        q[j]=r.pop()
        for k,v in enumerate(d[:-1]):
            r[j+k]-=q[j]*v
    return q,r


def solve(cols, rhs):
    n=len(rhs)
    A=[[F(x) for x in row] for row in zip(*(cols+[rhs]))]
    assert len(A)==n and len(cols)==n
    for k in range(n):
        j=next(j for j in range(k,n) if A[j][k])
        A[k],A[j]=A[j],A[k]
        A[k]=[u/A[k][k] for u in A[k]]
        for i in range(n):
            if i!=k:
                A[i]=[v-A[i][k]*u for u,v in zip(A[k],A[i])]
    return [row[-1] for row in A]


def joint(m,M):
    # y = k*x, t_j=(y+2j-m)/k with k=2*M
    k=2*M
    A=[1,0,-1,0][m%4]
    B=[0,-1,0,1][m%4]
    N,Q=[0],[1]
    terms=[]
    for j in range(m+1):
        w=(-1)**(m-j)*comb(m,j)
        p=[2*j-m,1]
        q=add(mul(p,p),[k**2])
        top=add([128*A*k**8],p,-128*B*k**7)
        if j==0:top=add(top,q,k**6)
        N=add(mul(N,power(q,4)),mul(top,power(Q,4)),w)
        Q=mul(Q,q)
        terms.append((w,p,q))
    U,R=divrem(N,Q)
    assert add(mul(Q,U),R)==N
    assert all(c==0 for c in R[1::2])
    den=power(Q,4)
    err=F(abs(R[0]),den[0])
    assert 0<err<1
    # Evaluate at y=0 and check plus/minus signs on all reals.
    leaves=0
    for s in [1,-1]:
        cert=add([c*err.numerator for c in den],R,s*err.denominator)
        leaves+=nonneg_real([c*k**j for j,c in enumerate(cert)])
    # Recover each individual strictly proper numerator from the fused quotient.
    check=[0]
    coeff=[]
    for j,(w,p,q) in enumerate(terms):
        J,rem=divrem(Q,q)
        assert not any(rem)
        D=power(q,3)
        L=power(J,3)
        cols=[divrem([0]*l+L,D)[1] for l in range(6)]
        r=solve(cols,divrem(U,D)[1])
        check=add(check,mul(r,L))
        c=[0]*6
        for l,v in enumerate(r):c=add(c,power([-p[0],k],l),v/F(w*k**6))
        # Direct re-substitution at all coefficients.
        t=[0]*6
        for l,v in enumerate(c):t=add(t,power(p,l),v*w*k**(6-l))
        assert t==r
        coeff.append([m,M,j,w,*map(str,c)])
    assert not any(add(check,U,-1))
    r0=F(example(m,M)[5])
    ratio=float(r0/err)
    maxcoef=max(abs(F(c)) for row in coeff for c in row[4:])
    # Fused form with denominator product_j (1+t_j^2)^3, exact in this test.
    degree=6*(m+1)
    a=[F(v,k**(degree-l)) for l,v in enumerate(U)]
    b=[F(v,k**(degree-l)) for l,v in enumerate(power(Q,3))]
    assert not any(a[degree:])
    a=a[:degree]
    a += [F(0)]*(degree-len(a))
    assert len(a)==degree and len(b)==degree+1
    assert not any(b[1::2]) and min(b[::2])>0
    def rounded(v):return F(float(np.float32(float(v))))
    eps=[abs(v-rounded(v)) for v in a]+[F(0)]*3
    round_bound=max((eps[j]+(eps[j-1]+eps[j+1])/2)/b[j] for j in range(0,degree+1,2))
    # Witness against storing individual coefficients in binary32 but evaluating in reals.
    def individual(t):
        val=F(0)
        for j,row in enumerate(coeff):
            x=t+F(2*j-m,k)
            w=row[3]
            source=(128*(A-B*x)+(1+x*x if j==0 else 0))/(1+x*x)**4
            approx=sum(rounded(F(v))*x**l for l,v in enumerate(row[4:]))/(1+x*x)**3
            val+=w*(source-approx)
        return abs(val)
    low=max(individual(F(i,8)) for i in range(-8,9))
    return [m,M,2**m,float(r0),float(err),str(err),ratio,float(maxcoef),leaves,float(err+round_bound),float(low)],coeff,[m,M,*[str(v) for v in a]]


def main():
    if not __debug__:raise RuntimeError("Enable assertions.")
    scores=[]
    co=[];fused=[]
    for M in [32,64,128,256]:
        for m in range(1,9):
            row,q,u=joint(m,M);fused.extend([[m,M,j,v] for j,v in enumerate(u[2:])])
            scores.append(row)
            co.extend(q)
            if M==64:print(row[:5],row[6:8],row[-2:])
    save("joint.csv","order reciprocal_h independent harmonic joint_float joint_exact harmonic_over_joint maximum_abs_coef Bernstein_leaves fused_FP32_coeff_upper separate_FP32_coeff_lower",scores)
    save("fused.csv","order reciprocal_h degree coefficient",fused)
    save("joint_coefficients.csv","order reciprocal_h unit weight u0 u1 u2 u3 u4 u5",co)


if __name__=="__main__":main()
