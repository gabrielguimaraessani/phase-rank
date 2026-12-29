"""Exact one-factor cancellation on shared coordinates and finite-difference groups."""
from fractions import Fraction as F
from math import comb, factorial, lcm, gcd
from pathlib import Path
import csv

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"


def add(p, q, s=1):
    return [(p[j] if j < len(p) else 0) + s*(q[j] if j < len(q) else 0)
            for j in range(max(len(p),len(q)))]


def mul(p, q):
    z = [0]*(len(p)+len(q)-1)
    for j,u in enumerate(p):
        if u:
            for k,v in enumerate(q):
                z[j+k] += u*v
    return z


def power(p, d):
    out = [1]
    for _ in range(d):
        out = mul(out,p)
    return out


def real_power(r, k, m):
    # Real part of (-i)^m (r(x) - i*k)^8.
    a = [0]*9
    for l in range(9):
        w = [1,0,-1,0][(m+l)%4]
        if w:
            a = add(a,power(r,8-l),comb(8,l)*w*(k**l))
    return a


def half_nonneg(v,depth):
    if min(v) >= 0:
        return 1
    if depth == 0 or min(v[0],v[-1]) < 0:
        raise ArithmeticError("unproved sign")
    n = len(v)-1
    left,right = [v[0]<<n],[v[-1]<<n]
    for j in range(n-1,-1,-1):
        v = [a+b for a,b in zip(v,v[1:])]
        left.append(v[0]<<j)
        right.append(v[-1]<<j)
    return half_nonneg(left,depth-1)+half_nonneg(right[::-1],depth-1)


def nonneg_real(w):
    # W(x) = sum_i v_i x^(2i). Bernstein on s=x^2/(1+x^2).
    assert not any(w[1::2])
    a = w[::2]
    n = len(a)-1
    den = [comb(n,i) for i in range(n+1)]
    scale = lcm(*den)
    return half_nonneg([j*(scale//k) for j,k in zip(a,den)],50)


def B(d,m):
    return factorial(m)*sum(comb(d,l)*2**l*comb(m-1,l-1)
                            for l in range(1,min(d,m)+1))


def example(m,M):
    # h=1/M. All shifts are rational and the input x is centered.
    step=2*M
    num,den=[0],[1]
    for j in range(m+1):
        p=[2*j-m,step]
        q=power(add(mul(p,p),[step**2]),4)
        r=real_power(p,step,m)
        s=(-1)**(m-j)*comb(m,j)
        num=add(mul(num,q),mul(r,den),s)
        den=mul(den,q)
    center=F(num[0],den[0])
    assert 0<center<=F(B(4,m),M**m)
    counts=[nonneg_real(add([x*center.numerator for x in den],num,s*center.denominator))
            for s in [-1,1]]
    return [m,M,2**m,str(F(B(4,m),M**m)),float(center),str(center),
            float(2**m/center),float(center*M**m/B(4,m)),sum(counts)]


def fusion():
    # Nonzero top coefficients cancel on inputs u and -u.
    # p1(u)=u+2, p2(t)=q(t)(1-2t+t^2)-(2-t).
    q=[1,0,1]
    p1=[2,1]
    p2=add(mul(q,[1,-2,1]),[2,-1],-1)
    fused=add(p1,[(-1)**j*v for j,v in enumerate(p2)])
    assert fused==mul(q,[1,2,1])
    assert sum(p1[j]*(-1j)**j for j in range(len(p1))) !=0
    assert sum(p2[j]*(-1j)**j for j in range(len(p2))) !=0
    print("Exact sign-reversal fusion: (1+u)^2/(1+u^2)^3")


def integers(arr):
    # Each binary32 number is represented exactly at this common scale.
    import numpy as np
    assert arr.dtype == np.float32
    return np.array([int(float(v)*2**149) for v in arr.ravel()],dtype=object).reshape(arr.shape)


def slope_check(path):
    import numpy as np
    with np.load(path) as z:
        if "W" in z:
            w=integers(z["W"][:2])
            rank="dense"
        else:
            w=integers(z["A"][:2])@integers(z["B"])
            rank=str(z["A"].shape[1])
        p=integers(z["Q"])
        v=integers(z["V"])
    n=len(p)
    # If two columns were parallel, the determinant on rows 0,1 would vanish.
    bad=0
    for j in range(n):
        assert w[0,j] or w[1,j]
        a,b = [sum((-1)**l*t for l,t in enumerate(p[j,s::2])) for s in [0,1]]
        assert a or b
        assert any(v[j,:])
        for k in range(j):
            if w[0,j]*w[1,k]==w[0,k]*w[1,j]:
                bad+=1
    assert bad==0
    return [path.name,rank,n,n*(n-1)//2,bad]


def save(name,fields,rows):
    with (HERE/name).open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(fields.split())
        writer.writerows(rows)


def main():
    if not __debug__:raise RuntimeError("enable assertions")
    fusion()
    rows=[example(m,M) for M in (32,64,128,256) for m in range(1,9)]
    save("differences.csv","order reciprocal_h independent derivative_upper exact_residual_float exact_residual ratio_independent exact_over_derivative Bernstein_leaves",rows)
    for row in rows:
        if row[1]==64:
            print(row[:5],row[6:])
    tests=[slope_check(path) for path in sorted(DATA.glob("base*.npz"))+sorted((DATA/"low").glob("base*.npz"))]
    assert len(tests)==80 and sum(t[2] for t in tests)==5888
    save("slopes.csv","filename map units pairs zero_determinants",tests)
    print("All exact slope checks passed",len(tests),sum(t[3] for t in tests),"pairs")


if __name__=="__main__":main()
