"""Exact rank-floor checks via elementary integer arithmetic and a modular rank witness."""
import json,csv
from pathlib import Path
from math import isqrt
from fractions import Fraction as F
import numpy as np
HERE=Path(__file__).resolve().parent
D=HERE.parent/'data'
RANKS=(8,16,24,64)
P=1000003
# Row scales are powers of two, invertible for the chosen odd prime.
def mod(a,p=P):
    f=a.astype(float)
    assert np.isfinite(f).all()
    out=np.empty(a.shape,dtype='int64')
    for j in range(len(a)):
        a1=[float(x).as_integer_ratio() for x in f[j]]
        scale=max(t[1] for t in a1)
        out[j]=[(v*(scale//w))%p for v,w in a1]
    return out
def clear(m,t,p=P):
    # Gauss-Jordan on selected columns. Remaining rows represent the quotient.
    assert len(t)<=m.shape[0] and len(set(t))==len(t)
    m=m.copy()
    for h,j in enumerate(t):
        a=np.flatnonzero(m[h:,j])
        assert len(a),(h,j,t)
        i=h+a[0]
        if i!=h:m[[h,i]]=m[[i,h]]
        pivot=m[h]*pow(int(m[h,j]),-1,p)%p
        m[h+1:]=(m[h+1:]-m[h+1:,j,None]*pivot)%p
    return m[len(t):]
def flat(m,t):
    left=np.ones(m.shape[1],bool)
    left[list(t)]=False
    return bool(np.all(np.any(clear(m,t)[:,left]!=0,axis=0)))
def allone(m,t):
    # One block elimination suffices to verify flatness of all immediate enlargements.
    out=clear(m,t)
    assert out.shape[0]>=2
    seen=set()
    for j in sorted(set(range(m.shape[1]))-set(t)):
        u=out[:,j];k=np.flatnonzero(u);assert len(k)
        r=tuple(u*pow(int(u[k[0]]),-1,P)%P)
        assert r not in seen
        seen.add(r)
def weights(z):
    rows=[]
    for v,q in zip(z['V'],z['Q']):
        a,b=[sum((-1)**k*F(float(x)) for k,x in enumerate(q[j::2])) for j in (0,1)]
        square=(a*a+b*b)/(128**2)
        s=1<<128
        n=isqrt((square.numerator*s*s)//square.denominator)
        assert F(n*n,s*s)<=square<F((n+1)**2,s*s)
        rows.append([abs(F(float(x)))*F(n,s) for x in v])
    return list(zip(*rows))
def witnesses(C,order,l):
    best=None
    for k,row in enumerate(C):
        t=tuple(sorted(order,key=lambda j:-row[j])[:l])
        v=sum(row[j] for j in t)
        if best is None or v>best[0]:best=(v,k,t)
    return best
def proofcost(C,T):
    return max(sum(v[j] for j in T) for v in C)
def solve():
    old=json.loads((D/'block.json').read_text())
    results=[];detail=[]
    for fn in sorted(D.glob('base*.npz')):
        name=fn.stem
        with np.load(fn) as f:z=dict(f)
        C=weights(z)
        N=len(z['b'])
        for rank in RANKS:
            if rank==64:
                m=mod(z['W']);r=min(64,N);label='dense'
            else:
                with np.load(D/'low'/(name+'_data'+str(rank)+'.npz')) as f:
                    assert np.array_equal(f['V'],z['V']) and np.array_equal(f['Q'],z['Q'])
                    clear(mod(f['A']),range(rank))
                    m=mod(f['B'])
                r=rank;label=str(rank)
            clear(m,range(r))
            for den in (50,10):
                tau=F(1,den)
                S=tuple(old[name+'_'+str(den)]['keep_small'])
                b=proofcost(C,S);full=(len(S)<=r)
                assert b<tau
                if full:
                    clear(m,S)
                    lower=b
                else:
                    lower,k,T=witnesses(C,S,r-1)
                    assert flat(m,T)
                additions=strong=zero=0
                if len(S)+1<r:allone(m,S)
                for j in sorted(set(range(N))-set(S)):
                    O=S+(j,)
                    u=proofcost(C,O);assert u>tau
                    additions+=1
                    val,k,T=witnesses(C,O,r-1)
                    if len(O)>=r:assert flat(m,T)
                    if val>tau:strong+=1
                    if len(O)<=r:
                        if len(O)==r:clear(m,O)
                        zero+=1
                    elif val>tau:zero+=1
                    detail.append([name,label,den,j,' '.join(map(str,T)),k,float(val),float(u),int(val>tau)])
                results.append([name,label,den,r,len(S),float(lower),float(b),int(full),additions,strong,zero])
    with (HERE/'extensions.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow('model map budget_den added floor_witness output floor displayed_independent_cost excludes_all_supersets'.split());w.writerows(detail)
    with (HERE/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow('model map budget_den rank size floor displayed_independent_cost exact_for_selected additions excludes_all_supersets excludes_extension'.split());w.writerows(results)
    for den in (50,10):
        for rank in ['dense','24','16','8']:
            t=[a for a in results if a[1]==rank and a[2]==den]
            print(rank,den,'selected exact',sum(a[7] for a in t),'extensions ruled out',sum(a[9] for a in t),'of',sum(a[8] for a in t),'banks closed locally',sum(a[8]==a[9] for a in t))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    assert all(P%p for p in range(2,isqrt(P)+1))
    solve()
