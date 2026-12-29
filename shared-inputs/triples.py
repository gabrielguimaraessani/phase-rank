"""Output obstruction for any three changed units with nonconstant affine inputs.
V is fixed. It even applies when the three input directions are identical.
All ratio bounds are rounded down in units of 1/10000 using integer arithmetic.
"""
from common import *
from fractions import Fraction as F
from math import isqrt,comb
from itertools import combinations
import csv
def bound(tag):
    z=load(tag)
    den=max(float(t).as_integer_ratio()[1] for t in z['V'].flat)
    v=[[int(x*den) for x in row] for row in z['V']]
    assert all(F(v[i][j],den)==F(x) for i,row in enumerate(z['V']) for j,x in enumerate(row))
    n=len(v);assert all(len(row)==10 for row in v)
    g=[[sum(x*y for x,y in zip(a,b)) for b in v] for a in v]
    r=[]
    for q in z['Q']:
        a,b=[sum((-1)**k*F(x) for k,x in enumerate(q[j::2])) for j in (0,1)]
        r2=(a*a+b*b)*2**120/(128**2)
        x=isqrt(int(r2));assert 0<x*x<=r2<(x+1)**2
        r.append(x)
    upper=[[abs(t)*(s+1) for t in row] for row,s in zip(v,r)]
    rr=[s*s for s in r]
    vals=[];mn=10001
    for i,j,k in combinations(range(n),3):
        a,b,c=g[i][i],g[j][j],g[k][k]
        d,e,f=g[i][j],g[i][k],g[j][k]
        p,q,s=b*c-f*f,a*c-e*e,a*b-d*d
        D=a*p-d*(c*d-e*f)+e*(d*f-b*e)
        assert D>0 and min(p,q,s)>0
        C=max(x+y+z for x,y,z in zip(upper[i],upper[j],upper[k]))
        u=max(rr[i]*D//p,rr[j]*D//q,rr[k]*D//s)
        h=isqrt((10000000*u)//(C*C))
        assert 0<h<=10000
        if h<mn:mn=h;which=(i,j,k)
        vals.append(h)
    assert len(vals)==comb(n,3)
    return [tag,n,*which],vals
if __name__=='__main__':
    assert __debug__
    allvals=[]
    with open(R/'triples.csv','w') as fp:
        w=csv.writer(fp)
        w.writerow('model width i j k triples min_basis_points lower_median_basis_points above_10pct above_15pct above_20pct'.split())
        for tag in names+['Pooled']:
            if tag=='Pooled':x=['Pooled','','','',''];v=allvals
            else:x,v=bound(tag);allvals.extend(v)
            v.sort()
            rec=x+[len(v),v[0],v[(len(v)-1)//2]]+[sum(i>=m for i in v) for m in (1000,1500,2000)]
            w.writerow(rec)
            print(rec,flush=True)
