"""Check an exact Chebyshev formula and robust eight-sample certificates. No search library required."""
from fractions import Fraction as F
from math import isqrt
from itertools import product
from pathlib import Path
import csv
import numpy as np
HERE=Path(__file__).resolve().parent
DATA=HERE.parent/'data'
if not __debug__:raise RuntimeError("Enable assertions")

def collision():
    def op(pair,x,y):
        a,b=pair
        assert 1+a*x+b*x*y
        z=(y-x)/(1+a*x+b*x*y)
        assert all(1+a*w+b*w*w for w in (x,y,z))
        assert 1-b*x*z and (x+z+a*x*z)/(1-b*x*z)==y
        return z
    def fw(pair,x,w):
        a,b=pair
        assert 1-b*x*w
        y=(x+w+a*x*w)/(1-b*x*w)
        assert op(pair,x,y)==w
        return y
    prefix=list(map(F,['-3/2','-11/7',-2,-1,0,1,2,'11/7','3/2']))
    records=[('10/33 -5/11 -56/33 29/99 -282086/143781 6567793/4744773',
              '11/81 3/7 143781/87121 1125/541'),
             ('-10/33 -5/11 -76/33 89/99 -293038/143781 6929209/4744773',
              '-11/59 -3 143781/92597 375/307')]
    out=[]
    for k,(coeff,witness) in enumerate(records):
        v=list(map(F,coeff.split()));y,z,c,end=map(F,witness.split())
        pq=[v[i:i+2] for i in (0,2,4)]
        x=prefix[0];row=[x]
        for j in range(9):
            x,y,z=fw(pq[0],x,y),fw(pq[1],y,z),fw(pq[2],z,c)
            row.append(x)
        assert row==prefix+[end]
        r=row
        for pair in pq:r=[op(pair,a,b) for a,b in zip(r,r[1:])]
        assert r==[c]*7
        out.append(row)
    assert abs(out[0][-1]-out[1][-1])/2==F(71250,166087)
    save('collision.csv',['index','chain_A','chain_B'],[[i,a,b] for i,(a,b) in enumerate(zip(*out))])

# Directed fixed-point intervals with scale S. Exact integer computation throughout.
S=1<<106
class I:
    __slots__=('l','u')
    def __init__(self,l,u):
        assert type(l)==type(u)==int and l<=u
        self.l=l;self.u=u
    def __add__(a,b):
        b=iv(b);return I(a.l+b.l,a.u+b.u)
    __radd__=__add__
    def __neg__(a):return I(-a.u,-a.l)
    def __sub__(a,b):return a+-iv(b)
    def __rsub__(a,b):return iv(b)+-a
    def __mul__(a,b):
        b=iv(b);s=(a.l*b.l,a.l*b.u,a.u*b.l,a.u*b.u)
        return I(min(s)//S,-(-max(s)//S))
    __rmul__=__mul__
    def __truediv__(a,b):
        b=iv(b)
        if b.u<0:return (-a)/(-b)
        assert b.l>0
        return a*I(S*S//b.u,-(-S*S//b.l))
    def __rtruediv__(a,b):return iv(b)/a
    def __pow__(a,n):
        assert n>=0 and type(n)==int
        if n==0:return iv(1)
        if n==1:return a
        h=a**(n//2);m=h*h
        if h.l<=0<=h.u:m=I(0,m.u)
        return m*a if n%2 else m
    def __abs__(a):
        if a.l>=0:return a
        if a.u<=0:return -a
        return I(0,max(a.u,-a.l))
    def sqrt(a):
        assert a.l>=0
        return I(isqrt(a.l*S),1+isqrt(a.u*S))
    def mid(a):return (a.l+a.u)/(2*S)
def iv(a):
    if isinstance(a,I):return a
    if type(a)==int:return I(a*S,a*S)
    v=F(a)*S
    return I(v.numerator//v.denominator,-(-v.numerator//v.denominator))
def reduce4(a,b):
    # Real and imaginary parts of P(-i)/128. The sign convention for b is immaterial.
    r=(a**2+b**2).sqrt()
    if r.l==0:return I(0,2*r.u)
    cs=(((1+abs(a)/r)/2).sqrt()+1)/2
    return r*((1+cs.sqrt())/(1+COS8))**4
COS8=((1+iv(F(1,2)).sqrt())/2).sqrt()
def sample_roots():
    # Positive roots of Im(x+i)^9. The eight sign brackets exhaust the degree.
    def h(s):
        return 9*s**8-84*s**6*S**2+126*s**4*S**4-36*s**2*S**6+S**8
    roots=[]
    for j,k in [(17,18),(57,58),(119,120),(274,275)]:
        a=j*S//100;b=k*S//100;sign=h(a)
        assert sign*h(b)<0
        while b-a>1:
            c=(a+b)//2
            if h(c)*sign>0:a=c
            else:b=c
        assert h(a)*h(b)<0
        roots.append(I(a,b))
    return roots
def grid(pos):
    v=[iv(x) for x in pos]
    assert len(v)==4 and v[0].l>0 and all(a.u<b.l for a,b in zip(v,v[1:]))
    return [-x for x in v[::-1]]+v
def weights(X):
    # P(-i)/128 = sum_j W_j f(x_j) by polynomial Lagrange interpolation.
    g=iv(1)
    for x in X[:4]:g=g*(1+x**2)
    result=[]
    for x in X:
        d=iv(1)
        for y in X:
            if y is not x:d=d*(x-y)
        t=g*(1+x**2)**3/(128*d)
        result.append((-x*t,t))
    return result
def reduce_samples(w,v):
    a=sum(z*p for z,(p,q) in zip(v,w));b=sum(z*q for z,(p,q) in zip(v,w))
    return reduce4(a,b)
def gain(w):
    values=[reduce_samples(w,z) for z in product((-1,1),repeat=8)]
    return I(max(v.l for v in values),max(v.u for v in values))
def polygons(w):
    # Orient generators upward. Their angles strictly increase with the sorted nodes.
    edges=[(-p,-q) if q.u<0 else (p,q) for p,q in w]
    assert all(q.l>0 for p,q in edges)
    a=-sum(p for p,q in edges);b=-sum(q for p,q in edges)
    verts=[]
    for s in (1,-1):
        for p,q in edges:
            verts.append((a,b))
            a=a+2*s*p;b=b+2*s*q
    return verts

def sharpen(w,L,v,est,poly,gain):
    # Called only on uncertain scores. A zero decision exhibits opposite witnesses.
    assert est.l*50>S or est.u*50<S
    a=sum(z*p for z,(p,q) in zip(v,w));b=sum(z*q for z,(p,q) in zip(v,w))
    pts=[(a+p/L,b+q/L) for p,q in poly]
    ts=[reduce4(x,y) for x,y in pts]
    if max(t.u for t in ts)*50<S:return 1
    assert max(t.l for t in ts)*50>S
    if est.u*50<S or min(t.u for t in ts)*50<S:return 0
    # Origin outside the translated polygon. Its norm minimum is on the boundary.
    assert est.l*L>gain.u
    def away(x,y,depth=0):
        assert depth<75
        u=(x[0]+y[0])/2;v=(x[1]+y[1])/2
        e=reduce4(u,v)
        if e.u*50<S:return False
        radius=reduce4((x[0]-y[0])/2,(x[1]-y[1])/2)
        if (e.l-radius.u)*50>S:return True
        return away(x,(u,v),depth+1) and away((u,v),y,depth+1)
    return -1 if all(away(pts[j-1],pts[j]) for j in range(len(pts))) else 0

def image(P,X):
    values=[]
    for x in X:
        s=iv(0)
        for c in reversed(P):s=s*x+c
        values.append(s/(1+x**2)**4)
    return values
def measurements(values,L):
    # step size 2/L, ties toward +infinity, with exact interval tests
    counts=[]
    for x in values:
        u=(x.l*L+S)//(2*S);v=(x.u*L+S)//(2*S)
        assert u==v,(L,x.mid(),u,v)
        counts.append(iv(F(2*u,L)))
    return counts
def save(path,head,rows):
    with (HERE/path).open('w',newline='') as f:
        c=csv.writer(f);c.writerow(head);c.writerows(rows)
def main():
    collision()
    gridset={'uniform_2':grid([F(j,7) for j in (2,6,10,14)]),
             'previous_2':grid([F(j,10**6) for j in (163138,524424,1018911,1798534)]),
             'tuned_2':grid([F(j,10**6) for j in (178932,594931,1217990,2000000)]),
             'cyclic':grid(sample_roots()),
             'tuned_real':grid([F(j,10**6) for j in (178172,584463,1183110,3027077)])}
    with (DATA/'old_states.csv').open() as f:truth=[int(r['AAA']) for r in csv.DictReader(f)]
    rows=[];exact=[]
    for path in sorted(DATA.glob('base_*.npz')):
        with np.load(path) as z:Q=z['Q']
        assert Q.dtype==np.float32
        for j,p in enumerate(Q):
            p=[iv(float(x)) for x in p]
            a=(p[0]-p[2]+p[4]-p[6])/128
            b=(-p[1]+p[3]-p[5]+p[7])/128
            e=reduce4(a,b)
            assert e.u-e.l<10**12
            assert e.u*50<S or e.l*50>S
            assert (e.u*50<S)==truth[len(rows)]
            rows.append((p,e))
            exact.append([path.stem,j,a.mid(),b.mid(),e.mid(),e.l,e.u,int(e.u*50<S)])
    assert len(rows)==len(truth)==1472 and sum(truth)==520
    save('analytic.csv','bank unit re_c im_c error err_lo_scaled err_hi_scaled accepted'.split(),exact)
    summary=[];nodes=[]
    for name,X in gridset.items():
        w=weights(X);B=gain(w);poly=polygons(w)
        assert B.u-B.l<10**10
        for i,x in enumerate(X):nodes.append([name,i,x.mid(),x.l,x.u,B.l,B.u])
        ys=[image(p,X) for p,e in rows]
        for (p,e),y in zip(rows,ys):
            t=reduce_samples(w,y)
            assert e.l<=t.u and t.l<=e.u
        for b in (9,12,16,20,26):
            L=2**b;ok=no=ca=cn=0;gaps=[]
            for (p,e),y in zip(rows,ys):
                m=measurements(y,L);est=reduce_samples(w,m)
                assert est.l*L-B.u<=e.u*L and est.u*L+B.u>=e.l*L
                if (est.u*L+B.u)*50<S*L:
                    assert e.u*50<S;ok+=1
                elif (est.l*L-B.u)*50>S*L:
                    assert e.l*50>S;no+=1
                else:
                    flag=sharpen(w,L,m,est,poly,B)
                    if flag==1:assert e.u*50<S;ca+=1
                    if flag==-1:assert e.l*50>S;cn+=1
                gaps.append(abs(e.mid()-est.mid()))
            summary.append([name,b,B.mid(),ok,no,ok+no,len(rows)-ok-no,np.median(gaps),max(gaps),ok+ca,no+cn,ok+no+ca+cn,len(rows)-ok-no-ca-cn])
            print(name,b,round(B.mid(),8),ok,no,ok+no,ca,cn,ok+no+ca+cn)
    save('sampling.csv','design bits gain accepted excluded settled unresolved median_abs_change maximum_abs_change tight_accepted tight_excluded tight_settled tight_ambiguous'.split(),summary)
    save('nodes.csv','design j x x_lo_scaled x_hi_scaled gain_lo_scaled gain_hi_scaled'.split(),nodes)
    print('Collision, analytic scores and sample bounds passed')
if __name__=='__main__':main()
