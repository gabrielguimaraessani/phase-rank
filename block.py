"""Optimal uniform logit cost on independent hidden coordinates. Dyadic checks with integer upper bounds."""
from shared import *
from fractions import Fraction as F
from math import isqrt,comb
from scipy.optimize import linprog,milp,Bounds,LinearConstraint
import json,sys
B=1<<80
def exact(row):
    p=[F(float(v)) for v in row]
    a,b=[sum((-1)**k*x for k,x in enumerate(p[j::2])) for j in (0,1)]
    # Re[conj(P(i)) (x-i)^8]/128
    h=[comb(8,k)*[a,b,-a,-b][k%4]/128 for k in range(9)]
    # Real part of (a-ib)*(-i)^(8-k). With k=1 the factor is i.
    gamma=-a/128
    z=[v-w-gamma*r for v,w,r in zip(p+[0],h,[1,0,4,0,6,0,4,0,1])]
    u=[]
    for j in range(6):u.append(z[j]-(u[j-2] if j>=2 else 0))
    assert z==[i+j for i,j in zip(u+[0,0],[0,0]+u)]+[0]
    rad=(a*a+b*b)/(128**2)
    n=isqrt((rad.numerator*B**2)//rad.denominator)
    assert F(n*n,B**2)<=rad<F((n+1)**2,B**2)
    assert (n+1)*50<B or n*50>B
    return (gamma,u,n)
def scaled(z):
    p=[exact(a) for a in z['Q']]
    # V exact binary32 values, common scale
    rat=[[F(float(t)) for t in u] for u in z['V']]
    L=max(t.denominator for row in rat for t in row)
    V=np.array([[int(u*L) for u in row] for row in rat],dtype=object)
    lo=np.array([n for _,_,n in p],dtype=object)
    low=abs(V).T*lo;up=abs(V).T*(lo+1)
    return p,low,up,L*B
def solve(z,tau):
    p,low,up,T=scaled(z);w=len(p);C=np.array(low,dtype=float)/float(T);b=float(tau)
    lp=linprog(-np.ones(w),A_ub=C,b_ub=np.full(10,b),bounds=(0,1),method='highs')
    y=np.maximum(0,-lp.ineqlin.marginals)
    sol=milp(-np.ones(w),integrality=np.ones(w),bounds=Bounds(0,1),constraints=LinearConstraint(C,0,b-1e-11),options={'time_limit':1.5})
    assert sol.x is not None
    return dict(keep_small=np.where(sol.x>.5)[0].tolist(),dual=list(map(float,y)))
def check(tag,z,tau,item):
    p,low,up,T=scaled(z);w=len(p);g=item['keep_small']
    assert g==sorted(set(g)) and 0<=min(g)<=max(g)<w
    sums=up[:,g].sum(1);bound=max(sums);assert bound*tau.denominator<=T*tau.numerator
    dual=[F(v) for v in item['dual']];assert len(dual)==10 and min(dual)>=0
    # Any y>=0 gives count <= tau sum(y)+sum_j (1 - (y^T C)_j)_+.
    cap=tau*sum(dual)+sum(max(0,1-sum(y*v for y,v in zip(dual,col))/T) for col in low.T)
    assert len(g)<=int(cap)<=w
    scalar=[i for i,(_,_,n) in enumerate(p) if 50*(n+1)<B]
    scalar_bound=F(int(up[:,scalar].sum(1).max()),T)
    scalar_floor=F(int(low[:,scalar].sum(1).max()),T)
    coeff=np.array([[float(t) for t in p[j][1]] for j in g])
    gamma=np.array([float(p[j][0]) for j in g])
    x=split()[0][2]
    t=(x@z['W']+z['b'])*.5
    h=np.polynomial.polynomial.polyval(t,z['Q'].T,tensor=False)/(1+t*t)**4
    h[:,g]=np.polynomial.polynomial.polyval(t[:,g],coeff.T,tensor=False)/(1+t[:,g]**2)**3
    y=h@z['V']+(z['d']+gamma@z['V'][g]);o=base(x,z)
    observed=abs(y-o).max()
    assert observed<float(F(int(bound),T))+1e-10
    return [tag,float(tau),w,len(scalar),float(scalar_floor),float(scalar_bound),len(g),int(cap),float(F(int(bound),T)),observed,sum(o.argmax(1)!=y.argmax(1))]
def main():
    path=R/'block.json';ck='--check' in sys.argv
    tab=json.loads(path.read_text()) if ck else {}
    out=[]
    for name in sorted(D.glob('base*.npz')):
        z=get(name.stem)
        for tau in (F(1,50),F(1,10)):
            tag=name.stem+'_'+str(tau.denominator)
            if not ck:tab[tag]=solve(z,tau)
            out.append(check(name.stem,z,tau,tab[tag]))
    if not ck:path.write_text(json.dumps(tab))
    df=pd.DataFrame(out,columns='model budget width scalar_no scalar_min scalar_max count upper worst observed changes'.split())
    df.to_csv(R/'block.csv',index=False)
    print(df.groupby('budget').agg({'count':'sum','upper':'sum','scalar_no':'sum','scalar_max':'max','worst':'max','observed':'max','changes':'sum'}))
    print((df['count']==df.upper).sum())
if __name__=='__main__':main()
