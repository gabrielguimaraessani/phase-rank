"""Independent coefficient identities, test-set replay and tables for the research note."""
from common import *
from fractions import Fraction as F
from math import comb
import pandas as pd
assert __debug__
assert np.array_equal(np.sort(np.r_[FIT,VAL,TEST]),np.arange(len(X)))
btab=pd.read_csv(D/'bias.csv',dtype=str).set_index(['model','unit'])
counts=0
for tag in names:
    z=load(tag);counts+=sum(a.size for a in z.values())
    for r in [8,16,24]:
        q=load(tag,r)
        for k in ['V','Q']:
            assert np.array_equal(q[k],z[k])
    for j,row in enumerate(z['Q']):
        p=[F(float(x)) for x in row]+[0]
        T=btab.loc[tag,str(j)]
        g=F(T.bias);u=[F(T['u'+str(i)]) for i in range(6)]
        a,b=[sum((-1)**k*x for k,x in enumerate(p[l::2])) for l in [0,1]]
        assert g==-a/128
        for l in range(9):
            v=(u[l] if l<6 else 0)+(u[l-2] if 2<=l<8 else 0)
            v+=g*([1,0,4,0,6,0,4,0,1][l])
            v+=comb(8,l)*[a,b,-a,-b][l%4]/128
            assert v==p[l]
assert counts==122376 and len(btab)==1472
print('Exact identities and frozen weights OK',counts)
t=pd.read_csv(R/'transfer.csv')
saved=json.loads((R/'coefficients.json').read_text())
noisy=np.clip(X[TEST]+np.random.default_rng(450).uniform(-.10,.10,X[TEST].shape),0,1)
x=np.vstack([X[TEST],noisy])
for (tag,r),g in t.groupby(['model','rank']):
    z=load(tag,r);w,b,v,C=common(z)
    a=x@w+b
    base=sum(a**k*z['Q'][:,k] for k in range(8))/(1+a*a)**4@v+z['d']
    theta=2*np.arctan(a)+np.pi
    for row in g.itertuples():
        den=round(1/row.budget);f=saved[tag+'_'+str(r)+'_'+str(den)][row.kind]
        ids=f['ids'];cf=np.array(f['coef']).reshape(-1,6)
        assert len(ids)==row.n and len(set(ids))==len(ids)
        h=theta[:,ids]
        delta=np.cos(4*h)*C[ids].real-np.sin(4*h)*C[ids].imag
        for k in range(1,4):
            delta-=np.cos(k*h)*cf[:,2*k-2]+np.sin(k*h)*cf[:,2*k-1]
        err=delta@v[ids]-f['shift']
        for sl,n in [(slice(0,len(TEST)),'test_'),(slice(len(TEST),None),'noise_')]:
            e=err[sl];out=base[sl]
            assert abs((e**2).mean()-getattr(row,n+'mse'))<1e-12
            assert abs(abs(e).max()-getattr(row,n+'max'))<1e-10
            assert (abs(e).max(1)>row.budget).sum()==getattr(row,n+'above')
            assert ((out-e).argmax(1)!=out.argmax(1)).sum()==getattr(row,n+'flips')
assert len(t)==240
print('Test and stress records independently replayed',len(t))
l=pd.read_csv(P/'ridges/limit.csv').rename(columns={'m':'order'})
h=pd.read_csv(P/'ridges/allpass.csv')
v=l.merge(h,on=['order','reciprocal_h'])
assert len(v)==24 and (np.maximum(v.lower_x,v.lower_y)<=np.minimum(v.upper_x,v.upper_y)).all()
s=pd.read_csv(P/'ridges/slopes.csv')
print('Intersection and pair checks',len(v),s.pairs.sum())
assert s.zero_determinants.sum()==0
p=pd.read_csv(R/'checked.csv')
print(p.groupby(['rank','budget'])[['previous','box','joint','separated_impossible']].sum())
