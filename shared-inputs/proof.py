"""Integer-only certificate decisions for coupled and separated neighborhoods.
Floating-point columns in exported CSVs are display approximations.
"""
from common import *
from math import isqrt
from fractions import Fraction as F
import ctypes as ct,sys,time,pandas as pd
S=1<<40;J=1<<26;B=1<<30;L=1<<23
ii=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
grid=ct.CDLL(str(P/'grid.so')).grid
grid.argtypes=[ct.c_int,ct.c_int,ct.c_int]+[ii]*5;grid.restype=None
def exact(a):
    return np.vectorize(lambda v:F(float(v)),otypes=[object])(a)
def quant(a,s):
    t=np.vectorize(lambda v:round(v*s),otypes=[np.int64])(a)
    assert all(abs(x*s-int(y))<=F(1,2) for x,y in zip(a.ravel(),t.ravel()))
    return t
def ceilfrac(a):return -(-a.numerator//a.denominator)
def weights(z,half):
    if 'W' in z:w=exact(z['W'])/2;b=exact(z['b'])/2
    else:w=exact(z['A'])@exact(z['B']);b=exact(z['b'])
    W=quant(w,B);bb=quant(b,B)
    V=quant(exact(z['V']),J)
    p=exact(z['Q'])
    a=(p[:,0]-p[:,2]+p[:,4]-p[:,6])/128
    b=(-p[:,1]+p[:,3]-p[:,5]+p[:,7])/128
    v=quant(a,S);u=quant(b,S)
    assert max(abs(W).max(),abs(bb).max())<4*B and abs(V).max()<=4*J
    assert max(a*a+b*b)<F(1,100)
    radius=np.array([isqrt(sum(int(j)**2 for j in row))+1 for row in W.T],np.int64)
    assert (radius>0).all() and radius.max()<16*B
    # r upper bound in units 1/S
    rc=[isqrt(int((aa*aa+bb*bb)*S*S))+1 for aa,bb in zip(a,b)]
    # chord interpolation error for 32 intervals. 32*r*rho^2/32^2.
    pad=np.array([ceilfrac(F(int(rr)*int(j)**2*J,32*S*(16*B)**2*(half//16)**2)) for rr,j in zip(rc,radius)],np.int64)
    return W,bb,V,v,u,radius,pad
def make(z,x,half=16):
    W,b,V,a,c,rho,pad=weights(z,half)
    bits=(x*16).astype(np.int64);assert np.array_equal(bits,x*16) and bits.min()>=0 and bits.max()<=16
    t=np.ascontiguousarray(bits@W+16*b)
    N,n=t.shape;assert n<=128
    out=np.empty((N,n,5),np.int64)
    grid(N,n,half,t,rho,a,c,out)
    assert np.abs(out[:,:,:2]).max()<J//8 and np.abs(out[:,:,2:4]).max()<J
    return W,V,out,pad
def bound(inp,ids):
    W,V,out,pad=inp
    ix=np.array(ids,dtype=int);v=V[ix];w=W[:,ix];n=len(ix)
    lo,hi,mn,mx,sl=[np.ascontiguousarray(a) for a in out[:,ix,:].transpose(2,0,1)]
    vp=np.maximum(v,0);vm=np.minimum(v,0)
    high=hi@vp+lo@vm;low=lo@vp+hi@vm
    high2=mx@vp+mn@vm;low2=mn@vp+mx@vm
    assert n<=128 and abs(sl).max()<2*J and abs(v).max()<=4*J
    # Include grid evaluation, coordinate rounding and interpolation.
    # See METHODS.md for the separate product and norm allowances.
    slack=(pad[ix]+5)@abs(v)+4*n*J
    # Lower bound for a separated box, accounting for rounding of center, radius, value and weight.
    small=(4*abs(v)).sum(0)+n*J
    lb=(high.max(0)-low.min(0)-2*small).max()
    top=(high.max(0)-low.min(0)+2*slack).max()
    U=[];b=[]
    for k in range(v.shape[1]):
        # Use the uncoupled bound where it already suffices.
        Fq=(sl*v[:,k])//J
        # Verify signed int64 matrix products do not overflow before evaluating them.
        peak=sum(int(x)*int(y) for x,y in zip(abs(Fq).max(0),abs(w).max(0)))
        assert peak<2**63
        gg=(Fq@w.T)//(J*B//L)
        assert abs(gg).max()<2**28
        ss=(gg*gg).sum(1)
        # sqrt is merely a proposal. Only the exact integer post-test is relied on.
        root=np.sqrt(ss).astype(np.int64)+1
        assert root.max()<2**32 and (root*root>=ss).all() and (ss>=0).all()
        # 8/L for component rounding, then multiply by ball radius 1/16
        support=(root+8)*(J*J//(16*L))
        up=np.minimum(high[:,k],high2[:,k]+support).max()+slack[k]
        down=np.maximum(low[:,k],low2[:,k]-support).min()-slack[k]
        assert up>=down
        U.append(int(up-down));b.append(int(up+down))
    return int(lb),int(top),max(U),b
def independent(z,I):
    p=exact(z['Q'][I]);a=(p[:,0]-p[:,2]+p[:,4]-p[:,6])/128
    b=(-p[:,1]+p[:,3]-p[:,5]+p[:,7])/128
    r=np.array([F(isqrt(int((x*x+y*y)*S*S))+1,S) for x,y in zip(a,b)],object)
    return ceilfrac(max(r@abs(exact(z['V'][I])))*(2*J**2))
def main():
    table=pd.read_csv(R/'search.csv');results=[];proofs={};unit=2*J*J;start=time.time()
    for (tag,rank),part in table.groupby(['model','rank']):
        z=load(tag,int(rank));inp=make(z,X);fine=None
        for row in part.itertuples(index=False):
            den=row.den;k=OLD[tag+'_'+str(den)]['keep_small']
            def candidate(which):
                ids=json.loads(getattr(row,which+'set'))
                assert sorted(set(ids))==ids and ids[0]>=0 and ids[-1]<len(z['b'])
                return ids,bound(inp,ids)
            I,(lo,up,U,b)=candidate('joint')
            if U*den>unit:
                if fine is None:fine=make(z,X,64)
                lo,up,U,b=bound(fine,I)
            if U*den>unit:
                assert len(I)==len(k) and set(I)==set(k)
                U=independent(z,k);b=[0]*10
            assert U*den<=unit,(tag,rank,den,U/unit)
            ids,(l1,u1,_,_)=candidate('box')
            if u1*den>unit:
                if fine is None:fine=make(z,X,64)
                u1=bound(fine,ids)[1]
            if u1*den>unit:
                if len(ids)==len(k):ids=k;u1=independent(z,k)
                else:raise AssertionError((tag,rank,den,u1/unit))
            assert u1*den<=unit
            bad=int(lo*den>unit)
            save=dict(joint=I,shift_num=b,shift_den=unit,bound_num=U,independent_lower=lo,separate_set=ids,separate_upper=u1)
            proofs[tag+'_'+str(rank)+'_'+str(den)]=save
            results.append([tag,rank,len(z['b']),1/den,len(k),len(ids),len(I),U/unit,lo/unit,up/unit,bad])
        if len(results)%20==0:print(len(results),time.time()-start,flush=True)
    df=pd.DataFrame(results,columns='model rank width budget previous box joint ub box_lb box_ub separated_impossible'.split())
    assert len(df)==160
    for nm,data in [('certificates.json',json.dumps(proofs,sort_keys=True)),('checked.csv',df.to_csv(index=False))]:
        if '--check' in sys.argv:assert (R/nm).read_text()==data
        else:(R/nm).write_text(data)
    print(df.groupby(['rank','budget'])[['previous','box','joint','separated_impossible']].sum())
if __name__=='__main__':
    assert __debug__
    main()
