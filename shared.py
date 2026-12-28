from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from scipy.optimize import minimize
import pandas as pd,time
P=Path(__file__).resolve().parent;D=P/'data';R=P/'results';M=P/'models'
for r in (M,R): r.mkdir(exist_ok=True)
def split():
    x,y=load_digits(return_X_y=True);x=x/16.
    a,c=train_test_split(np.arange(len(y)),test_size=360,stratify=y,random_state=448)
    a,b=train_test_split(a,test_size=360,stratify=y[a],random_state=449)
    rng=np.random.default_rng(450)
    return [x[a],x[b],x[c],np.clip(x[c]+rng.uniform(-.10,.10,(len(c),64)),0,1)],[a,b,c]
def get(name):
    with np.load(D/(name+'.npz')) as f:return {k:v.astype(float) for k,v in f.items()}
def base(x,z):
    t=(x@z['W']+z['b'])*.5
    h=np.polynomial.polynomial.polyval(t,z['Q'].T,tensor=False)/(1+t*t)**4
    return h@z['V']+z['d']
def params(kind,g):
    if kind in ('double','ordered'):
        if kind=='double':s,p=1.,.25
        else:
            s=np.exp(g[0])
            p=.25*s*s/(1.+np.exp(-g[1]))
        return np.array([p,s*s+2*p,p*p])
    if kind=='free':return np.exp(g)
def act(kind,t,g,deriv=False):
    if kind=='tanh':
        h=np.tanh(2*t)
        return (h,2*(1-h*h),None) if deriv else h
    p,c,d=params(kind,g);z=t*t
    den=(d*z+c)*z+1
    h=(2*t)*(1+p*z)/den
    if not deriv:return h
    slope=(2+6*p*z-h*(2*t)*(c+2*d*z))/den
    return h,slope,(z,den)
def extra(kind,g,h,t,aux,dh):
    if kind not in ('ordered','free'):return np.empty(0)
    z,den=aux;p,c,d=params(kind,g)
    q=dh*z/den
    j=np.array([(2*t*q).sum(),-(h*q).sum(),-(h*q*z).sum()])
    if kind=='free':return j*np.array([p,c,d])
    jp=j[0]+2*j[1]+2*p*j[2];s2=np.exp(2*g[0])
    return np.array([2*j[1]*s2+2*p*jp,p*(1-4*p/s2)*jp])
def low(x,w,r,aware=True):
    z=(x-x.mean(0))@w if aware else w
    v=np.linalg.svd(z,full_matrices=False)[2][:r].T
    a=w@v;b=v.T
    norm=np.sqrt(np.maximum(np.linalg.norm(a,axis=0),1e-12))
    return a/norm,b*norm[:,None]
def init(z,x,r,kind):
    mu=x.mean(0);w=z['W']*.5
    A,B=low(x,w,r)
    g=dict(double=[],ordered=[0.,0.],free=np.log([.25,1.5,1/16]),tanh=[])[kind]
    return (A,B,z['b']*.5+mu@w,z['V'].copy(),z['d'].copy(),np.array(g))
def pack(xs):return np.concatenate([v.ravel() for v in xs])
def unpack(v,shapes):
    i=0;xs=[]
    for a in shapes:xs.append(v[i:i+a.size].reshape(a.shape));i+=a.size
    return xs
def fun(v,x,y,shapes,kind,grad=True):
    a,b,b0,V,d,g=unpack(v,shapes)
    w=x@a;t=w@b+b0
    if not grad:return act(kind,t,g)@V+d
    h,der,aux=act(kind,t,g,True)
    e=h@V+d-y
    val=.5*np.sum(e*e)/len(x)
    e/=len(x);dh=e@V.T;dt=der*dh
    return val,pack([x.T@(dt@b.T),w.T@dt,dt.sum(0),h.T@e,e.sum(0),extra(kind,g,h,t,aux,dh)])
def testgrad():
    rng=np.random.default_rng(214);x=rng.normal(size=(37,64));y=rng.normal(size=(37,10));z=get('base_0_32')
    for kind in ('ordered','free','tanh','double'):
        h=init(z,x,9,kind);v=pack(h);err=0
        a,b=fun(v,x,y,h,kind)
        for i in range(6):
            u=rng.normal(size=v.shape);u/=np.linalg.norm(u)
            if i<len(h[-1]):u*=0;u[-1-i]=1
            f=(fun(v+1e-5*u,x,y,h,kind)[0]-fun(v-1e-5*u,x,y,h,kind)[0])/2e-5
            err=max(err,abs(f-b@u)/max(1,abs(f)))
        print(kind,err);assert err<1e-6
def predict(z,x):
    t=(x@z['A'])@z['B']+z['b']
    if 'Q' in z:h=np.polynomial.polynomial.polyval(t,z['Q'].T,tensor=False)/(1+t*t)**4
    elif 'p' in z:
        p,c,d=z['p'];s=t*t;h=2*t*(1+p*s)/(1+s*(c+d*s))
    else:h=np.tanh(2*t)
    return h@z['V']+z['d']
def metrics(y,z):
    e=z-y
    return [np.sum(z.argmax(1)!=y.argmax(1)),float(np.mean(e**2)),np.max(np.abs(e)),np.mean(np.linalg.norm(e,axis=1))]
def optimize(z,xs,ys,r,kind,niter=80):
    mu=xs[0].mean(0);x=xs[0]-mu;vx=xs[1]-mu;h=init(z,xs[0],r,kind)
    best=[float('inf'),None,0];step=0
    def record(v,force=False):
        nonlocal step
        if force or step%10==0:
            loss=np.mean((fun(v,vx,ys[1],h,kind,False)-ys[1])**2)
            if loss<best[0]:best[:]=[loss,v.copy(),step]
        step+=1
    v=pack(h);record(v)
    bounds=[(None,None)]*(len(v)-len(h[-1]))+[(-4,4)]*len(h[-1])
    opt=minimize(fun,v,args=(x,ys[0],h,kind),method='L-BFGS-B',jac=True,bounds=bounds,callback=record,options={'maxiter':niter,'maxcor':5,'ftol':1e-13})
    record(opt.x,True)
    A,B,b,V,d,g=unpack(best[1],h);z1=dict(A=A,B=B,b=b-(mu@A)@B,V=V,d=d)
    if kind!='tanh':z1.update(p=params(kind,g))
    return z1,min(opt.nit,best[2]),opt.nfev
def execute(name,xs,ranks=(8,16,24),modal=('svd','data','double','ordered','free','tanh')):
    z=get(name);ys=[base(x,z) for x in xs];out=[]
    for r in ranks:
        for kind in modal:
            t0=time.perf_counter()
            if kind in ['svd','data']:
                W=.5*z['W'];m=xs[0].mean(0)
                A,B=low(xs[0],W,r,kind=='data')
                obj=dict(A=A,B=B,b=z['b']*.5+m@W-(m@A)@B,Q=z['Q'],V=z['V'],d=z['d'])
                step,nf=0,0
            else:obj,step,nf=optimize(z,xs,ys,r,kind)
            t1=time.perf_counter()-t0
            obj={k:v.astype(np.float32) for k,v in obj.items()}
            num=sum(v.size for v in obj.values())
            pred=[predict({k:v.astype(float) for k,v in obj.items()},x) for x in xs]
            if r in (8,16,24):np.savez(M/(name+'_'+kind+str(r)+'.npz'),**obj)
            out.append([name,len(z['b']),r,kind,num,sum(a.size for a in z.values()),step,nf,t1,*obj.get('p',[np.nan]*3),*[v for y,yh in zip(ys,pred) for v in metrics(y,yh)]])
    return out
def run():
    testgrad();xs,ids=split();np.savez(D/'indices.npz',fit=ids[0],validation=ids[1],test=ids[2])
    rows=[];start=time.perf_counter()
    for fn in sorted(D.glob('base*.npz')):
        rows.extend(execute(fn.stem,xs))
        df=pd.DataFrame(rows,columns='model width rank kind floats original step calls seconds p c d'.split()+[a+'_'+b for a in ['fit','val','test','stress'] for b in ['changes','mse','max','meanL2']])
        df.to_csv(R/'scores.csv',index=False)
        print(fn.stem,round(time.perf_counter()-start,2),flush=True)
    print(df.groupby(['rank','kind']).agg({'test_changes':'sum','test_mse':'mean','stress_changes':'sum','floats':'sum'}))
if __name__=='__main__':run()
