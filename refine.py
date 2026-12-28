"""Equal-budget comparison at rank 16. Fixed grouping uses source numerator coefficients only."""
from shared import *
def order(z):
    # Rank one split of source deviations, with each group a multiple of 16.
    n=len(z['b']);q=z['Q']
    u=np.linalg.svd(q-q.mean(0),full_matrices=False)[0][:,0]
    if u[np.abs(u).argmax()]<0:u=-u
    i=np.argsort(u)
    return dict(W=z['W'][:,i],b=z['b'][i],V=z['V'][i],d=z['d'],Q=q[i])
def fit(z,xs,ys,kind,r=16,niter=240):
    two=kind.endswith('2')
    mode=kind[:-1] if two else kind
    if two:z=order(z)
    cut=16*(len(z['b'])//32)
    mu=xs[0].mean(0);x=xs[0]-mu;vx=xs[1]-mu
    h=init(z,xs[0],r,'double' if mode=='old' else mode)
    if two:h=h[:-1]+(np.tile(h[-1],(2,1)),)
    def fn(v,x,y,grad=True):
        a,b,b0,V,d,g=unpack(v,h);w=x@a;t=w@b+b0
        if mode=='old':
            f=np.polynomial.polynomial.polyval(t,z['Q'].T,tensor=False);s=1+t*t
            H=f/s**4
            if grad:
                der=np.polynomial.polynomial.polyval(t,np.arange(1,8)[:,None]*z['Q'].T[1:],tensor=False)/s**4 - 8*t*H/s
        elif two:
            c1,c2=[params(mode,gi) for gi in g]
            co=np.where((np.arange(t.shape[1])<cut)[None,:],c1[:,None],c2[:,None])
            p,c,l=co;tt=t*t;den=(l*tt+c)*tt+1
            H=2*t*(1+p*tt)/den
            if grad:der=(2+6*p*tt-H*(2*t)*(c+2*l*tt))/den
        else:
            if grad:H,der,aux=act(mode,t,g,True)
            else:H=act(mode,t,g)
        e=H@V+d-y
        if not grad:return np.mean(e*e)
        val=.5*np.sum(e*e)/len(x);e/=len(x)
        dh=e@V.T;dt=der*dh
        if mode=='old':dg=np.empty(0)
        elif two:
            dg=np.stack([extra(mode,gi,H[:,u],t[:,u],(tt[:,u],den[:,u]),dh[:,u]) for gi,u in zip(g,[slice(0,cut),slice(cut,None)])])
        else:dg=extra(mode,g,H,t,aux,dh)
        return val,pack([x.T@(dt@b.T),w.T@dt,dt.sum(0),H.T@e,e.sum(0),dg])
    v=pack(h);step=0;best=[np.inf,None,0]
    def record(v):
        nonlocal step
        if step%10==0:
            val=fn(v,vx,ys[1],False)
            if val<best[0]:best[:]=[val,v.copy(),step]
        step+=1
    record(v);ng=h[-1].size
    if len(z['b'])==32:
        rng=np.random.default_rng(488);di=rng.normal(size=v.shape);di/=np.linalg.norm(di)
        if ng:di[-ng:]=rng.normal(size=ng)
        eps=1.e-6
        v0,gr=fn(v,x,ys[0])
        g0=(fn(v+eps*di,x,ys[0])[0]-fn(v-eps*di,x,ys[0])[0])/(2*eps)
        assert abs(g0-di@gr)<1.e-5*max(1,abs(g0))
    bounds=[(None,None)]*(len(v)-ng)+[(-4,4)]*ng
    opt=minimize(fn,v,args=(x,ys[0]),method='L-BFGS-B',jac=True,bounds=bounds,callback=record,options={'maxiter':niter,'maxcor':5,'ftol':1e-13})
    A,B,b,V,d,g=unpack(best[1],h);obj=dict(A=A,B=B,b=b-(mu@A)@B,V=V,d=d)
    if mode=='old':obj.update(Q=z['Q'])
    elif two:obj.update(p=np.stack([params(mode,gi) for gi in g]))
    elif mode!='tanh':obj.update(p=params(mode,g))
    obj={k:v.astype(np.float32) for k,v in obj.items()}
    return obj,best[2],opt.nfev
def pred(z,x):
    z={k:v.astype(float) for k,v in z.items()}
    if 'p' in z and z['p'].ndim==2:
        a,b=z['p'];n=len(z['b']);cut=16*(n//32)
        z['p']=np.where((np.arange(n)<cut)[None,:],a[:,None],b[:,None])
    return predict(z,x)
def main():
    xs,ids=split();rows=[];start=time.perf_counter()
    for fn in sorted(D.glob('base*.npz')):
        name=fn.stem;z=get(name);ys=[base(x,z) for x in xs]
        for kind in ['old','double','ordered','free','ordered2','free2','tanh']:
            t0=time.perf_counter();o,i,nf=fit(z,xs,ys,kind)
            elapsed=time.perf_counter()-t0
            np.savez(M/(name+'_'+kind+'_r.npz'),**o)
            num=sum(v.size for v in o.values())
            rows.append([name,len(z['b']),kind,num,sum(a.size for a in z.values()),i,nf,elapsed,*[u for x,y in zip(xs,ys) for u in metrics(y,pred(o,x))]])
        df=pd.DataFrame(rows,columns='model width kind floats original step calls seconds'.split()+[a+'_'+b for a in ['fit','val','test','stress'] for b in ['changes','mse','max','meanL2']])
        df.to_csv(R/'refine.csv',index=False)
        print(name,round(time.perf_counter()-start,2),flush=True)
    print(df.groupby('kind').agg({'step':'median','test_changes':'sum','test_mse':'mean','stress_changes':'sum','floats':'sum'}))
if __name__=='__main__':main()
