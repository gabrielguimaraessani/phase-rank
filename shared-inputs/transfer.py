"""Separate prospective split. No test images enter subset selection or coefficient fitting here."""
from search import *
from scipy.linalg import solve
def basis(p):
    y=np.stack([p.real,p.imag,(p**2).real,(p**2).imag,(p**3).real,(p**3).imag],axis=-1)
    return y.reshape(len(p),-1)
def evalcase(tag,r,z,den,ids,offset):
    # joint regression in fixed, lower-order rational features
    w,b,v,C=common(z);idx=np.array(ids);V=v[idx]
    low=np.repeat(V,6,axis=0)
    noise=np.random.default_rng(450).uniform(-.10,.10,X[TEST].shape)
    x=np.vstack([X[FIT],X[VAL],X[TEST],np.clip(X[TEST]+noise,0,1)])
    E,G,u,t=arrays(z,x);H=E[:,idx]@V;Z=basis(u[:,idx]);nf=len(FIT);nv=len(VAL);nt=len(TEST)
    zz=Z[:nf];y=H[:nf];zm=zz.mean(0);ym=y.mean(0)
    A=zz-zm;Y=y-ym
    gram=A.T@A; q=low@low.T
    rhs=((A.T@Y)*low).sum(1)
    def tune(joint):
        K=gram*q
        if not joint:
            K*=np.kron(np.eye(len(V)),np.ones((6,6)))
            B0=E[:nf,idx];resp=np.repeat(B0-B0.mean(0),6,axis=1)
            d=(A*resp).sum(0)*np.diag(q)
        else:d=rhs
        block=K/nf;best=np.inf
        for alpha in [1e-6,1e-5,1e-4,1e-3,.01,.1]:
            g=solve(block+alpha*np.eye(len(block)),d/nf,assume_a='pos')
            shift=ym-(zm*g)@low
            err=H[nf:nf+nv]-(Z[nf:nf+nv]*g)@low-shift
            loss=np.mean(err*err)
            if loss<best:
                best=loss;record=(g,shift,alpha)
        return record
    out=[];sel={}
    for kind,(g,shift,alpha) in [('cert_rule',(np.zeros(len(low)),offset,0.)),('independent',tune(False)),('joint',tune(True))]:
        err=H-(Z*g)@low-shift
        pred=np.polynomial.polynomial.polyval(t,z['Q'].T,tensor=False)/(1+t*t)**4@v+z['d']
        flips=(pred-err).argmax(1)!=pred.argmax(1)
        row=[tag,r,1/den,kind,len(idx),alpha]
        for sl in [slice(nf),slice(nf,nf+nv),slice(nf+nv,-nt),slice(-nt,None)]:
            a=err[sl];row.extend([np.mean(a*a),abs(a).max(),(np.max(abs(a),axis=1)>1/den).sum(),flips[sl].sum()])
        out.append(row);sel[kind]=dict(ids=ids,coef=g.tolist(),shift=shift.tolist())
    return out,sel
def run():
    records=[];fits={};t0=time.time()
    for rank in (0,16):
        for tag in names:
            z=load(tag,rank);p=prep(z,X[FIT])
            for den in (50,10):
                best=one(tag,rank,p,z,den);ids=best[2][2];nom,box,ub,offset=evalset(p,ids)
                if ub>1/den:
                    ids=OLD[tag+'_'+str(den)]['keep_small'];offset=np.zeros(10)
                vals,sel=evalcase(tag,rank,z,den,ids,offset);records+=vals
                fits[tag+'_'+str(rank)+'_'+str(den)]=sel
            print(tag,rank,round(time.time()-t0,2),flush=True)
    (R/'coefficients.json').write_text(json.dumps(fits))
    cols='model rank budget kind n alpha'.split()+[a+'_'+b for a in ['fit','val','test','noise'] for b in ['mse','max','above','flips']]
    df=pd.DataFrame(records,columns=cols);df.to_csv(R/'transfer.csv',index=False)
    print(df.groupby(['rank','budget','kind']).agg({'n':'sum','test_mse':'mean','test_above':'sum','test_flips':'sum','noise_above':'sum'}).to_string())
if __name__=='__main__':run()
