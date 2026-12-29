"""Select low-error subsets on calibration regions. No certificate is based only on this search."""
from common import *
import pandas as pd,time
eps=1/16
def prep(z,x):
    w,b,v,C=common(z);t=x@w+b
    lens=np.linalg.norm(w,axis=0);rho=eps*lens;K=w.T@w
    h=C*((t-1j)/(t+1j))**4
    H=h.real;G=-8*h.imag/(1+t*t)
    lo,hi=extrem(t,rho,C)
    pad=32*abs(C)*rho**2/32**2
    mins=np.full_like(H,np.inf);maxs=-mins.copy()
    def val(u):
        s=t+u*rho;return (C*((s-1j)/(s+1j))**4).real
    D=(val(1)-val(-1))/(2*rho)
    for x0 in np.linspace(-1,1,33):
        f=val(x0)-D*x0*rho
        np.minimum(mins,f,out=mins);np.maximum(maxs,f,out=maxs)
    return (H,lo,hi,D,mins,maxs,pad,v,K)
def range_(h,r):
    top=(h+r).max(0); bot=(h-r).min(0)
    return .5*max(top-bot),.5*(top+bot)
def evalset(mat,idx):
    h,lo,hi,g,m,M,pad,v,K=mat
    i=np.array(idx,int);w=v[i];a=abs(w)
    nom,_=range_(h[:,i]@w,0)
    l1=(hi[:,i]+lo[:,i])@w*.5
    z1=(hi[:,i]-lo[:,i])@a*.5
    box,_=range_(l1,z1)
    k=K[np.ix_(i,i)];D=g[:,i]
    norm2=np.stack([((D@(j[:,None]*k))*D)@j for j in w.T],axis=1)
    l2=(m[:,i]+M[:,i])@w*.5
    z2=(M[:,i]-m[:,i])@a*.5+eps*np.sqrt(np.maximum(0,norm2))
    pad=pad[i]@a
    top=np.minimum(l1+z1,l2+z2)+pad;bottom=np.maximum(l1-z1,l2-z2)-pad
    U=top.max(0);L=bottom.min(0)
    return nom,box,max(U-L)/2,(U+L)/2
def paths(z,p,den,tag):
    w,b,v,C=common(z);cost=abs(C[:,None]*v)
    old=OLD[tag+'_'+str(den)]
    I=old['keep_small'];v0=np.array(old['dual'])
    for pr in [cost.sum(1),cost@(v0+v0.mean()*.03)]:
        o=list(map(int,np.argsort(pr)))
        yield o
        yield I+[j for j in o if j not in I]
    # Select by least growth in joint logit ranges at representative training images.
    inds=np.arange(0,len(p[0]),7)
    l=p[1][inds];u=p[2][inds];avg=p[0][inds]
    for mix in (.72,):
        top=avg[:,:,None]*v;d=(u[:,:,None]*v);e=(l[:,:,None]*v)
        A=top*mix+(1-mix)*np.maximum(d,e)
        B=top*mix+(1-mix)*np.minimum(d,e)
        a=0;b=0;order=[]
        for j in range(min(len(v),int(2.15*len(I))+5)):
            score=np.max(((A+a).max(0)-(B+b).min(0)),axis=1)+.17*cost.sum(1)
            score[order]=np.inf;ix=int(score.argmin());order.append(ix)
            a=a+A[:,ix:ix+1];b=b+B[:,ix:ix+1]
        yield order
def one(tag,r,p,z,den):
    I=OLD[tag+'_'+str(den)]['keep_small'];cache={}
    tau=1/den
    best=[(len(I),tau,I)]*3
    for seq in paths(z,p,den,tag):
        for k in range(len(I),len(seq)+1):
            rr=tuple(sorted(seq[:k]))
            if rr not in cache:cache[rr]=evalset(p,rr)[:3]
            a=cache[rr]
            for j in (0,1,2):
                if a[j]<tau-3e-6 and (k>best[j][0] or k==best[j][0] and a[j]<best[j][1]):best[j]=(k,float(a[j]),list(rr))
            if min(a[1:])>tau*1.04 and k>max(t[0] for t in best[1:]):break
    return best
def run(ranks,xd,stem):
    out=[];start=time.time()
    for r in ranks:
        for tag in names:
            z=load(tag,r);p=prep(z,xd)
            for den in (50,10):
                t=one(tag,r,p,z,den)
                idx=t[2][2];a,b,c,_=evalset(p,idx)
                old=OLD[tag+'_'+str(den)]['keep_small']
                out.append([tag,r,len(z['V']),den,len(old),*[x[0] for x in t],a,b,c,*[json.dumps(x[2]) for x in t]])
            print(tag,r,out[-1][4:8],round(time.time()-start,1),flush=True)
            df=pd.DataFrame(out,columns='model rank n den old point box joint a b c pointset boxset jointset'.split())
            df.to_csv(R/(stem+'.csv'),index=False)
    print(df.groupby(['rank','den'])[['old','point','box','joint']].sum())
if __name__=='__main__':run((0,16,8,24),X,'search')
