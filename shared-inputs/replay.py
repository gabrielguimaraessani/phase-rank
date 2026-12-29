"""Apply the saved reductions. This float64 cross-check is separate from the proof."""
from common import *
from fractions import Fraction
import pandas as pd
def poly(t,p):
    y=np.zeros_like(t)
    for c in reversed(p.T):y=y*t+c
    return y
def replay():
    coef=pd.read_csv(D/'bias.csv',dtype=str)
    cert=json.loads((R/'certificates.json').read_text())
    rng=np.random.default_rng(451)
    dr=rng.normal(size=X.shape);dr/=np.linalg.norm(dr,axis=1)[:,None]
    xx=np.vstack([X,X+dr/16])
    records=[]
    for tag in names:
        tab=coef.loc[coef.model==tag].copy()
        assert list(tab.unit.astype(int))==list(range(len(tab)))
        ref=tab[['bias',*['u'+str(k) for k in range(6)]]].map(lambda a:float(Fraction(a))).values
        for r in [0,8,16,24]:
            z=load(tag,r);w,b,v,C=common(z)
            t=xx@w+b;q=1+t*t
            old=poly(t,z['Q'])/q**4
            logits=old@v+z['d']
            for den in [50,10]:
                key=tag+'_'+str(r)+'_'+str(den)
                rec=cert[key];i=rec['joint']
                off=np.array(rec['shift_num'])/rec['shift_den']
                bias=z['d']+ref[i,0]@v[i]+off
                new=old.copy()
                new[:,i]=poly(t[:,i],ref[i,1:])/q[:,i]**3
                out=new@v+bias
                obs=abs(logits-out).max(1)
                ub=rec['bound_num']/rec['shift_den']
                assert obs.max()<=ub+1e-11 and ub<=1/den
                records.append([tag,r,den,len(i),ub,obs[:len(X)].max(),obs[len(X):].max(),(logits.argmax(1)!=out.argmax(1)).sum()])
    assert len(records)==160
    df=pd.DataFrame(records,columns='model rank den n ub centers_max boundary_max flips'.split())
    df.to_csv(R/'replay.csv',index=False)
    print('Replayed',len(df),'certified reductions on centers and sampled boundary points.')
if __name__=='__main__':replay()
