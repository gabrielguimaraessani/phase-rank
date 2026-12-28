from refine import *
from block import exact
from fractions import Fraction as F
def scalars():
    rec=[]
    for file in sorted(D.glob('base_*.npz')):
        z=get(file.stem)
        for k,q in enumerate(z['Q']):
            g,u,n=exact(q)
            rec.append([file.stem,k,str(g),*[str(y) for y in u],n/2**80,(n+1)*50<2**80])
    a=pd.DataFrame(rec,columns='model unit bias u0 u1 u2 u3 u4 u5 r feasible'.split())
    a.to_csv(R/'bias.csv',index=False)
    b=pd.read_csv(P/'phase/analytic.csv')
    assert np.array_equal(b.bank,a.model) and np.array_equal(b.unit,a.unit)
    assert b.accepted.sum()==520 and a.feasible.sum()==590
    assert (b.accepted<=a.feasible).all()
    # Echo the example used in the note.
    print(a.iloc[936].to_dict(),b.iloc[936].error)
    print('Extra reductions',int(sum(a.feasible)-sum(b.accepted)))
def models():
    xs,indices=split()
    assert len(set(np.concatenate(indices)))==1797
    with np.load(D/'indices.npz') as z:assert all(np.array_equal(z[k],u) for k,u in zip(['fit','validation','test'],indices))
    cache={};summary=[];count=0
    for file,mark in [('scores','screen'),('refine','long')]:
        df=pd.read_csv(R/(file+'.csv'))
        for row in df.itertuples(index=False):
            name=row.model;variant=row.kind+('_r' if mark=='long' else str(row.rank))
            if name not in cache:
                z=get(name);cache[name]=[base(x,z) for x in xs]
            with np.load(M/(name+'_'+variant+'.npz')) as a:o=dict(a)
            assert sum(v.size for v in o.values())==row.floats
            if 'p' in o:
                for p,c,d in np.atleast_2d(o['p']).astype(float):
                    assert p>0 and c>0 and d>0
                    if 'ordered' in variant:
                        assert c>=6*p-2e-6 and abs(d-p*p)<2e-6
            for x,y,key in zip(xs,cache[name],['fit','val','test','stress']):
                met=metrics(y,pred(o,x))
                for tag,v in zip(('changes','mse','max','meanL2'),met):
                    assert np.isclose(v,getattr(row,key+'_'+tag),rtol=1e-8,atol=1e-9)
            count+=1
        for (rank,kind),t in df.groupby(['rank','kind'] if mark=='screen' else [np.repeat(16,len(df)),'kind']):
            summary.append([mark,rank,kind,t.floats.sum(),1-t.floats.sum()/t.original.sum(),np.sqrt(t.test_mse.mean()),t.test_changes.sum(),t.stress_changes.sum(),t.test_max.max()])
    pd.DataFrame(summary,columns='stage rank type floats fraction_saved RMSE changes stress_changes max_abs'.split()).to_csv(R/'summary.csv',index=False)
    assert count==500 and len(list(M.glob('*.npz')))==500
    print('Reevaluated',count,'stored models')
    for prefix in ('','generic_'):
        f=pd.read_csv(R/(prefix+'times.csv'));u=pd.read_csv(R/('generic_table.csv' if prefix else 'time_table.csv')).set_index('version')
        a=f.groupby(['version','model']).ns.median().unstack()
        assert len(f)==20*11*31 and np.allclose(u.ratio,a.loc['base'].sum()/a.sum(1))
    assert (R/'generic_check.csv').read_bytes()==(R/'fp32.csv').read_bytes()
if __name__=='__main__':scalars();models()
