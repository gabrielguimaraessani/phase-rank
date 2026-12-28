from refine import *
import ctypes as C,os,sys
if hasattr(os,'sched_getaffinity'):os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
generic='--generic' in sys.argv
lib=C.CDLL(str(P/('generic.so' if generic else 'cpu.so')));assert lib.mode()==1
fn=lib.run;fn.restype=C.c_double;F=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
fn.argtypes=[F]*8+[C.c_int]*5
def load_model(model,variant):
    if variant=='base':z=get(model)
    else:
        with np.load(M/(model+'_'+variant+'.npz')) as f:z=dict(f)
    return z
def args(z,x):
    n=len(z['b']);assert n%16==0 and n<=128
    y=np.zeros((len(x),10),np.float32);dummy=np.zeros(1)
    par=z['Q'].T if 'Q' in z else z.get('p',dummy)
    k=0 if 'Q' in z else par.size//3 if 'p' in z else 3
    r=z['A'].shape[1] if 'A' in z else 0;assert r in (0,8,16,24)
    return [np.ascontiguousarray(a,dtype=np.float32) for a in (x,z.get('A',z.get('W')),z.get('B',dummy),z['b'],par,z['V'],z['d'],y)]+[n,r,k,len(x)]
def main():
    check='--check' in sys.argv
    cols=['base','ordered8','ordered24','old_r','free_r','ordered_r','free2_r','ordered2_r','tanh_r','double_r','data16']
    xs,_=split();rows=[];ticks=[];groups=[]
    for path in sorted(D.glob('base*.npz')):
        name=path.stem;controls={};u={}
        for variant in cols:
            z=load_model(name,variant)
            for case,x in zip(['test','stress'],xs[2:]):
                a=args(z,x);fn(*a,1);y=a[7].astype(float)
                if case=='test':u[variant]=a
                if variant=='base':controls[case]=y
                ref=base(x,z) if variant=='base' else pred(z,x)
                gap=np.max(abs(y-ref));assert gap<.0001
                rows.append([name,len(z['b']),variant,case,gap,*metrics(controls[case],y)])
        groups.append((name,u))
    df=pd.DataFrame(rows,columns='model width version set fp_diff changes mse max meanL2'.split())
    print(df[df.set=='test'].groupby('version').agg({'changes':'sum','mse':'mean','max':'max','fp_diff':'max'}),flush=True)
    if check:
        t=pd.read_csv(R/('generic_check.csv' if generic else 'fp32.csv'))
        assert (df.changes.to_numpy()==t.changes.to_numpy()).all()
        return
    df.to_csv(R/('generic_check.csv' if generic else 'fp32.csv'),index=False)
    rng=np.random.default_rng(917)
    for k in range(32):
        for i in rng.permutation(len(groups)):
            name,u=groups[i]
            for variant in rng.permutation(cols):
                a=u[variant];dt=fn(*a,9)
                if k:ticks.append([name,a[8],variant,k,dt])
    t=pd.DataFrame(ticks,columns='model width version rep ns'.split());t.to_csv(R/('generic_times.csv' if generic else 'times.csv'),index=False)
    b=t.groupby(['model','version']).ns.median().unstack()
    ratios=b['base'].sum()/b.sum()
    s=t.groupby(['rep','version']).ns.sum().unstack()
    sc=s.rdiv(s.base,axis=0)
    out=pd.DataFrame(dict(ratio=ratios,q25=sc.quantile(.25),q75=sc.quantile(.75),wins=b.lt(b.base,axis=0).sum(),total_ns=b.sum()))
    out.to_csv(R/('generic_table.csv' if generic else 'time_table.csv'))
    print(out)
if __name__=='__main__':main()
