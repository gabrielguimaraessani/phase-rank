"""Every original model at 0.02, and the narrow original models at 0.10."""
from check import *
from math import comb
import ctypes
def independent_costs(z):
    T=1<<96
    r=[]
    for v,q in zip(z['V'],z['Q']):
        a,b=[sum((-1)**k*F(float(x)) for k,x in enumerate(q[j::2])) for j in (0,1)]
        q=(a*a+b*b)/128**2
        lo=isqrt((q.numerator*T*T)//q.denominator)
        assert F(lo**2,T*T)<=q<F((lo+1)**2,T*T)
        r.append([[abs(F(float(x)))*lo/T for x in v],[abs(F(float(x)))*(lo+1)/T for x in v]])
    return r
def verify(z,sol,tree,den):
    r=independent_costs(z)
    g=sol['keep_small'];k=len(g)
    assert len(set(g))==k and all(0<=i<len(r) for i in g)
    assert all(den*sum(r[i][1][j] for i in g)<=1 for j in range(10))
    def visit(free,n,cap,node):
        if len(free)<n or min(cap)<0:
            assert node==[]
            return
        assert n>0
        if len(node)==10:
            assert all(type(t) is int and t>=0 for t in node)
            y=[j for j,t in enumerate(node) if t]
            w=sorted(sum(node[j]*r[i][0][j] for j in y) for i in free)
            assert sum(w[:n])>sum(node[j]*cap[j] for j in y)
            return
        assert len(node)==3 and node[0] in free
        i,l,h=node
        rest=free-{i}
        visit(rest,n,cap,l)
        visit(rest,n-1,[v-r[i][0][j] for j,v in enumerate(cap)],h)
    visit(set(range(len(r))),k+1,[F(1,den)]*10,tree)
    return k
def main():
    pp=(1<<31)-1
    assert all(pp%i for i in range(2,isqrt(pp)+1))
    t=ctypes.CDLL(str(HERE/'universal.so')).test
    t.argtypes=[np.ctypeslib.ndpointer(dtype='int64',flags='C_CONTIGUOUS')]+[ctypes.c_int]*4;t.restype=ctypes.c_long
    old=json.loads((D/'block.json').read_text());trees=json.loads((D/'trees.json').read_text())
    summary=[];small=[]
    for f in sorted(D.glob('base_*.npz')):
        with np.load(f) as z:z=dict(z)
        n=len(z['b'])
        assert z['W'].shape==(64,n)
        for den in (50,10):
            key=f.stem+'_'+str(den)
            c=verify(z,old[key],trees[key],den)
            g=blocks=0
            if n<=64:
                clear(mod(z['W']),range(n));order=n
            elif den==50:
                order=c+2;d=order-2
                g=next(h for h in range(d,n+1) if d*(n//h)+min(d,n%h)<=62)
                blocks=t(mod(z['W'],pp),n,order,g,64)
                assert blocks==comb(g,d),(f.stem,order,g,blocks)
            else:order=0
            summary.append([f.stem,den,c,order,g,blocks,int(order>=c+2 or order==n)])
            for rank in (8,16,24):
                d=c
                if d>rank-2:continue
                g=next(h for h in range(d,n+1) if d*(n//h)+min(d,n%h)<=rank-2)
                if comb(g,d)>1_000_000:continue
                with np.load(D/'low'/(f.stem+'_data'+str(rank)+'.npz')) as v:
                    assert np.array_equal(v['V'],z['V']) and np.array_equal(v['Q'],z['Q'])
                    clear(mod(v['A']),range(rank))
                    assert v['B'].shape==(rank,n)
                    blocks=t(mod(v['B'],pp),n,c+2,g,rank)
                    assert blocks==comb(g,d),(f.stem,c,rank,g,blocks)
                    small.append([f.stem,rank,den,c,c+2,g,blocks])
    with (HERE/'low_global.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow('name rank den independent_optimum certified_independence_through groups unions'.split());w.writerows(small)
    for r in (8,16,24):
        for den in (50,10):
            z=[t for t in small if t[1]==r and t[2]==den]
            print('global low-rank',r,den,len(z),sum(t[3] for t in z))
    with (HERE/'global.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow('name den independent_optimum certified_independence_through groups unions global_confirmed'.split());w.writerows(summary)
    for den in (50,10):
        a=[r for r in summary if r[1]==den and r[-1]]
        print('global unbounded verified',den,len(a),sum(r[2] for r in a))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    main()
