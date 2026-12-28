"""Integer verification of branch certificates for independent-coordinate blocks."""
import sys,json,csv,time
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from block import scaled,get
import numpy as np
from scipy.optimize import linprog

def certify(low,T,den,k,choices,build=False):
    assert low.shape[0]==10 and min(low.flat)>=0 and T>0
    weights=[[int(x)*den for x in line] for line in low.T]
    cap=[int(T)]*10
    N=len(weights)
    count=[0,0,0]
    def visit(free,left,remaining,node,depth):
        count[0]+=1;count[1]=max(count[1],depth)
        if left>len(free) or min(remaining)<0:
            if not build:assert node==[]
            return []
        assert left>0,("Found admissible selection",free,remaining)
        if build:
            A=np.array([weights[i] for i in free],dtype=float).T/float(T)
            b=np.array(remaining,dtype=float)/float(T)
            sol=linprog(-np.ones(len(free)),A_ub=A,b_ub=b,bounds=(0,1),method='highs-ds',options={'presolve':False})
            assert sol.success,sol
            y=[max(0,round(z*2**30)) for z in -sol.ineqlin.marginals]
        elif len(node)==10:y=node
        else:y=None
        if y is not None:
            assert len(y)==10 and all(type(t)==int and t>=0 for t in y)
            idx=[j for j,t in enumerate(y) if t]
            costs=sorted(sum(y[j]*weights[i][j] for j in idx) for i in free)
            if sum(costs[:left])>sum(u*v for u,v in zip(y,remaining)):
                count[2]+=1
                return y
            if not build:raise AssertionError("invalid leaf")
        if build:
            j=np.argmin(abs(sol.x-.5));i=free[j]
            assert .0000001<sol.x[j]<.9999999,(sol.x,free,left)
            node=[i,None,None]
        else:
            assert len(node)==3
            i=node[0];assert i in free and type(i)==int
        rest=[h for h in free if h!=i]
        no=visit(rest,left,remaining,node[1],depth+1)
        yes=visit(rest,left-1,[v-u for v,u in zip(remaining,weights[i])],node[2],depth+1)
        return [i,no,yes]
    return visit(list(range(N)),k,cap,choices,0),count

def main():
    R=D.parent/'results'
    build='--build' in sys.argv
    data=json.loads((R/'block.json').read_text())
    dst=D/'trees.json'
    src={} if build else json.loads(dst.read_text())
    counts={10:0,50:0};stats=[];start=time.time()
    for tag in sorted(data):
        name,tail=tag.rsplit('_',1);den=int(tail)
        item=data[tag]
        p,low,up,T=scaled(get(name))
        g=item['keep_small'];k=len(g)
        assert den in counts and all(type(v)==int and 0<=v<len(p) for v in g) and len(set(g))==len(g)
        assert max(sum(int(row[j]) for j in g) for row in up)*den<=T
        proof,c=certify(low,T,den,k+1,src.get(tag),build)
        if build:src[tag]=proof
        stats.append([name,den,k,*c])
        counts[den]+=k
        print(tag,k,c,round(time.time()-start,3),flush=True)
    assert set(src)==set(data)=={p.stem+'_'+str(d) for p in (D.parent/'data').glob('base*.npz') for d in [10,50]}
    assert len(stats)==40
    if not build:
        with (D/'proofs.csv').open() as f:assert list(csv.reader(f))[1:]==[list(map(str,row)) for row in stats]
    print('counts',counts,'nodes',sum(r[3] for r in stats))
    if build:
        dst.write_text(json.dumps(src,separators=(',',':')))
        with (D/'proofs.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow('model budget_denominator optimal_count nodes depth weighted_leaves'.split());w.writerows(stats)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Keep assertions on')
    main()
