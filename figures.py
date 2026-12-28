from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent;R=P/'results'
N='#142f49';B='#436587';T='#00776b';O='#c04b23';G='#dce6e9'
plt.rcParams.update({'font.size':11,'axes.titleweight':'bold','axes.titlecolor':N,'axes.labelcolor':N,'text.color':N,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':B,'ytick.color':B})
def layout():
    f,ax=plt.subplots(1,2,figsize=(11.7,4.4))
    f.subplots_adjust(top=.82,bottom=.19,wspace=.29,left=.065,right=.98)
    for a in ax:a.tick_params(length=0,pad=6);a.set_axisbelow(True)
    return f,*ax
def residual(a):
    t=pd.read_csv(P/'phase/analytic.csv').iloc[936]
    C=t.re_c+1j*t.im_c
    phi=np.linspace(0,2*np.pi,1001)
    s=-1 if t.re_c<0 else 1
    psi=-np.angle(s*C)/4;c=np.cos(np.pi/16)/np.cos(psi/2)
    H=np.real(C*np.exp(4j*phi))
    E=s*t.error*np.cos(8*np.arccos(c*np.cos((phi-psi)/2)))
    a.set_title('One deletion, two different constraints',loc='left',pad=16)
    a.axhspan(-.02,.02,color='#ebf6f4');a.grid(axis='y',color=G)
    a.plot(phi,E,color=O,lw=2.1,label='Fixed bias')
    a.plot(phi,H,color=T,lw=2.1,label='Adjusted bias')
    a.set_xlim(0,2*np.pi);a.set_ylim(-.026,.035);a.set_xticks(np.arange(5)*np.pi/2,['0','π/2','π','3π/2','2π'])
    a.set_yticks([-.02,0,.02],['−0.02','0','0.02'])
    a.legend(ncol=2,frameon=False,loc='upper left',fontsize=10)
    a.set_xlabel('Input phase • base_2_48, unit 40',labelpad=9,fontsize=10)
def cpu(ax):
    lab=['ordered8','ordered_r','ordered24'];y=np.arange(3)[::-1]
    ax.set_title('Full-model CPU speed',loc='left',pad=16)
    for file,k,co,title in [('generic_table.csv',1,B,'C++'),('time_table.csv',-1,T,'C++ / AVX2')]:
        z=pd.read_csv(R/file).set_index('version').loc[lab]
        ax.barh(y+k*.18,z.ratio,height=.31,color=co,label=title)
        for a,v in zip(y+k*.18,z.ratio):
            st=f'{v:.2f}×'
            ax.text(v+.03,a,st,va='center',fontsize=10,fontweight='bold',color=co)
    ax.set_xlim(0,1.7);ax.set_ylim(-.52,3);ax.set_xticks([0,.5,1,1.5],['0','0.5×','1×','1.5×'])
    ax.set_yticks(y,['Rank '+str(k) for k in (8,16,24)])
    ax.axvline(1,color=N,lw=1.1,linestyle='--');ax.legend(ncol=2,frameon=False,loc='upper left',fontsize=10)
    ax.set_xlabel('Original time divided by compressed time',labelpad=9,fontsize=10)
def finish(f,name):
    f.savefig(R/name,dpi=175,facecolor='white');plt.close(f)
f,a,b=layout();residual(a);cpu(b)
finish(f,'overview.png')
f,a,b=layout()
s=pd.read_csv(P/'phase/sampling.csv');s=s[s.bits==9]
a.set_title('Decisions from eight readings',loc='left',pad=15)
y=np.arange(5)[::-1];a.barh(y,s.tight_settled,height=.65,color=[B,B,T,T,T])
a.set_yticks([]);a.set_xlim(0,1472);a.set_xticks([0,500,1000,1472]);a.grid(axis='x',color=G)
for i,(k,v) in enumerate(zip(['Uniform','Previous','Tuned compact','Cyclic','Tuned wider'],s.tight_settled)):
    a.text(30,4-i,k,color='white',va='center',fontweight='bold',fontsize=10)
    a.text(v+19,4-i,f'{v:,}',color=N,va='center',fontweight='bold',fontsize=10)
a.set_xlabel('Decided profiles out of 1,472',labelpad=10)
b.set_title('Cost of fixing the bias',loc='left',pad=15)
v=pd.read_csv(P/'phase/analytic.csv');r=np.hypot(v.re_c,v.im_c)
u=(v.error>.02)&(r<.02)
b.scatter(r[~u],v.error[~u],s=7,color=B,alpha=.50)
b.scatter(r[u],v.error[u],s=13,color=O,alpha=.85,label='70 new feasible profiles')
b.plot([.010,.031],[.01,.031],ls='--',color=N,lw=1)
b.axvline(.02,color=T);b.axhline(.02,color=T)
b.set_xlim(.010,.031);b.set_ylim(.01,.036);b.set_xticks([.01,.015,.02,.025,.03])
b.legend(loc='upper left',frameon=False,fontsize=10)
b.set_xlabel('Error with adjustable bias',labelpad=10)
b.set_ylabel('Fixed bias error',fontsize=10)
finish(f,'phase.png')
