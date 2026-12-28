"""Exact forward derivatives and determinants for the nine-term ambiguity."""
from fractions import Fraction as F

if not __debug__:raise RuntimeError('Use Python with assertions enabled')

def step(a,b,x,y):
    av,da=a; bv,db=b; xv,dx=x; yv,dy=y
    den=1-bv*xv*yv
    assert den
    z=(xv+yv+av*xv*yv)/den
    assert all(1+av*w+bv*w*w for w in (xv,yv,z))
    assert 1+av*xv+bv*xv*z and (z-xv)/(1+av*xv+bv*xv*z)==yv
    # Differentiate z(1-bxy)=x+y+axy with respect to each input parameter.
    dz=[]
    for i in range(10):
        dxy=yv*dx[i]+xv*dy[i]
        dz.append((dx[i]+dy[i]+xv*yv*da[i]+av*dxy+
                   z*(xv*yv*db[i]+bv*dxy))/den)
    return z,dz

def determinant(M):
    M=[r[:] for r in M]; det=F(1)
    for i in range(10):
        j=next((j for j in range(i,10) if M[j][i]),None)
        if j is None:return F(0)
        if i!=j:
            det=-det
            M[i],M[j]=M[j],M[i]
        det*=M[i][i]
        for j in range(i+1,10):
            s=M[j][i]/M[i][i]
            M[j]=[t-s*u for t,u in zip(M[j],M[i])]
    return det

def compute(text):
    params=list(map(F,text.split()))
    assert len(params)==10
    units=[(x,[F(i==j) for i in range(10)]) for j,x in enumerate(params)]
    seeds=units[6:]
    obs=[seeds[0]]
    for i in range(9):
        seeds=[step(units[2*j],units[2*j+1],seeds[j],seeds[j+1]) for j in range(3)]+[seeds[-1]]
        obs.append(seeds[0])
    return [x for x,d in obs],determinant([d for x,d in obs])

def main():
    records=[
      ('10/33 -5/11 -56/33 29/99 -282086/143781 6567793/4744773 -3/2 11/81 3/7 143781/87121',
       F(1125,541), F(-1994432766226693257243654846067369921875,708923728454767894934191174440976384)),
      ('-10/33 -5/11 -76/33 89/99 -293038/143781 6929209/4744773 -3/2 -11/59 -3 143781/92597',
       F(375,307), F(17931290129658545353528387338340941796875,1487748272462443731473330656678320013312))]
    prefix=list(map(F,['-3/2','-11/7',-2,-1,0,1,2,'11/7','3/2']))
    for name,(text,end,expected) in zip('AB',records):
        xs,det=compute(text)
        assert xs==prefix+[end] and det==expected and det
        print(name,'exact ten-observation determinant',det)
if __name__=='__main__':main()
