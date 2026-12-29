// Integer enclosures for one fourth harmonic on 33 or 129 equidistant sites.
// Grid scale S=2^40. Returned values use J=2^26. Truncation toward zero.
#include <cstdint>
#include <cassert>
#include <cstdlib>
#include <algorithm>
using I=__int128_t;
using Z=int64_t;
const Z S=Z(1)<<40,J=Z(1)<<26,B=Z(1)<<30;
inline Z f(Z t,Z a,Z b){
    assert(std::abs(t)<=7*S && std::abs(a)<S/8 && std::abs(b)<S/8);
    I z=I(t)*t,u=I(S)*S;
    Z r=(z-u)*S/(z+u),i=-2*I(t)*u/(z+u);
    for(int k=0;k<2;k++){
        Z h=(I(r)*r-I(i)*i)/S;
        i=2*I(r)*i/S;r=h;
    }
    return (I(r)*a-I(i)*b)/(I(S)*(S/J));
}
extern "C" void grid(int N,int n,int half,const Z* t,const Z* rad,const Z* a,const Z* b,Z* out){
    assert(half==16 || half==64);
    for(int x=0;x<N*n;x++){
        int j=x%n;
        Z step=rad[j]*(64/half); // radius in units 1/(16 B), grid spacing in units 1/S
        assert(step>0 && step<64*B && std::abs(t[x])<15*16*B);
        Z y[129];Z lo=J,hi=-J;
        for(int m=-half;m<=half;m++){
            Z h=y[m+half]=f(t[x]*64+step*m,a[j],b[j]);
            lo=std::min(lo,h);hi=std::max(hi,h);
        }
        Z slope=I(y[2*half]-y[0])*8*B/rad[j];
        assert(std::abs(slope)<J*2);
        Z mn=J*4,mx=-J*4;
        for(int m=-half;m<=half;m++){
            Z v=y[m+half]-(I(slope)*step*m)/S;
            mn=std::min(mn,v);mx=std::max(mx,v);
        }
        out[5*x]=lo;out[5*x+1]=hi;out[5*x+2]=mn;out[5*x+3]=mx;out[5*x+4]=slope;
    }
}
