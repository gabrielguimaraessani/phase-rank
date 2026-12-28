// GCC, Linux x86. A batch of images is streamed, one prediction at a time.
#include <cmath>
#include <chrono>
#include <algorithm>
#include <xmmintrin.h>
#include <cfenv>
extern "C" int mode(){return fegetround()==FE_TONEAREST&&(_mm_getcsr()&((1<<15)|(1<<6)))==0;}
#include <immintrin.h>
// All affine sums use the same accumulation order as generic.cpp.
template<int R>
static inline void proj(const float* __restrict__ x,const float* __restrict__ A,float* __restrict__ low){
    __m256 u=_mm256_setzero_ps(),v=u,w=u;
    for(int i=0;i<64;i++){
        auto a=_mm256_set1_ps(x[i]);
        u=_mm256_add_ps(u,_mm256_mul_ps(a,_mm256_loadu_ps(A+i*R)));
        if constexpr (R>=16)v=_mm256_add_ps(v,_mm256_mul_ps(a,_mm256_loadu_ps(A+i*R+8)));
        if constexpr (R>=24)w=_mm256_add_ps(w,_mm256_mul_ps(a,_mm256_loadu_ps(A+i*R+16)));
    }
    _mm256_storeu_ps(low,u);
    if constexpr (R>=16)_mm256_storeu_ps(low+8,v);
    if constexpr (R>=24)_mm256_storeu_ps(low+16,w);
}
static inline void dense(const float* __restrict__ x,const float* __restrict__ A,const float* __restrict__ b,float* __restrict__ out,int in,int n){
    int j=0;
    for(;j+32<=n;j+=32){
        __m256 u=_mm256_loadu_ps(b+j),v=_mm256_loadu_ps(b+j+8),w=_mm256_loadu_ps(b+j+16),z=_mm256_loadu_ps(b+j+24);
        for(int i=0;i<in;i++){
            auto a=_mm256_set1_ps(x[i]); auto q=A+i*n+j;
            u=_mm256_add_ps(u,_mm256_mul_ps(a,_mm256_loadu_ps(q)));
            v=_mm256_add_ps(v,_mm256_mul_ps(a,_mm256_loadu_ps(q+8)));
            w=_mm256_add_ps(w,_mm256_mul_ps(a,_mm256_loadu_ps(q+16)));
            z=_mm256_add_ps(z,_mm256_mul_ps(a,_mm256_loadu_ps(q+24)));
        }
        _mm256_storeu_ps(out+j,u); _mm256_storeu_ps(out+j+8,v);
        _mm256_storeu_ps(out+j+16,w); _mm256_storeu_ps(out+j+24,z);
    }
    if(j<n){
        __m256 u=_mm256_loadu_ps(b+j),v=_mm256_loadu_ps(b+j+8);
        for(int i=0;i<in;i++){
            auto a=_mm256_set1_ps(x[i]); auto q=A+i*n+j;
            u=_mm256_add_ps(u,_mm256_mul_ps(a,_mm256_loadu_ps(q)));
            v=_mm256_add_ps(v,_mm256_mul_ps(a,_mm256_loadu_ps(q+8)));
        }
        _mm256_storeu_ps(out+j,u);_mm256_storeu_ps(out+j+8,v);
    }
}
static inline void quartic(const float* __restrict__ p,float* __restrict__ t,int n){
    for(int i=0;i<n;i+=16)for(int j=i;j<i+16;j++){
        float x=t[j],s=x*x;
        t[j]=(2.f*x)*(1.f+p[0]*s)/(1.f+s*(p[1]+s*p[2]));
    }
}
static inline void degree8(const float* __restrict__ q,float* __restrict__ t,int n,bool original){
    for(int i=0;i<n;i+=16)for(int j=i;j<i+16;j++){
        float x=original?t[j]*.5f:t[j],s=1.f+x*x,z=s*s;
        float y=q[j+7*n];
        for(int k=6;k>=0;k--)y=y*x+q[j+n*k];
        t[j]=y/(z*z);
    }
}
static __attribute__((noinline)) void one(const float*x,const float*A,const float*B,const float*b,const float*p,const float*V,const float*d,float*y,int n,int r,int kind){
    alignas(64) float low[24],t[128];
    if(!r)dense(x,A,b,t,64,n);
    else{
        if(r==8)proj<8>(x,A,low);
        else if(r==16)proj<16>(x,A,low);
        else proj<24>(x,A,low);
        dense(low,B,b,t,r,n);
    }
    if(kind==0)degree8(p,t,n,!r);
    else if(kind==1)quartic(p,t,n);
    else if(kind==2){int k=(n/32)*16;quartic(p,t,k);quartic(p+3,t+k,n-k);}
    else for(int j=0;j<n;j++)t[j]=std::tanh(2.f*t[j]);
    std::copy_n(d,10,y);
    for(int i=0;i<n;i++)for(int k=0;k<10;k++)y[k]+=t[i]*V[10*i+k];
}
extern "C" double run(const float*x,const float*A,const float*B,const float*b,const float*p,const float*V,const float*d,float*y,int n,int r,int kind,int N,int repeat){
    auto t0=std::chrono::steady_clock::now();
    for(int a=0;a<repeat;a++){
        for(int i=0;i<N;i++)one(x+64*i,A,B,b,p,V,d,y+10*i,n,r,kind);
        asm volatile("":::"memory");
    }
    return std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-t0).count()/(N*repeat);
}
