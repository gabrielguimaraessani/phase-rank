// Deterministic rank audit of all small subfamilies of columns.
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <algorithm>
#include <cassert>
#include <cstdio>
using I=uint64_t;
constexpr I p=(1ull<<31)-1;
static inline I modp(I x){
  x=(x&p)+(x>>31);x=(x&p)+(x>>31);
  return x>=p ? x-p : x;
}
struct alignas(64) Mat {I m[64][128];};
struct Walk{
  Mat* block;int g,stop[130],N;
  I ncomb=0;
  // Last two ungrouped columns must remain independent in the quotient.
  bool terminal(Mat& a,int rows,int L){
    ++ncomb;
    for(int i=L;i<N;i++){
      int k=0;while(k<rows && a.m[k][i]==0)k++;
      if(k==rows){fprintf(stderr,"singleton i=%d r=%d n=%d\n",i,rows,N);return false;}
      for(int j=i+1;j<N;j++){
        int h=k?0:1;
        for(;h<rows;h++){
          if(modp(a.m[h][j]*a.m[k][i]+(p-a.m[h][i])*a.m[k][j])!=0)break;
        }
        if(h==rows){fprintf(stderr,"pair i=%d j=%d r=%d n=%d\n",i,j,rows,N);return false;}
      }
    }
    return true;
  }
  bool visit(int first,int count,int rows){
    Mat &a=block[count];
    if(!count)return terminal(a,rows,stop[first]);
    Mat &b=block[count-1];
    for(int z=first;z<=g-count;z++){
      int lo=stop[z],hi=stop[z+1];
      int r=rows;
      for(int j=lo;j<hi;j++){
        Mat &s=(j==lo?a:b);
        int k=r-1;
        while(k>=0 && !s.m[k][j])--k;
        if(k<0){fprintf(stderr,"pivot j=%d, r=%d n=%d\n",j,r,N);return false;}
        I pivot=s.m[k][j];
        I pivotrow[128];for(int t=j+1;t<N;t++)pivotrow[t]=s.m[k][t];
        for(int i=0;i<r-1;i++){
          int ii=(i==k?r-1:i);
          I f=p-s.m[ii][j];
          for(int t=j+1;t<N;t++) b.m[i][t]=modp(pivot*s.m[ii][t]+f*pivotrow[t]);
        }
        --r;
      }
      if(!visit(z+1,count-1,r))return false;
    }
    return true;
  }
};
extern "C" long test(I* input,int n,int k,int groups,int rows){
  assert(2<=k&&k<=rows&&rows<=64&&n<=128&&groups>=k-2&&groups<=n);
  Walk q;
  q.g=groups;q.N=n;q.block=new Mat[k-1];
  for(int i=0;i<=groups;i++) q.stop[i]=(n*i)/groups;
  int d=k-2;
  assert(d*(n/groups)+std::min(d,n%groups)<=rows-2);
  for(int j=0;j<rows;j++) for(int i=0;i<n;i++) q.block[d].m[j][i]=input[j*n+i];
  bool result=q.visit(0,d,rows);
  delete[] q.block;
  return result?q.ncomb:-q.ncomb;
}
