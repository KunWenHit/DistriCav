#include <cuda_runtime.h>
#include <stdint.h>
template<int W>
__global__ void csr(int n,int f,const int64_t* ptr,const int64_t* col,const float* val,const float* x,float* y){
  int i=blockIdx.x,l=threadIdx.x,b=threadIdx.y,c=blockIdx.y*32+l;
  __shared__ float sums[W][32];
  float a=0;
  int k=(int)ptr[i]+b,last=(int)ptr[i+1];
  if(c<f){
    for(;k<last;k+=W)a=fmaf(val[k],x[(int)col[k]*f+c],a);
  }
  sums[b][l]=a; __syncthreads();
  if(!b && c<f){
    #pragma unroll
    for(int j=1;j<W;++j)a+=sums[j][l];
    y[i*f+c]=a;
  }
}
extern "C" int sp(int n,int f,const int64_t* ptr,const int64_t* col,const float* val,const float* x,float* y,cudaStream_t stream){
  csr<8><<<dim3(n,(f+31)/32),dim3(32,8),0,stream>>>(n,f,ptr,col,val,x,y);
  return (int)cudaGetLastError();
}
