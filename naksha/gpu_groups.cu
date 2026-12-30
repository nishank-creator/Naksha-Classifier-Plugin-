// Exact 3-D radius graph. Sorted cells bound the search; components are
// identified by their minimum original row, independently of scheduling.
#include <cuda_runtime.h>
#include <stdint.h>
using Key = long long;
__device__ int root(int* parents, int i) {
    for (;;) {
        int next = atomicAdd(parents + i, 0);
        if (next == i) return i;
        i = next;
    }
}
__global__ void init(int* parents, int n) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < n) parents[i] = i;
}
__global__ void join(const double3* pts, const Key* keys, const int* ids,
                     int n, Key sx, Key sy, double limit, int* parents) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    double3 a=pts[i];
    for (int dx=-1;dx<=0;++dx)
    for (int dy=-1;dy<=1;++dy)
    for (int dz=-1;dz<=1;++dz) {
        Key goal=keys[i]+dx*sx+dy*sy+dz;
        if (goal>keys[i]) continue;
        int left=0,right=i;
        while (left<right) {
            int mid=left+(right-left)/2;
            if(keys[mid]<goal) left=mid+1; else right=mid;
        }
        for(int j=left;j<i && keys[j]==goal;++j) {
            double3 b=pts[j];
            double x=a.x-b.x,y=a.y-b.y,z=a.z-b.z;
            if (x*x+y*y+z*z>limit) continue;
            int u=ids[i],v=ids[j];
            for (;;) {
                u=root(parents,u); v=root(parents,v);
                if(u==v) break;
                int h=max(u,v),l=min(u,v);
                if(atomicCAS(parents+h,h,l)==h) break;
            }
        }
    }
}
extern "C" __declspec(dllexport) int components(const double3* xyz,const Key* key,
 const int* ids,int n,Key sx,Key sy,double limit,int* out) {
    size_t bytes=size_t(n)*40,freeBytes,total;
    if(cudaMemGetInfo(&freeBytes,&total)!=cudaSuccess || bytes>freeBytes/2) return 0;
    char* buf=nullptr;
    if(cudaMalloc(&buf,bytes)!=cudaSuccess) return 0;
    double3* p=(double3*)buf;
    Key* k=(Key*)(p+n);
    int* rows=(int*)(k+n);
    int* parent=rows+n;
    int ok=0;
    if(cudaMemcpy(p,xyz,n*sizeof(double3),cudaMemcpyHostToDevice)==cudaSuccess &&
       cudaMemcpy(k,key,n*sizeof(Key),cudaMemcpyHostToDevice)==cudaSuccess &&
       cudaMemcpy(rows,ids,n*sizeof(int),cudaMemcpyHostToDevice)==cudaSuccess) {
        init<<<(n+127)/128,128>>>(parent,n);
        if(cudaGetLastError()==cudaSuccess) {
            join<<<(n+127)/128,128>>>(p,k,rows,n,sx,sy,limit,parent);
            ok=cudaGetLastError()==cudaSuccess &&
               cudaMemcpy(out,parent,n*sizeof(int),cudaMemcpyDeviceToHost)==cudaSuccess;
        }
    }
    cudaFree(buf);
    return ok;
}
