#include <cuda_runtime.h>
#include <litecore/cuda.hpp>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstddef>

namespace litecore::cuda {
struct Storage { float* p=nullptr; explicit Storage(std::size_t n){if(n){auto e=cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(float));if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}}~Storage(){if(p)cudaFree(p);} };
namespace {
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
struct TempBuffer { float* p=nullptr; explicit TempBuffer(std::size_t n){if(n)check(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(float)));} ~TempBuffer(){if(p)cudaFree(p);} TempBuffer(const TempBuffer&)=delete;TempBuffer& operator=(const TempBuffer&)=delete; };
__global__ void add_kernel(const float* a,const float* b,float* y,std::size_t n){auto i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)y[i]=a[i]+b[i];}
__global__ void mm_kernel(const float* a,const float* b,float* c,std::size_t m,std::size_t k,std::size_t n){auto j=blockIdx.x*blockDim.x+threadIdx.x;auto i=blockIdx.y*blockDim.y+threadIdx.y;if(i<m&&j<n){float s=0;for(std::size_t x=0;x<k;++x)s+=a[i*k+x]*b[x*n+j];c[i*n+j]=s;}}
}
bool available() noexcept {int n=0;return cudaGetDeviceCount(&n)==cudaSuccess&&n>0;}
Buffer::Buffer(std::shared_ptr<Storage> p,std::size_t n):storage_(std::move(p)),size_(n){}
Buffer upload(const std::vector<float>& x){auto p=std::make_shared<Storage>(x.size());if(!x.empty())check(cudaMemcpy(p->p,x.data(),x.size()*sizeof(float),cudaMemcpyHostToDevice));return Buffer(std::move(p),x.size());}
std::vector<float> download(const Buffer& x){if(!x.storage_)throw std::invalid_argument("empty CUDA buffer");std::vector<float> y(x.size_);if(!y.empty())check(cudaMemcpy(y.data(),x.storage_->p,y.size()*sizeof(float),cudaMemcpyDeviceToHost));return y;}
Buffer add(const Buffer& a,const Buffer& b){if(!a.storage_||!b.storage_||a.size_!=b.size_)throw std::invalid_argument("CUDA buffer add size mismatch");auto y=std::make_shared<Storage>(a.size_);if(a.size_){add_kernel<<<(a.size_+255)/256,256>>>(a.storage_->p,b.storage_->p,y->p,a.size_);check(cudaGetLastError());check(cudaDeviceSynchronize());}return Buffer(std::move(y),a.size_);}
Buffer matmul(const Buffer& a,const Buffer& b,std::size_t m,std::size_t k,std::size_t n){if(!a.storage_||!b.storage_||!m||!k||!n||a.size_!=m*k||b.size_!=k*n)throw std::invalid_argument("CUDA buffer matmul shape mismatch");auto c=std::make_shared<Storage>(m*n);dim3 block(16,16),grid((n+15)/16,(m+15)/16);mm_kernel<<<grid,block>>>(a.storage_->p,b.storage_->p,c->p,m,k,n);check(cudaGetLastError());check(cudaDeviceSynchronize());return Buffer(std::move(c),m*n);}
void add(const float* a,const float* b,float* out,std::size_t n){if(!n)return;TempBuffer da(n),db(n),dy(n);check(cudaMemcpy(da.p,a,n*sizeof(float),cudaMemcpyHostToDevice));check(cudaMemcpy(db.p,b,n*sizeof(float),cudaMemcpyHostToDevice));add_kernel<<<(n+255)/256,256>>>(da.p,db.p,dy.p,n);check(cudaGetLastError());check(cudaDeviceSynchronize());check(cudaMemcpy(out,dy.p,n*sizeof(float),cudaMemcpyDeviceToHost));}
std::vector<float> add(const std::vector<float>& a,const std::vector<float>& b){if(a.size()!=b.size())throw std::invalid_argument("CUDA add size mismatch");std::vector<float> y(a.size());add(a.data(),b.data(),y.data(),a.size());return y;}
std::vector<float> matmul(const std::vector<float>& a,const std::vector<float>& b,std::size_t m,std::size_t k,std::size_t n){if(!m||!k||!n||a.size()!=m*k||b.size()!=k*n)throw std::invalid_argument("CUDA matmul shape mismatch");TempBuffer da(a.size()),db(b.size()),dc(m*n);check(cudaMemcpy(da.p,a.data(),a.size()*sizeof(float),cudaMemcpyHostToDevice));check(cudaMemcpy(db.p,b.data(),b.size()*sizeof(float),cudaMemcpyHostToDevice));dim3 block(16,16),grid((n+15)/16,(m+15)/16);mm_kernel<<<grid,block>>>(da.p,db.p,dc.p,m,k,n);check(cudaGetLastError());check(cudaDeviceSynchronize());std::vector<float> c(m*n);check(cudaMemcpy(c.data(),dc.p,c.size()*sizeof(float),cudaMemcpyDeviceToHost));return c;}
}
