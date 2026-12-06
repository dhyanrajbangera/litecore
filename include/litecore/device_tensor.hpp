#pragma once
#ifdef LITECORE_HAS_CUDA
#include <litecore/cuda.hpp>
#endif
#include <stdexcept>
#include <vector>
namespace litecore {
enum class Device { cpu, cuda };
class DeviceTensor {
 std::vector<std::size_t> shape_; mutable std::vector<float> data_; Device device_;
#ifdef LITECORE_HAS_CUDA
 cuda::Buffer gpu_;
 DeviceTensor(std::vector<std::size_t> s,cuda::Buffer b):shape_(std::move(s)),device_(Device::cuda),gpu_(std::move(b)){}
#endif
 std::size_t count()const{std::size_t n=1;for(auto x:shape_)n*=x;return n;}
public:
 DeviceTensor(std::vector<std::size_t> s,std::vector<float> d,Device dev=Device::cpu):shape_(std::move(s)),data_(std::move(d)),device_(Device::cpu){if(count()!=data_.size())throw std::invalid_argument("shape and storage mismatch");if(dev==Device::cuda){
#ifdef LITECORE_HAS_CUDA
 if(!cuda::available())throw std::runtime_error("CUDA device unavailable");gpu_=cuda::upload(data_);data_.clear();device_=Device::cuda;
#else
 throw std::runtime_error("Litecore built without CUDA support");
#endif
 }}
 Device device()const noexcept{return device_;}const auto& shape()const noexcept{return shape_;}
 const std::vector<float>& values()const{
#ifdef LITECORE_HAS_CUDA
 if(device_==Device::cuda&&data_.empty()&&count())data_=cuda::download(gpu_);
#endif
 return data_;}
 DeviceTensor to(Device d)const{if(d==device_)return *this;return DeviceTensor(shape_,values(),d);}
 friend DeviceTensor add(const DeviceTensor& a,const DeviceTensor& b){if(a.shape_!=b.shape_)throw std::invalid_argument("device add requires equal shapes");
#ifdef LITECORE_HAS_CUDA
 if(a.device_==Device::cuda||b.device_==Device::cuda){auto ag=a.device_==Device::cuda?a.gpu_:cuda::upload(a.values());auto bg=b.device_==Device::cuda?b.gpu_:cuda::upload(b.values());return DeviceTensor(a.shape_,cuda::add(ag,bg));}
#endif
 std::vector<float> y(a.values().size());for(std::size_t i=0;i<y.size();++i)y[i]=a.values()[i]+b.values()[i];return DeviceTensor(a.shape_,std::move(y));}
 static DeviceTensor matmul(const DeviceTensor& a,const DeviceTensor& b){if(a.shape_.size()!=2||b.shape_.size()!=2||a.shape_[1]!=b.shape_[0])throw std::invalid_argument("matmul expects [m,k] and [k,n]");auto m=a.shape_[0],k=a.shape_[1],n=b.shape_[1];
#ifdef LITECORE_HAS_CUDA
 if(a.device_==Device::cuda||b.device_==Device::cuda){auto ag=a.device_==Device::cuda?a.gpu_:cuda::upload(a.values());auto bg=b.device_==Device::cuda?b.gpu_:cuda::upload(b.values());return DeviceTensor({m,n},cuda::matmul(ag,bg,m,k,n));}
#endif
 std::vector<float> y(m*n);for(std::size_t i=0;i<m;++i)for(std::size_t x=0;x<k;++x)for(std::size_t j=0;j<n;++j)y[i*n+j]+=a.values()[i*k+x]*b.values()[x*n+j];return DeviceTensor({m,n},std::move(y));}
};
}
