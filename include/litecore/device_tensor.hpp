#pragma once
#ifdef LITECORE_HAS_CUDA
#include <litecore/cuda.hpp>
#endif
#include <stdexcept>
#include <vector>
namespace litecore {
enum class Device { cpu, cuda };
class DeviceTensor {
 std::vector<std::size_t> shape_; std::vector<float> data_; Device device_;
public:
 DeviceTensor(std::vector<std::size_t> s,std::vector<float> d,Device dev=Device::cpu):shape_(std::move(s)),data_(std::move(d)),device_(dev){std::size_t n=1;for(auto x:shape_){if(!x||n>static_cast<std::size_t>(-1)/x)throw std::invalid_argument("invalid shape");n*=x;}if(n!=data_.size())throw std::invalid_argument("shape and storage mismatch");if(dev==Device::cuda){
#ifdef LITECORE_HAS_CUDA
if(!cuda::available())throw std::runtime_error("CUDA device unavailable");
#else
throw std::runtime_error("Litecore built without CUDA support");
#endif
}}
 Device device()const noexcept{return device_;}const auto& shape()const noexcept{return shape_;}const auto& values()const noexcept{return data_;}
 DeviceTensor to(Device d)const{return DeviceTensor(shape_,data_,d);}
 friend DeviceTensor add(const DeviceTensor& a,const DeviceTensor& b){if(a.shape_!=b.shape_)throw std::invalid_argument("device add requires equal shapes");if(a.device_==Device::cuda||b.device_==Device::cuda){
#ifdef LITECORE_HAS_CUDA
return DeviceTensor(a.shape_,cuda::add(a.data_,b.data_),Device::cuda);
#else
throw std::runtime_error("Litecore built without CUDA support");
#endif
}std::vector<float> y(a.data_.size());for(std::size_t i=0;i<y.size();++i)y[i]=a.data_[i]+b.data_[i];return DeviceTensor(a.shape_,std::move(y));}
 static DeviceTensor matmul(const DeviceTensor& a,const DeviceTensor& b){if(a.shape_.size()!=2||b.shape_.size()!=2||a.shape_[1]!=b.shape_[0])throw std::invalid_argument("matmul expects [m,k] and [k,n]");auto m=a.shape_[0],k=a.shape_[1],n=b.shape_[1];if(a.device_==Device::cuda||b.device_==Device::cuda){
#ifdef LITECORE_HAS_CUDA
return DeviceTensor({m,n},cuda::matmul(a.data_,b.data_,m,k,n),Device::cuda);
#else
throw std::runtime_error("Litecore built without CUDA support");
#endif
}std::vector<float> y(m*n);for(std::size_t i=0;i<m;++i)for(std::size_t x=0;x<k;++x)for(std::size_t j=0;j<n;++j)y[i*n+j]+=a.data_[i*k+x]*b.data_[x*n+j];return DeviceTensor({m,n},std::move(y));}
};
}
