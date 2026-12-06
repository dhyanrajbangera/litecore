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

class DeviceAutogradTensor {
 struct Node { DeviceTensor value;std::vector<float> grad;bool track;std::vector<std::pair<std::shared_ptr<Node>,std::function<void(const std::vector<float>&)>>> edges;explicit Node(DeviceTensor v,bool t):value(std::move(v)),track(t){} };
 std::shared_ptr<Node> n_;
 explicit DeviceAutogradTensor(std::shared_ptr<Node> n):n_(std::move(n)){}
public:
 explicit DeviceAutogradTensor(DeviceTensor x,bool requires_grad=false):n_(std::make_shared<Node>(std::move(x),requires_grad)){}
 const DeviceTensor& value()const{return n_->value;}const std::vector<float>& grad()const{return n_->grad;}
 static DeviceAutogradTensor add(const DeviceAutogradTensor&a,const DeviceAutogradTensor&b){if(a.value().shape()!=b.value().shape())throw std::invalid_argument("device add shape mismatch");std::vector<float> v(a.value().values().size());for(std::size_t i=0;i<v.size();++i)v[i]=a.value().values()[i]+b.value().values()[i];auto out=DeviceAutogradTensor(DeviceTensor(a.value().shape(),std::move(v),a.value().device()),a.n_->track||b.n_->track);if(a.n_->track){auto p=a.n_;out.n_->edges.push_back({p,[p](const auto&g){if(p->grad.empty())p->grad.assign(p->value.values().size(),0);for(std::size_t i=0;i<g.size();++i)p->grad[i]+=g[i];}});}if(b.n_->track){auto p=b.n_;out.n_->edges.push_back({p,[p](const auto&g){if(p->grad.empty())p->grad.assign(p->value.values().size(),0);for(std::size_t i=0;i<g.size();++i)p->grad[i]+=g[i];}});}return out;}
 static DeviceAutogradTensor matmul(const DeviceAutogradTensor&a,const DeviceAutogradTensor&b){auto y=DeviceTensor::matmul(a.value(),b.value());auto m=a.value().shape()[0],k=a.value().shape()[1],n=b.value().shape()[1];auto out=DeviceAutogradTensor(std::move(y),a.n_->track||b.n_->track);if(a.n_->track){auto p=a.n_,q=b.n_;out.n_->edges.push_back({p,[p,q,m,k,n](const auto&g){const auto&bv=q->value.values();if(p->grad.empty())p->grad.assign(m*k,0);for(std::size_t i=0;i<m;++i)for(std::size_t x=0;x<k;++x)for(std::size_t j=0;j<n;++j)p->grad[i*k+x]+=g[i*n+j]*bv[x*n+j];}});}if(b.n_->track){auto p=b.n_,q=a.n_;out.n_->edges.push_back({p,[p,q,m,k,n](const auto&g){const auto&av=q->value.values();if(p->grad.empty())p->grad.assign(k*n,0);for(std::size_t x=0;x<k;++x)for(std::size_t j=0;j<n;++j)for(std::size_t i=0;i<m;++i)p->grad[x*n+j]+=av[i*k+x]*g[i*n+j];}});}return out;}
 DeviceAutogradTensor sum()const{float total=0;for(float x:n_->value.values())total+=x;auto out=DeviceAutogradTensor(DeviceTensor({}, {total},n_->value.device()),n_->track);if(n_->track){auto p=n_;out.n_->edges.push_back({p,[p](const auto&g){if(p->grad.empty())p->grad.assign(p->value.values().size(),0);for(auto&x:p->grad)x+=g[0];}});}return out;}
 void backward(){if(n_->value.values().size()!=1||!n_->track)throw std::invalid_argument("backward requires a tracked scalar");std::vector<std::shared_ptr<Node>> order,seen;std::function<void(std::shared_ptr<Node>)> visit=[&](auto p){if(std::find(seen.begin(),seen.end(),p)!=seen.end())return;seen.push_back(p);for(auto&e:p->edges)visit(e.first);order.push_back(p);};visit(n_);for(auto&p:order)if(p!=n_&&!p->edges.empty())p->grad.assign(p->value.values().size(),0);if(n_->grad.empty())n_->grad.assign(1,0);n_->grad[0]+=1;for(auto i=order.rbegin();i!=order.rend();++i)for(auto&e:(*i)->edges)e.second((*i)->grad);}
};
}
