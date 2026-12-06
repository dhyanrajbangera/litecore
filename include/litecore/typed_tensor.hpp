#pragma once
#include <algorithm>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>
namespace litecore {
template<class T> class BasicTensor {
 static_assert(std::is_arithmetic_v<T>,"BasicTensor requires arithmetic dtype");
 struct State {std::vector<std::size_t> shape;std::vector<T> data,grad;bool track=false;std::vector<std::pair<std::shared_ptr<State>,std::function<void(const std::vector<T>&)>>> edges;};
 std::shared_ptr<State> s_;
 static std::size_t count(const std::vector<std::size_t>& sh){std::size_t n=1;for(auto d:sh){if(!d||n>std::numeric_limits<std::size_t>::max()/d)throw std::invalid_argument("invalid tensor shape");n*=d;}return n;}
 template<class F,class DA,class DB> BasicTensor binary(const BasicTensor& b,F f,DA da,DB db)const{if(s_->shape!=b.s_->shape)throw std::invalid_argument("typed tensor shapes must match");if constexpr(!std::is_floating_point_v<T>){if(s_->track||b.s_->track)throw std::invalid_argument("integer tensors cannot track gradients");}std::vector<T> y(size());for(std::size_t i=0;i<size();++i)y[i]=f(s_->data[i],b.s_->data[i]);BasicTensor out(s_->shape,std::move(y),s_->track||b.s_->track);if(s_->track){auto p=s_;out.s_->edges.push_back({p,[p,da,bp=b.s_](const auto& g){if(p->grad.empty())p->grad.assign(p->data.size(),0);for(std::size_t i=0;i<g.size();++i)p->grad[i]+=g[i]*da(p->data[i],bp->data[i]);}});}if(b.s_->track){auto p=b.s_;out.s_->edges.push_back({p,[p,db,ap=s_](const auto& g){if(p->grad.empty())p->grad.assign(p->data.size(),0);for(std::size_t i=0;i<g.size();++i)p->grad[i]+=g[i]*db(ap->data[i],p->data[i]);}});}return out;}
public:
 BasicTensor(std::vector<std::size_t> shape,std::vector<T> values,bool requires_grad=false):s_(std::make_shared<State>()){if(count(shape)!=values.size())throw std::invalid_argument("data size does not match shape");if(requires_grad&&!std::is_floating_point_v<T>)throw std::invalid_argument("integer tensors cannot track gradients");s_->shape=std::move(shape);s_->data=std::move(values);s_->track=requires_grad;}
 const auto& shape()const{return s_->shape;}const auto& values()const{return s_->data;}const auto& grad()const{return s_->grad;}bool requires_grad()const{return s_->track;}std::size_t size()const{return s_->data.size();}
 T sum_value()const{T v{};for(auto x:s_->data)v+=x;return v;}
 T at(const std::vector<std::size_t>& ix)const{if(ix.size()!=shape().size())throw std::invalid_argument("index rank mismatch");std::size_t p=0;for(std::size_t i=0;i<ix.size();++i){if(ix[i]>=shape()[i])throw std::out_of_range("tensor index");p=p*shape()[i]+ix[i];}return s_->data[p];}
 BasicTensor operator+(const BasicTensor& b)const{return binary(b,[](T a,T c){return a+c;},[](T,T){return T(1);},[](T,T){return T(1);});}
 BasicTensor operator-(const BasicTensor& b)const{return binary(b,[](T a,T c){return a-c;},[](T,T){return T(1);},[](T,T){return T(-1);});}
 BasicTensor operator*(const BasicTensor& b)const{return binary(b,[](T a,T c){return a*c;},[](T,T c){return c;},[](T a,T){return a;});}
 BasicTensor sum()const{BasicTensor out({},std::vector<T>{sum_value()},s_->track);if(s_->track){auto p=s_;out.s_->edges.push_back({p,[p](const auto& g){if(p->grad.empty())p->grad.assign(p->data.size(),0);for(auto& x:p->grad)x+=g[0];}});}return out;}
 void zero_grad(){s_->grad.assign(size(),T{});}
 void backward(){if constexpr(!std::is_floating_point_v<T>)throw std::logic_error("integer tensors have no gradients");else{if(size()!=1||!s_->track)throw std::invalid_argument("backward requires a tracked scalar");std::vector<std::shared_ptr<State>> order,seen;std::function<void(std::shared_ptr<State>)> visit=[&](auto p){if(std::find(seen.begin(),seen.end(),p)!=seen.end())return;seen.push_back(p);for(auto&e:p->edges)visit(e.first);order.push_back(p);};visit(s_);for(auto&p:order)if(p!=s_&&!p->edges.empty())p->grad.assign(p->data.size(),T{});if(s_->grad.empty())s_->grad.assign(1,T{});s_->grad[0]+=T(1);for(auto i=order.rbegin();i!=order.rend();++i)for(auto&e:(*i)->edges)e.second((*i)->grad);}}
};
using Tensor64=BasicTensor<double>;using IntTensor=BasicTensor<std::int32_t>;using Int64Tensor=BasicTensor<std::int64_t>;
}
