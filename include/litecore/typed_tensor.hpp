#pragma once
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>
namespace litecore {
template<class T> class BasicTensor {
 static_assert(std::is_arithmetic_v<T>,"BasicTensor requires an arithmetic dtype");
 std::vector<std::size_t> shape_; std::vector<T> data_;
 static std::size_t count(const std::vector<std::size_t>& s){std::size_t n=1;for(auto d:s){if(!d||n>std::numeric_limits<std::size_t>::max()/d)throw std::invalid_argument("invalid tensor shape");n*=d;}return n;}
public:
 BasicTensor(std::vector<std::size_t> shape,std::vector<T> values):shape_(std::move(shape)),data_(std::move(values)){if(count(shape_)!=data_.size())throw std::invalid_argument("data size does not match shape");}
 const auto& shape()const{return shape_;} const auto& values()const{return data_;} std::size_t size()const{return data_.size();}
 T sum()const{T v{};for(auto x:data_)v+=x;return v;}
 T at(const std::vector<std::size_t>& ix)const{if(ix.size()!=shape_.size())throw std::invalid_argument("index rank mismatch");std::size_t p=0;for(std::size_t i=0;i<ix.size();++i){if(ix[i]>=shape_[i])throw std::out_of_range("tensor index");p=p*shape_[i]+ix[i];}return data_[p];}
};
using Tensor64=BasicTensor<double>; using IntTensor=BasicTensor<std::int32_t>; using Int64Tensor=BasicTensor<std::int64_t>;
}
