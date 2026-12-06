#pragma once
#include <cstddef>
#include <vector>
namespace litecore::cuda {
bool available() noexcept;
void add(const float* a,const float* b,float* out,std::size_t n);
std::vector<float> add(const std::vector<float>& a,const std::vector<float>& b);
std::vector<float> matmul(const std::vector<float>& a,const std::vector<float>& b,std::size_t m,std::size_t k,std::size_t n);
}
