#include <litecore/cuda.hpp>
#include <cmath>
#include <iostream>
#include <stdexcept>
int main(){if(!litecore::cuda::available()){std::cout<<"No CUDA device; skipped\n";return 77;}auto c=litecore::cuda::matmul({1,2,3,4},{5,6,7,8},2,2,2);if(std::fabs(c[0]-19)>1e-5||std::fabs(c[3]-50)>1e-5)throw std::runtime_error("CUDA matmul mismatch");auto s=litecore::cuda::add({1,2},{3,4});if(s[0]!=4||s[1]!=6)throw std::runtime_error("CUDA add mismatch");std::cout<<"CUDA checks passed\n";}
