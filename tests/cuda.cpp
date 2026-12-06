#include <litecore/cuda.hpp>
#include <litecore/litecore.hpp>
#include <litecore/device_tensor.hpp>
#include <cmath>
#include <iostream>
#include <stdexcept>
int main(){if(!litecore::cuda::available()){std::cout<<"No CUDA device; skipped\n";return 77;}auto c=litecore::cuda::matmul({1,2,3,4},{5,6,7,8},2,2,2);if(std::fabs(c[0]-19)>1e-5||std::fabs(c[3]-50)>1e-5)throw std::runtime_error("CUDA matmul mismatch");auto s=litecore::cuda::add({1,2},{3,4});if(s[0]!=4||s[1]!=6)throw std::runtime_error("CUDA add mismatch");auto a=litecore::DeviceTensor({2,2},{1,2,3,4},litecore::Device::cuda);auto b=litecore::DeviceTensor({2,1},{2,1},litecore::Device::cuda);auto d=litecore::DeviceTensor::matmul(a,b);if(d.device()!=litecore::Device::cuda||d.values()[1]!=10)throw std::runtime_error("device dispatch mismatch");litecore::DeviceAutogradTensor ta(litecore::DeviceTensor({1,2},{1,2},litecore::Device::cuda),true),tb(litecore::DeviceTensor({2,1},{3,4},litecore::Device::cuda));auto loss=litecore::DeviceAutogradTensor::matmul(ta,tb).sum();loss.backward();if(std::fabs(ta.grad()[1]-4)>1e-5)throw std::runtime_error("CUDA autodiff mismatch");std::cout<<"CUDA checks passed\n";}
