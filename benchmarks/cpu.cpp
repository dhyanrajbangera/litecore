#include <litecore/litecore.hpp>
#include <chrono>
#include <iostream>
int main(){using namespace litecore;constexpr std::size_t n=256;auto a=Tensor::randn({n,n},1),b=Tensor::randn({n,n},2);auto t=std::chrono::steady_clock::now();auto c=Tensor::matmul(a,b);auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();std::cout<<"matmul "<<n<<"x"<<n<<": "<<ms<<" ms; checksum "<<c.values()[0]<<"\n";}
