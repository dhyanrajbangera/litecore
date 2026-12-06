#include <litecore/litecore.hpp>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <vector>
#ifdef LITECORE_HAVE_EIGEN
#include <Eigen/Dense>
#endif
int main(){using clock=std::chrono::steady_clock;constexpr int n=256;std::vector<float> av(n*n),bv(n*n);for(int i=0;i<n*n;++i){av[i]=float((i*17)%101-50)/50.0f;bv[i]=float((i*31)%97-48)/48.0f;}litecore::Tensor a({n,n},av),b({n,n},bv);for(int i=0;i<5;++i)(void)litecore::Tensor::matmul(a,b);std::vector<double> own;litecore::Tensor c=litecore::Tensor::matmul(a,b);for(int i=0;i<25;++i){auto t=clock::now();c=litecore::Tensor::matmul(a,b);own.push_back(std::chrono::duration<double,std::milli>(clock::now()-t).count());}std::sort(own.begin(),own.end());std::cout<<"Litecore 256x256 median ms="<<own[own.size()/2]<<" checksum="<<c.values()[0]<<"\n";
#ifdef LITECORE_HAVE_EIGEN
 Eigen::Map<const Eigen::Matrix<float,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor>> ea(av.data(),n,n),eb(bv.data(),n,n);Eigen::Matrix<float,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor> ec(n,n);std::vector<double> ref;for(int i=0;i<5;++i)ec.noalias()=ea*eb;for(int i=0;i<25;++i){auto t=clock::now();ec.noalias()=ea*eb;ref.push_back(std::chrono::duration<double,std::milli>(clock::now()-t).count());}std::sort(ref.begin(),ref.end());std::cout<<"Eigen median ms="<<ref[ref.size()/2]<<" checksum="<<ec(0,0)<<" abs_error="<<std::abs(ec(0,0)-c.values()[0])<<"\n";
#else
 std::cout<<"Eigen not found; comparison skipped\n";
#endif
}
