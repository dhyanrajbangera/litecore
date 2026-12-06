#include <litecore/litecore.hpp>
#include <chrono>
#include <iostream>
#ifdef LITECORE_HAVE_EIGEN
#include <Eigen/Dense>
#endif
int main(){using clock=std::chrono::steady_clock;constexpr int n=256;litecore::Tensor a=litecore::Tensor::randn({n,n},17),b=litecore::Tensor::randn({n,n},29);auto t=clock::now();auto c=litecore::Tensor::matmul(a,b);auto own=std::chrono::duration<double,std::milli>(clock::now()-t).count();std::cout<<"Litecore ms="<<own<<" checksum="<<c.values()[0]<<"\n";
#ifdef LITECORE_HAVE_EIGEN
 Eigen::Map<const Eigen::Matrix<float,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor>> ea(a.values().data(),n,n),eb(b.values().data(),n,n);Eigen::MatrixXf ec(n,n);t=clock::now();ec.noalias()=ea*eb;auto ref=std::chrono::duration<double,std::milli>(clock::now()-t).count();std::cout<<"Eigen ms="<<ref<<" checksum="<<ec(0,0)<<" abs_error="<<std::abs(ec(0,0)-c.values()[0])<<"\n";
#else
 std::cout<<"Eigen not found; reference comparison skipped\n";
#endif
}
