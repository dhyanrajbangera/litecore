#include <litecore/litecore.hpp>
#include <litecore/device_tensor.hpp>
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace litecore;
void check(bool ok,const char* m){if(!ok)throw std::runtime_error(m);}
void near(float a,float b,const char* m){check(std::fabs(a-b)<1e-4f,m);}
int main(){
 Tensor a({2,2},{1,2,3,4},true), b({2},{10,20});
 auto c=a+b; check(c.shape()==std::vector<std::size_t>({2,2}),"broadcast shape"); near(c.values()[3],24,"broadcast value");
 (a*a).sum().backward(); near(a.grad()[2],6,"multiply gradient");
 Tensor m({2,2},{1,2,3,4},true); Tensor n({2,1},{2,1}); (Tensor::matmul(m,n)).sum().backward(); near(m.grad()[0],2,"matmul gradient");
 Tensor t({2,2},{1,2,3,4},true); near(t.transpose().values()[1],3,"transpose"); near(t.sum().values()[0],10,"sum");
 Tensor p({4,2},{0,0,0,1,1,0,1,1}), y({4,1},{0,0,0,1}); Linear layer(2,1,7); SGD opt(.05f);
 auto first=mse(layer.forward(p),y).values()[0];
 for(int i=0;i<300;++i){layer.weight().zero_grad();layer.bias().zero_grad();auto loss=mse(layer.forward(p),y);loss.backward();opt.step(layer);}
 check(mse(layer.forward(p),y).values()[0]<first,"training convergence");
 bool threw=false;try{Tensor({2},{1,2})+Tensor({3},{1,2,3});}catch(const std::invalid_argument&){threw=true;}check(threw,"invalid broadcast");
 auto q=quantize_int8(a); auto dq=dequantize(q); check(std::fabs(dq.values()[0]-a.values()[0])<.02f,"int8 roundtrip");
 Tensor param({1},{1},true);param.zero_grad();auto gradloss=(param*param).sum();gradloss.backward();Adam adam(.1f);adam.step(param);check(param.values()[0]<1,"Adam update");
 Tensor logits({2,2},{2,0,0,2},true),labels({2,2},{1,0,0,1});auto ce=cross_entropy(logits,labels);ce.backward();check(logits.grad().size()==4&&logits.grad()[0]<0,"cross entropy gradients");
 auto norm=Tensor({1,2},{2,4}).layer_norm();near(norm.values()[0],-1,"layer norm");
 Tensor red({2,2},{1,2,3,4},true);auto rs=red.sum(0);check(rs.shape()==std::vector<std::size_t>({2}),"axis reduction shape");near(rs.values()[1],6,"axis reduction value");rs.sum().backward();near(red.grad()[3],1,"axis reduction gradient");
 Sequential seq;seq.add(ReLU{}).add(Sigmoid{});near(seq.forward(Tensor({1},{0})).values()[0],.5f,"sequential");
 auto dropped=Dropout(.5f,9)(Tensor({8},{1,1,1,1,1,1,1,1}));check(dropped.size()==8,"dropout");
 MemoryPool pool;auto block=pool.acquire(32);pool.release(std::move(block));check(pool.cached_bytes()==32&&pool.allocation_count()==1,"memory pool accounting");
 check(layer.parameters().size()==2,"module parameter registry");
 Sequential full;full.add(layer);check(full.parameters().size()==2,"sequential parameter registry");
 Tensor64 precise({2},{1.25,2.5},true);near(static_cast<float>(precise.sum().values()[0]),3.75f,"float64 tensor");(precise*precise).sum().backward();check(std::fabs(precise.grad()[1]-5.0)<1e-9,"float64 autodiff");IntTensor ints({2},{2,3});check(ints.sum().values()[0]==5,"integer tensor");Tensor64 typed_a({2,2},{1,2,3,4},true);auto typed=Tensor64::matmul(Tensor64({1,2},{1,2},true),Tensor64({2,1},{3,4}));near(static_cast<float>(typed.values()[0]),11,"typed matmul");auto axis=typed_a.sum(0);check(axis.shape()==std::vector<std::size_t>({2})&&axis.values()[1]==6,"typed axis reduction");axis.sum().backward();check(typed_a.grad()[3]==1,"typed axis gradient");
 auto qa=quantize_int8(Tensor({2,2},{1,2,3,4})),qb=quantize_int8(Tensor({2,1},{2,1}));auto qc=dequantize(quantized_matmul(qa,qb));check(std::fabs(qc.values()[0]-4)<.1f&&std::fabs(qc.values()[1]-10)<.1f,"quantized matmul");
 auto st0=allocation_stats();{Tensor pooled({32},{std::vector<float>(32,1)});pooled.zero_grad();}auto st1=allocation_stats();check(st1.allocations>st0.allocations,"tensor allocator diagnostics");
 Tensor wd({1},{2},true);wd.zero_grad();wd.backward();SGD decay(.1f,.5f);decay.step(wd);check(wd.values()[0]<2,"weight decay");
 auto da=DeviceTensor({2},{1,2}),db=DeviceTensor({2},{3,4});auto dc=add(da,db);near(dc.values()[1],6,"CPU device dispatch");
 DeviceAutogradTensor va(DeviceTensor({1,2},{1,2}),true),vb(DeviceTensor({2,1},{3,4}));auto loss=DeviceAutogradTensor::matmul(va,vb).sum();loss.backward();near(va.grad()[1],4,"device autograd");
 std::cout<<"Litecore checks passed; training loss "<<mse(layer.forward(p),y).values()[0]<<"\n";
}
