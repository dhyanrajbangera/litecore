#pragma once
#include <cstddef>
#include <memory>
#include <vector>
namespace litecore::cuda {
struct Storage;
class Buffer {
 std::shared_ptr<Storage> storage_; std::size_t size_=0;
 Buffer(std::shared_ptr<Storage>,std::size_t); friend Buffer upload(const std::vector<float>&); friend Buffer add(const Buffer&,const Buffer&); friend Buffer matmul(const Buffer&,const Buffer&,std::size_t,std::size_t,std::size_t); friend std::vector<float> download(const Buffer&);
public: Buffer()=default; std::size_t size()const noexcept{return size_;} explicit operator bool()const noexcept{return static_cast<bool>(storage_);}
};
bool available() noexcept;
Buffer upload(const std::vector<float>&);
std::vector<float> download(const Buffer&);
Buffer add(const Buffer&,const Buffer&);
Buffer matmul(const Buffer&,const Buffer&,std::size_t m,std::size_t k,std::size_t n);
void add(const float* a,const float* b,float* out,std::size_t n);
std::vector<float> add(const std::vector<float>& a,const std::vector<float>& b);
std::vector<float> matmul(const std::vector<float>& a,const std::vector<float>& b,std::size_t m,std::size_t k,std::size_t n);
}
