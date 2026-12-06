#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>
#include <type_traits>
#include <unordered_map>
#include <mutex>
#include <litecore/typed_tensor.hpp>

namespace litecore {

namespace detail {
struct AllocationPool {
    inline static std::mutex mutex; inline static std::unordered_map<std::size_t,std::vector<void*>> free;
    inline static std::size_t allocations=0,reuses=0,cached=0;
};
template<class T> struct PooledAllocator {
    using value_type=T; PooledAllocator() noexcept=default; template<class U>PooledAllocator(const PooledAllocator<U>&) noexcept{}
    T* allocate(std::size_t n){if(!n)return nullptr;const auto bytes=n*sizeof(T);auto& p=AllocationPool::mutex;std::lock_guard<std::mutex> lock(p);auto& bucket=AllocationPool::free[bytes];if(!bucket.empty()){auto* q=static_cast<T*>(bucket.back());bucket.pop_back();AllocationPool::cached-=bytes;++AllocationPool::reuses;return q;}++AllocationPool::allocations;return static_cast<T*>(::operator new(bytes));}
    void deallocate(T* p,std::size_t n)noexcept{if(!p)return;const auto bytes=n*sizeof(T);std::lock_guard<std::mutex> lock(AllocationPool::mutex);AllocationPool::free[bytes].push_back(p);AllocationPool::cached+=bytes;}
    template<class U>bool operator==(const PooledAllocator<U>&)const noexcept{return true;}
};
using FloatBuffer=std::vector<float,PooledAllocator<float>>;
}
struct AllocationStats{std::size_t allocations,reuses,cached_bytes;};
inline AllocationStats allocation_stats(){auto& p=detail::AllocationPool::mutex;std::lock_guard<std::mutex> lock(p);return {detail::AllocationPool::allocations,detail::AllocationPool::reuses,detail::AllocationPool::cached};}
inline void trim_tensor_pool(){auto& p=detail::AllocationPool::mutex;std::lock_guard<std::mutex> lock(p);for(auto& [n,b]:detail::AllocationPool::free)for(void* x:b)::operator delete(x);detail::AllocationPool::free.clear();detail::AllocationPool::cached=0;}

class Tensor {
    friend class SGD;
    friend class MomentumSGD;
    friend class Adam;
    struct State;
    using Ptr = std::shared_ptr<State>;
    struct Edge {
        Ptr parent;
        std::function<void(const detail::FloatBuffer&)> propagate;
    };
    struct State {
        std::vector<std::size_t> shape;
        detail::FloatBuffer data;
        detail::FloatBuffer grad;
        bool requires_grad = false;
        std::vector<Edge> edges;
    };
    Ptr s_;

    explicit Tensor(Ptr s) : s_(std::move(s)) {}
    static std::size_t count(const std::vector<std::size_t>& shape) {
        if (shape.empty()) return 1;
        std::size_t n = 1;
        for (auto d : shape) {
            if (d == 0) throw std::invalid_argument("tensor dimensions must be nonzero");
            if (n > static_cast<std::size_t>(-1) / d) throw std::overflow_error("tensor is too large");
            n *= d;
        }
        return n;
    }
    template<class Values> static Tensor result(std::vector<std::size_t> shape, Values&& data,
                         std::vector<Edge> edges = {}) {
        auto p = std::make_shared<State>();
        p->shape = std::move(shape);
        p->data.assign(data.begin(),data.end());
        p->edges = std::move(edges);
        p->requires_grad = !p->edges.empty();
        return Tensor(std::move(p));
    }
    static std::vector<std::size_t> broadcast_shape(const auto& a, const auto& b) {
        const auto rank = std::max(a.size(), b.size());
        std::vector<std::size_t> out(rank, 1);
        for (std::size_t k = 0; k < rank; ++k) {
            const auto da = k < a.size() ? a[a.size() - 1 - k] : 1;
            const auto db = k < b.size() ? b[b.size() - 1 - k] : 1;
            if (da != db && da != 1 && db != 1) throw std::invalid_argument("incompatible broadcast shapes");
            out[rank - 1 - k] = std::max(da, db);
        }
        return out;
    }
    static std::size_t broadcast_index(std::size_t flat, const std::vector<std::size_t>& out,
                                       const std::vector<std::size_t>& in) {
        std::size_t index = 0, stride = 1;
        for (std::size_t k = 0; k < in.size(); ++k) {
            const auto oi = out.size() - 1 - k;
            const auto coord = flat % out[oi];
            flat /= out[oi];
            const auto d = in[in.size() - 1 - k];
            if (d != 1) index += coord * stride;
            stride *= d;
        }
        return index;
    }
    void require_same_shape(const Tensor& other) const {
        if (shape() != other.shape()) throw std::invalid_argument("tensor shapes must match");
    }

public:
    Tensor() = delete;
    Tensor(std::vector<std::size_t> shape, std::vector<float> values, bool requires_grad = false) {
        if (count(shape) != values.size()) throw std::invalid_argument("data size does not match shape");
        s_ = std::make_shared<State>();
        s_->shape = std::move(shape);
        s_->data.assign(values.begin(),values.end());
        s_->requires_grad = requires_grad;
    }
    static Tensor scalar(float value, bool requires_grad = false) { return Tensor({}, {value}, requires_grad); }
    static Tensor zeros(std::vector<std::size_t> shape, bool requires_grad = false) {
        return Tensor(shape, std::vector<float>(count(shape), 0.0f), requires_grad);
    }
    static Tensor randn(std::vector<std::size_t> shape, unsigned seed = std::random_device{}(), float scale = 1.0f) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> dist(0.0f, scale);
        std::vector<float> values(count(shape));
        for (auto& v : values) v = dist(rng);
        return Tensor(std::move(shape), std::move(values));
    }

    const std::vector<std::size_t>& shape() const { return s_->shape; }
    const detail::FloatBuffer& values() const { return s_->data; }
    const detail::FloatBuffer& grad() const { return s_->grad; }
    bool requires_grad() const { return s_->requires_grad; }
    std::size_t size() const { return s_->data.size(); }

    Tensor reshape(std::vector<std::size_t> shape) const {
        if (count(shape) != size()) throw std::invalid_argument("reshape must preserve element count");
        auto parent = s_;
        auto out = result(std::move(shape), std::vector<float>(s_->data.begin(),s_->data.end()), {});
        if (parent->requires_grad) {
            out.s_->requires_grad = true;
            out.s_->edges.push_back({parent, [parent](const auto& g) {
                if (parent->grad.empty()) parent->grad.assign(parent->data.size(), 0.0f);
                for (std::size_t i = 0; i < g.size(); ++i) parent->grad[i] += g[i];
            }});
        }
        return out;
    }
    Tensor transpose() const {
        if (shape().size() != 2) throw std::invalid_argument("transpose expects a 2D tensor");
        const auto rows = shape()[0], cols = shape()[1];
        std::vector<float> out(size());
        for (std::size_t i = 0; i < rows; ++i)
            for (std::size_t j = 0; j < cols; ++j) out[j * rows + i] = s_->data[i * cols + j];
        auto parent = s_;
        auto t = result({cols, rows}, std::move(out));
        if (parent->requires_grad) {
            t.s_->requires_grad = true;
            t.s_->edges.push_back({parent, [parent, rows, cols](const auto& g) {
                if (parent->grad.empty()) parent->grad.assign(parent->data.size(), 0.0f);
                for (std::size_t i = 0; i < rows; ++i)
                    for (std::size_t j = 0; j < cols; ++j) parent->grad[i * cols + j] += g[j * rows + i];
            }});
        }
        return t;
    }
    Tensor slice(std::size_t axis, std::size_t begin, std::size_t end) const {
        if(axis>=shape().size()||begin>=end||end>shape()[axis]) throw std::out_of_range("invalid tensor slice");
        std::size_t outer=1,inner=1; for(std::size_t i=0;i<axis;++i) outer*=shape()[i]; for(std::size_t i=axis+1;i<shape().size();++i) inner*=shape()[i];
        auto sh=shape(); sh[axis]=end-begin; std::vector<float> y(count(sh));
        for(std::size_t o=0;o<outer;++o) std::copy_n(s_->data.begin()+o*shape()[axis]*inner+begin*inner,(end-begin)*inner,y.begin()+o*(end-begin)*inner);
        auto p=s_; std::vector<Edge> e; if(requires_grad()) e.push_back({p,[p,axis,begin,end,outer,inner](const auto& g){if(p->grad.empty())p->grad.assign(p->data.size(),0);for(std::size_t o=0;o<outer;++o)for(std::size_t i=0;i<(end-begin)*inner;++i)p->grad[o*p->shape[axis]*inner+begin*inner+i]+=g[o*(end-begin)*inner+i];}});
        return result(sh,std::move(y),std::move(e));
    }
    float at(const std::vector<std::size_t>& indices) const { if(indices.size()!=shape().size())throw std::invalid_argument("index rank mismatch");std::size_t flat=0;for(std::size_t i=0;i<indices.size();++i){if(indices[i]>=shape()[i])throw std::out_of_range("tensor index");flat=flat*shape()[i]+indices[i];}return s_->data[flat]; }

    friend Tensor operator+(const Tensor& a, const Tensor& b) {
        const auto sh = broadcast_shape(a.shape(), b.shape());
        std::vector<float> y(count(sh));
        for (std::size_t i = 0; i < y.size(); ++i)
            y[i] = a.s_->data[Tensor::broadcast_index(i, sh, a.shape())] + b.s_->data[Tensor::broadcast_index(i, sh, b.shape())];
        std::vector<Edge> e;
        if (a.requires_grad()) { auto p = a.s_; e.push_back({p, [p, sh](const auto& g) {
            if (p->grad.empty()) p->grad.assign(p->data.size(), 0.0f);
            for (std::size_t i = 0; i < g.size(); ++i) p->grad[Tensor::broadcast_index(i, sh, p->shape)] += g[i];
        }}); }
        if (b.requires_grad()) { auto p = b.s_; e.push_back({p, [p, sh](const auto& g) {
            if (p->grad.empty()) p->grad.assign(p->data.size(), 0.0f);
            for (std::size_t i = 0; i < g.size(); ++i) p->grad[Tensor::broadcast_index(i, sh, p->shape)] += g[i];
        }}); }
        return result(sh, std::move(y), std::move(e));
    }
    friend Tensor operator-(const Tensor& a, const Tensor& b) { return a + (b * -1.0f); }
    friend Tensor operator*(const Tensor& a, const Tensor& b) {
        const auto sh = broadcast_shape(a.shape(), b.shape());
        std::vector<float> y(count(sh));
        for (std::size_t i = 0; i < y.size(); ++i)
            y[i] = a.s_->data[Tensor::broadcast_index(i, sh, a.shape())] * b.s_->data[Tensor::broadcast_index(i, sh, b.shape())];
        std::vector<Edge> e;
        if (a.requires_grad()) { auto p = a.s_; auto q = b.s_; e.push_back({p, [p, q, sh](const auto& g) {
            if (p->grad.empty()) p->grad.assign(p->data.size(), 0.0f);
            for (std::size_t i = 0; i < g.size(); ++i) p->grad[Tensor::broadcast_index(i, sh, p->shape)] += g[i] * q->data[Tensor::broadcast_index(i, sh, q->shape)];
        }}); }
        if (b.requires_grad()) { auto p = b.s_; auto q = a.s_; e.push_back({p, [p, q, sh](const auto& g) {
            if (p->grad.empty()) p->grad.assign(p->data.size(), 0.0f);
            for (std::size_t i = 0; i < g.size(); ++i) p->grad[Tensor::broadcast_index(i, sh, p->shape)] += g[i] * q->data[Tensor::broadcast_index(i, sh, q->shape)];
        }}); }
        return result(sh, std::move(y), std::move(e));
    }
    friend Tensor operator*(const Tensor& a, float k) {
        std::vector<float> y(a.s_->data.begin(),a.s_->data.end());
        for (auto& v : y) v *= k;
        std::vector<Edge> e;
        if (a.requires_grad()) { auto p = a.s_; e.push_back({p, [p, k](const auto& g) {
            if (p->grad.empty()) p->grad.assign(p->data.size(), 0.0f);
            for (std::size_t i = 0; i < g.size(); ++i) p->grad[i] += g[i] * k;
        }}); }
        return result(a.shape(), std::move(y), std::move(e));
    }
    friend Tensor operator*(float k, const Tensor& a) { return a * k; }
    friend Tensor operator/(const Tensor& a, const Tensor& b) {
        const auto sh = broadcast_shape(a.shape(), b.shape());
        std::vector<float> y(count(sh));
        for (std::size_t i = 0; i < y.size(); ++i) {
            const auto ai = Tensor::broadcast_index(i, sh, a.shape()), bi = Tensor::broadcast_index(i, sh, b.shape());
            if (b.s_->data[bi] == 0.0f) throw std::domain_error("division by zero");
            y[i] = a.s_->data[ai] / b.s_->data[bi];
        }
        std::vector<Edge> e;
        if (a.requires_grad()) { auto p=a.s_; auto q=b.s_; e.push_back({p,[p,q,sh](const auto& g){
            if(p->grad.empty()) p->grad.assign(p->data.size(),0.0f);
            for(std::size_t i=0;i<g.size();++i) p->grad[Tensor::broadcast_index(i,sh,p->shape)]+=g[i]/q->data[Tensor::broadcast_index(i,sh,q->shape)];
        }}); }
        if (b.requires_grad()) { auto p=b.s_; auto q=a.s_; e.push_back({p,[p,q,sh](const auto& g){
            if(p->grad.empty()) p->grad.assign(p->data.size(),0.0f);
            for(std::size_t i=0;i<g.size();++i) { auto pi=Tensor::broadcast_index(i,sh,p->shape), qi=Tensor::broadcast_index(i,sh,q->shape); p->grad[pi]-=g[i]*q->data[qi]/(p->data[pi]*p->data[pi]); }
        }}); }
        return result(sh,std::move(y),std::move(e));
    }

    static Tensor matmul(const Tensor& a, const Tensor& b) {
        if (a.shape().size() != 2 || b.shape().size() != 2 || a.shape()[1] != b.shape()[0])
            throw std::invalid_argument("matmul expects [m,k] and [k,n] tensors");
        const auto m = a.shape()[0], k = a.shape()[1], n = b.shape()[1];
        std::vector<float> y(m * n, 0.0f);
#ifdef _OPENMP
#pragma omp parallel for
#endif
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t p = 0; p < k; ++p) {
                const float av = a.s_->data[i * k + p];
                for (std::size_t j = 0; j < n; ++j) y[i * n + j] += av * b.s_->data[p * n + j];
            }
        std::vector<Edge> e;
        if (a.requires_grad()) { auto p = a.s_; auto q = b.s_; e.push_back({p, [p, q, m, k, n](const auto& g) {
            if (p->grad.empty()) p->grad.assign(p->data.size(), 0.0f);
            for (std::size_t i = 0; i < m; ++i) for (std::size_t x = 0; x < k; ++x)
                for (std::size_t j = 0; j < n; ++j) p->grad[i * k + x] += g[i * n + j] * q->data[x * n + j];
        }}); }
        if (b.requires_grad()) { auto p = b.s_; auto q = a.s_; e.push_back({p, [p, q, m, k, n](const auto& g) {
            if (p->grad.empty()) p->grad.assign(p->data.size(), 0.0f);
            for (std::size_t x = 0; x < k; ++x) for (std::size_t j = 0; j < n; ++j)
                for (std::size_t i = 0; i < m; ++i) p->grad[x * n + j] += q->data[i * k + x] * g[i * n + j];
        }}); }
        return result({m, n}, std::move(y), std::move(e));
    }
    Tensor relu() const {
        std::vector<float> y(s_->data.begin(),s_->data.end());
        for (auto& v : y) v = std::max(0.0f, v);
        std::vector<Edge> e;
        if (requires_grad()) { auto p = s_; e.push_back({p, [p](const auto& g) {
            if (p->grad.empty()) p->grad.assign(p->data.size(), 0.0f);
            for (std::size_t i = 0; i < g.size(); ++i) if (p->data[i] > 0.0f) p->grad[i] += g[i];
        }}); }
        return result(shape(), std::move(y), std::move(e));
    }
    Tensor sigmoid() const {
        std::vector<float> y(size()); for(std::size_t i=0;i<size();++i) y[i]=1.0f/(1.0f+std::exp(-s_->data[i]));
        std::vector<Edge> e; if(requires_grad()){auto p=s_; auto values=y; e.push_back({p,[p,values](const auto& g){if(p->grad.empty())p->grad.assign(p->data.size(),0.0f);for(std::size_t i=0;i<g.size();++i)p->grad[i]+=g[i]*values[i]*(1-values[i]);}});}
        return result(shape(),std::move(y),std::move(e));
    }
    Tensor tanh() const {
        std::vector<float> y(size()); for(std::size_t i=0;i<size();++i) y[i]=std::tanh(s_->data[i]);
        std::vector<Edge> e; if(requires_grad()){auto p=s_; auto values=y; e.push_back({p,[p,values](const auto& g){if(p->grad.empty())p->grad.assign(p->data.size(),0.0f);for(std::size_t i=0;i<g.size();++i)p->grad[i]+=g[i]*(1-values[i]*values[i]);}});}
        return result(shape(),std::move(y),std::move(e));
    }
    Tensor log() const {std::vector<float> y(size());for(std::size_t i=0;i<size();++i){if(s_->data[i]<=0)throw std::domain_error("log requires positive values");y[i]=std::log(s_->data[i]);}std::vector<Edge> e;if(requires_grad()){auto p=s_;e.push_back({p,[p](const auto& g){if(p->grad.empty())p->grad.assign(p->data.size(),0);for(std::size_t i=0;i<g.size();++i)p->grad[i]+=g[i]/p->data[i];}});}return result(shape(),std::move(y),std::move(e));}
    Tensor softmax() const {
        if(shape().empty()) throw std::invalid_argument("softmax requires a class axis");
        const auto width=shape().back(), rows=size()/width; std::vector<float> y(size());
        for(std::size_t r=0;r<rows;++r){float mx=*std::max_element(s_->data.begin()+r*width,s_->data.begin()+(r+1)*width),den=0;for(std::size_t j=0;j<width;++j){y[r*width+j]=std::exp(s_->data[r*width+j]-mx);den+=y[r*width+j];}for(std::size_t j=0;j<width;++j)y[r*width+j]/=den;}
        std::vector<Edge> e; if(requires_grad()){auto p=s_;auto probs=y;e.push_back({p,[p,probs,width,rows](const auto& g){if(p->grad.empty())p->grad.assign(p->data.size(),0);for(std::size_t r=0;r<rows;++r){float dot=0;for(std::size_t j=0;j<width;++j)dot+=g[r*width+j]*probs[r*width+j];for(std::size_t j=0;j<width;++j)p->grad[r*width+j]+=probs[r*width+j]*(g[r*width+j]-dot);}}});}
        return result(shape(),std::move(y),std::move(e));
    }
    Tensor layer_norm(float eps=1e-5f) const {
        if(shape().empty()||eps<=0)throw std::invalid_argument("layer_norm requires rank >= 1 and positive epsilon");
        const auto w=shape().back(),rows=size()/w;std::vector<float> y(size()),inv(rows);
        for(std::size_t r=0;r<rows;++r){float mu=0;for(std::size_t j=0;j<w;++j)mu+=s_->data[r*w+j];mu/=w;float var=0;for(std::size_t j=0;j<w;++j){float d=s_->data[r*w+j]-mu;var+=d*d;}inv[r]=1/std::sqrt(var/w+eps);for(std::size_t j=0;j<w;++j)y[r*w+j]=(s_->data[r*w+j]-mu)*inv[r];}
        std::vector<Edge> e;if(requires_grad()){auto p=s_;auto values=y;e.push_back({p,[p,values,inv,w,rows](const auto& g){if(p->grad.empty())p->grad.assign(p->data.size(),0);for(std::size_t r=0;r<rows;++r){float sg=0,sgx=0;for(std::size_t j=0;j<w;++j){sg+=g[r*w+j];sgx+=g[r*w+j]*values[r*w+j];}for(std::size_t j=0;j<w;++j)p->grad[r*w+j]+=inv[r]*(g[r*w+j]-sg/w-values[r*w+j]*sgx/w);}}});}
        return result(shape(),std::move(y),std::move(e));
    }
    Tensor sum() const {
        const float total = std::accumulate(s_->data.begin(), s_->data.end(), 0.0f);
        std::vector<Edge> e;
        if (requires_grad()) { auto p = s_; e.push_back({p, [p](const auto& g) {
            if (p->grad.empty()) p->grad.assign(p->data.size(), 0.0f);
            for (auto& v : p->grad) v += g[0];
        }}); }
        return result({}, std::vector<float>{total}, std::move(e));
    }
    Tensor sum(std::size_t axis) const {
        if(axis>=shape().size())throw std::out_of_range("reduction axis");
        std::size_t outer=1,inner=1;for(std::size_t i=0;i<axis;++i)outer*=shape()[i];for(std::size_t i=axis+1;i<shape().size();++i)inner*=shape()[i];const auto width=shape()[axis];auto sh=shape();sh.erase(sh.begin()+axis);std::vector<float> y(outer*inner,0);
        for(std::size_t o=0;o<outer;++o)for(std::size_t j=0;j<width;++j)for(std::size_t k=0;k<inner;++k)y[o*inner+k]+=s_->data[(o*width+j)*inner+k];
        std::vector<Edge> e;if(requires_grad()){auto p=s_;e.push_back({p,[p,axis,outer,inner,width](const auto& g){if(p->grad.empty())p->grad.assign(p->data.size(),0);for(std::size_t o=0;o<outer;++o)for(std::size_t j=0;j<width;++j)for(std::size_t k=0;k<inner;++k)p->grad[(o*width+j)*inner+k]+=g[o*inner+k];}});}return result(sh,std::move(y),std::move(e));
    }
    Tensor mean(std::size_t axis) const {const auto n=shape().at(axis);return sum(axis)*(1.0f/static_cast<float>(n));}
    Tensor mean() const { return sum() * (1.0f / static_cast<float>(size())); }
    void zero_grad() { s_->grad.assign(size(), 0.0f); }
    void backward() const {
        if (size() != 1) throw std::invalid_argument("backward requires a scalar result");
        std::vector<Ptr> order;
        std::vector<Ptr> visited;
        std::function<void(const Ptr&)> visit = [&](const Ptr& p) {
            if (std::find(visited.begin(), visited.end(), p) != visited.end()) return;
            visited.push_back(p);
            for (const auto& e : p->edges) visit(e.parent);
            order.push_back(p);
        };
        visit(s_);
        for (const auto& p : order) if (p->requires_grad && p->grad.empty()) p->grad.assign(p->data.size(), 0.0f);
        for (const auto& p : order) if (p != s_ && p->requires_grad && !p->edges.empty()) std::fill(p->grad.begin(),p->grad.end(),0.0f);
        if (s_->grad.empty()) s_->grad.assign(size(), 0.0f);
        s_->grad[0] = 1.0f;
        for (auto it = order.rbegin(); it != order.rend(); ++it)
            if ((*it)->requires_grad) for (const auto& e : (*it)->edges) e.propagate((*it)->grad);
    }
};

inline Tensor mse(const Tensor& prediction, const Tensor& target) {
    return ((prediction - target) * (prediction - target)).mean();
}
inline Tensor cross_entropy(const Tensor& logits,const Tensor& one_hot){if(logits.shape()!=one_hot.shape()||logits.shape().size()!=2)throw std::invalid_argument("cross_entropy expects matching [batch,classes] tensors");return (logits.softmax().log()*one_hot*(-1.0f)).mean();}

class Dropout { float probability_; unsigned seed_; public: Dropout(float p,unsigned seed=1):probability_(p),seed_(seed){if(p<0||p>=1)throw std::invalid_argument("dropout probability must be in [0,1)");} Tensor operator()(const Tensor& x,bool training=true)const{if(!training||probability_==0)return x;std::mt19937 rng(seed_);std::bernoulli_distribution keep(1-probability_);std::vector<float> mask(x.size());for(auto& v:mask)v=keep(rng)?1/(1-probability_):0;return x*Tensor(x.shape(),std::move(mask));} };

class Module { public: virtual ~Module()=default; virtual Tensor forward(const Tensor&) const=0; virtual std::vector<Tensor*> parameters()=0; };

class Linear : public Module {
    Tensor weight_;
    Tensor bias_;
    static Tensor make_weight(std::size_t inputs,std::size_t outputs,unsigned seed){auto r=Tensor::randn({inputs,outputs},seed,std::sqrt(2.0f/static_cast<float>(inputs)));return Tensor({inputs,outputs},std::vector<float>(r.values().begin(),r.values().end()),true);}
public:
    Linear(std::size_t inputs, std::size_t outputs, unsigned seed = std::random_device{}())
        : weight_(make_weight(inputs,outputs,seed)),
          bias_(Tensor::zeros({outputs}, true)) {}
    Tensor forward(const Tensor& x) const override { return Tensor::matmul(x, weight_) + bias_; }
    std::vector<Tensor*> parameters() override { return {&weight_,&bias_}; }
    Tensor& weight() { return weight_; }
    Tensor& bias() { return bias_; }
};

class SGD {
    friend class MomentumSGD; friend class Adam;
    float learning_rate_, weight_decay_;
public:
    explicit SGD(float learning_rate,float weight_decay=0.0f) : learning_rate_(learning_rate),weight_decay_(weight_decay) {
        if (!(learning_rate > 0.0f)||weight_decay<0) throw std::invalid_argument("invalid SGD settings");
    }
    void step(Tensor& parameter) const {
        if (!parameter.requires_grad()) throw std::invalid_argument("parameter does not track gradients");
        if (parameter.grad().size() != parameter.size()) throw std::logic_error("call backward before optimizer step");
        // Tensor's public values are immutable; the small optimizer is implemented through a trainable update helper.
        for (std::size_t i = 0; i < parameter.s_->data.size(); ++i)
            parameter.s_->data[i] -= learning_rate_ * (parameter.s_->grad[i]+weight_decay_*parameter.s_->data[i]);
    }
    void step(Linear& layer) const { step(layer.weight()); step(layer.bias()); }
    void step(Module& module) const { for(auto* p:module.parameters()) step(*p); }
};

class MomentumSGD {
    float lr_, momentum_,wd_; std::unordered_map<const void*,std::vector<float>> velocity_;
public:
    MomentumSGD(float lr,float momentum=0.9f,float weight_decay=0):lr_(lr),momentum_(momentum),wd_(weight_decay){if(lr<=0||momentum<0||momentum>=1||weight_decay<0)throw std::invalid_argument("invalid momentum SGD settings");}
    void step(Tensor& p){if(p.grad().size()!=p.size())throw std::logic_error("call backward before optimizer step");auto& v=velocity_[p.s_.get()];if(v.size()!=p.size())v.assign(p.size(),0);for(std::size_t i=0;i<p.size();++i){v[i]=momentum_*v[i]+p.grad()[i]+wd_*p.s_->data[i];p.s_->data[i]-=lr_*v[i];}}
    void step(Module& module){for(auto* p:module.parameters())step(*p);}
};

class Adam {
    float lr_,b1_,b2_,eps_,wd_; std::size_t step_=0; struct State{std::vector<float> m,v;std::size_t step=0;};std::unordered_map<const void*,State> states_;
public:
    explicit Adam(float lr=1e-3f,float beta1=.9f,float beta2=.999f,float eps=1e-8f,float weight_decay=0):lr_(lr),b1_(beta1),b2_(beta2),eps_(eps),wd_(weight_decay){if(lr<=0||beta1<=0||beta1>=1||beta2<=0||beta2>=1||eps<=0||weight_decay<0)throw std::invalid_argument("invalid Adam settings");}
    void step(Tensor& p){if(p.grad().size()!=p.size())throw std::logic_error("call backward before optimizer step");auto& s=states_[p.s_.get()];if(s.m.size()!=p.size()){s.m.assign(p.size(),0);s.v.assign(p.size(),0);s.step=0;}++s.step;const float c1=1-std::pow(b1_,static_cast<float>(s.step)),c2=1-std::pow(b2_,static_cast<float>(s.step));for(std::size_t i=0;i<p.size();++i){auto g=p.grad()[i]+wd_*p.s_->data[i];s.m[i]=b1_*s.m[i]+(1-b1_)*g;s.v[i]=b2_*s.v[i]+(1-b2_)*g*g;p.s_->data[i]-=lr_*(s.m[i]/c1)/(std::sqrt(s.v[i]/c2)+eps_);}}
    void step(Module& module){for(auto* p:module.parameters())step(*p);}
};

struct QuantizedTensor { std::vector<std::size_t> shape; std::vector<std::int8_t> data; float scale=1; };
inline QuantizedTensor quantize_int8(const Tensor& t){float maxv=0;for(float x:t.values())maxv=std::max(maxv,std::fabs(x));float scale=maxv>0?maxv/127.0f:1.0f;QuantizedTensor q{t.shape(),{},scale};q.data.reserve(t.size());for(float x:t.values())q.data.push_back(static_cast<std::int8_t>(std::clamp(std::lround(x/scale),-127l,127l)));return q;}
inline Tensor dequantize(const QuantizedTensor& q){std::vector<float> v;v.reserve(q.data.size());for(auto x:q.data)v.push_back(static_cast<float>(x)*q.scale);return Tensor(q.shape,std::move(v));}
inline QuantizedTensor quantized_matmul(const QuantizedTensor& a,const QuantizedTensor& b){if(a.shape.size()!=2||b.shape.size()!=2||a.shape[1]!=b.shape[0]||a.data.size()!=a.shape[0]*a.shape[1]||b.data.size()!=b.shape[0]*b.shape[1])throw std::invalid_argument("quantized matmul shape mismatch");auto m=a.shape[0],k=a.shape[1],n=b.shape[1];std::vector<std::int32_t> acc(m*n);for(std::size_t i=0;i<m;++i)for(std::size_t x=0;x<k;++x)for(std::size_t j=0;j<n;++j)acc[i*n+j]+=static_cast<int>(a.data[i*k+x])*static_cast<int>(b.data[x*n+j]);std::int32_t mx=1;for(auto x:acc)mx=std::max(mx,std::abs(x));QuantizedTensor c{{m,n},std::vector<std::int8_t>(m*n),a.scale*b.scale*mx/127.0f};for(std::size_t i=0;i<c.data.size();++i)c.data[i]=static_cast<std::int8_t>(std::clamp(std::lround(static_cast<float>(acc[i])/mx*127),-127l,127l));return c;}

class ReLU { public: Tensor operator()(const Tensor& x) const { return x.relu(); } };
class Sigmoid { public: Tensor operator()(const Tensor& x) const { return x.sigmoid(); } };
class Tanh { public: Tensor operator()(const Tensor& x) const { return x.tanh(); } };
class Softmax { public: Tensor operator()(const Tensor& x) const { return x.softmax(); } };
class LayerNorm { float eps_; public: explicit LayerNorm(float eps=1e-5f):eps_(eps){} Tensor operator()(const Tensor& x)const{return x.layer_norm(eps_);} };
class Sequential { std::vector<std::function<Tensor(const Tensor&)>> layers_; std::vector<Module*> modules_; public: template<class Layer> requires (!std::is_base_of_v<Module,Layer>) Sequential& add(Layer layer){layers_.emplace_back([layer](const Tensor& x){return layer(x);});return *this;} Sequential& add(Module& layer){modules_.push_back(&layer);layers_.emplace_back([&layer](const Tensor& x){return layer.forward(x);});return *this;} Tensor forward(Tensor x)const{for(const auto& layer:layers_)x=layer(x);return x;} std::vector<Tensor*> parameters(){std::vector<Tensor*> p;for(auto* m:modules_){auto q=m->parameters();p.insert(p.end(),q.begin(),q.end());}return p;} };

class MemoryPool { std::vector<std::vector<std::byte>> free_;std::size_t cached_=0,allocations_=0;public:std::vector<std::byte> acquire(std::size_t n){++allocations_;for(auto i=free_.begin();i!=free_.end();++i)if(i->size()>=n){auto b=std::move(*i);cached_-=b.size();free_.erase(i);b.resize(n);return b;}return std::vector<std::byte>(n);}void release(std::vector<std::byte> b){cached_+=b.size();free_.push_back(std::move(b));}std::size_t cached_bytes()const{return cached_;}std::size_t allocation_count()const{return allocations_;}void clear(){free_.clear();cached_=0;}};

} // namespace litecore
