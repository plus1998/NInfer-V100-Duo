// SPDX-License-Identifier: Apache-2.0
#include "models/muse_glimmer/kernels.h"
#include "ops/linear/gguf/ggml_fattn.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <vector>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <random>
#include <tuple>
using namespace ninfer::models::muse_glimmer::kernels;
namespace fa=ninfer::ops::gguf;
#define CU(x) do{auto e=(x);if(e!=cudaSuccess){std::fprintf(stderr,"line %d CUDA %s\n",__LINE__,cudaGetErrorString(e));std::exit(1);}}while(0)
template<class T> struct Mem{
    T* ptr{};size_t n;
    explicit Mem(size_t n_):n(n_){CU(cudaMalloc(&ptr,n*sizeof(T)));}
    ~Mem(){cudaFree(ptr);}
    void put(const std::vector<T>& x){CU(cudaMemcpy(ptr,x.data(),x.size()*sizeof(T),cudaMemcpyHostToDevice));}
    std::vector<T> get()const{std::vector<T>x(n);CU(cudaMemcpy(x.data(),ptr,n*sizeof(T),cudaMemcpyDeviceToHost));return x;}
};
template<class F> double us(F f,int reps){
    cudaEvent_t a,b;CU(cudaEventCreate(&a));CU(cudaEventCreate(&b));f();CU(cudaEventRecord(a));for(int i=0;i<reps;i++)f();CU(cudaEventRecord(b));CU(cudaEventSynchronize(b));float ms=0;CU(cudaEventElapsedTime(&ms,a,b));CU(cudaEventDestroy(a));CU(cudaEventDestroy(b));return ms*1000.0/reps;
}
void test(int first,int t,int shared,int d=128){
    const int slots=(first+t+255)/256*256, qh=8, kh=1;
    std::vector<int> starts(t,0);
    if(shared>=0){for(int row=shared;row<t;){const int end=std::min(t,row+3+row%17);for(int i=row;i<end;i++)starts[i]=row;row=end;}}
    Mem<int> ds(t);ds.put(starts);auto* branches=shared>=0?ds.ptr:nullptr;
    Mem<__half> dense(size_t(t)*slots);
    Mem<uint32_t> packed(size_t(t)*slots/32);
    Mem<int> dw(size_t(t)*2), pw(size_t(t)*2);CU(cudaMemset(dw.ptr,0,dw.n*4));CU(cudaMemset(pw.ptr,0,pw.n*4));
    auto dense_mask=[&]{build_mask(dense.ptr,t,slots,first,0,0,0,branches,std::max(shared,0));fa::flash_attention_windows(d,dense.ptr,slots,t,slots,dw.ptr,0);};
    auto packed_mask=[&]{build_packed_full_mask(packed.ptr,t,slots,first,0,branches,std::max(shared,0));fa::flash_attention_packed_windows(d,packed.ptr,slots,t,slots,pw.ptr,0);};
    auto dt=us(dense_mask,10),pt=us(packed_mask,10);
    const auto dh=dense.get();const auto ph=packed.get();
    size_t errors=0;
    for(int q=0;q<t;q++)for(int k=0;k<slots;k++){
        const bool expected=shared>=0 && q>=shared ? k<first+shared || (k>=first+starts[q] && k<=first+q) : k<=first+q;
        const auto raw=reinterpret_cast<const uint16_t*>(dh.data())[size_t(q)*slots+k];
        const bool bit=(ph[size_t(q)*slots/32+k/32]>>(k%32))&1u;
        errors+=raw!=(expected?0:0xfc00)||bit!=expected;
    }
    const auto w0=dw.get(),w1=pw.get();size_t win_errors=0;
    for(size_t i=0;i<w0.size();i++)win_errors+=w0[i]!=w1[i];
    if(errors||win_errors){std::fprintf(stderr,"MASK FAIL errors %zu windows %zu\n",errors,win_errors);exit(2);}
    // Actual FP32 Q and FP16 KV, using both representations of the same mask.
    Mem<float> q(size_t(t)*qh*d), o0(size_t(t)*qh*d),o1(size_t(t)*qh*d);
    Mem<__half> k(size_t(slots)*d),v(size_t(slots)*d);
    std::minstd_rand rng(351);std::vector<float> hq(q.n);std::vector<__half> hk(k.n),hv(v.n);
    for(auto& e:hq)e=float(int(rng()%1000)-500)/256;
    for(auto& e:hk)e=__float2half(float(int(rng()%1000)-500)/256);
    for(auto& e:hv)e=__float2half(float(int(rng()%1000)-500)/256);
    q.put(hq);k.put(hk);v.put(hv);
    Mem<unsigned char> workspace(std::max<size_t>(1,fa::flash_attention_workspace_bytes(d,qh,kh,t)));
    fa::FlashAttentionArgs a{};
    a.head_dim=d;a.tokens=t;a.query_heads=qh;a.kv_heads=kh;a.q=q.ptr;a.q_token_stride=qh*d;
    a.k=k.ptr;a.v=v.ptr;a.row_bytes=d*2;a.head_bytes=int64_t(slots)*d*2;a.slots=slots;
    a.mask_row_halves=slots;a.scale=1/std::sqrt(float(d));
    auto dcall=[&]{a.mask=dense.ptr;a.windows=dw.ptr;a.out=o0.ptr;fa::flash_attention(a,workspace.ptr,workspace.n,0);};
    auto pcall=[&]{a.mask=packed.ptr;a.windows=pw.ptr;a.out=o1.ptr;fa::flash_attention_packed(a,workspace.ptr,workspace.n,0);};
    const double fa0=us(dcall,5),fa1=us(pcall,5);const auto oh0=o0.get(),oh1=o1.get();
    size_t changed=0,nonfinite=0;float ma=0;
    for(size_t i=0;i<oh0.size();i++){changed+=memcmp(&oh0[i],&oh1[i],4)!=0;nonfinite+=!std::isfinite(oh0[i])||!std::isfinite(oh1[i]);ma=std::max(ma,std::abs(oh0[i]-oh1[i]));}
    std::printf("first=%d t=%d slots=%d D=%d shared=%d mask_errors=%zu window_errors=%zu fp32_changed=%zu nonfinite=%zu max_abs=%.8g dense_mask_us=%.2f packed_mask_us=%.2f dense_fa_us=%.2f packed_fa_us=%.2f\n",first,t,slots,d,shared,errors,win_errors,changed,nonfinite,ma,dt,pt,fa0,fa1);
    std::fflush(stdout);
    if(changed||nonfinite)std::exit(3);
}
int main(int argc,char** argv){CU(cudaSetDevice(argc>1?std::atoi(argv[1]):1));for(auto [first,t,shared]:std::vector<std::tuple<int,int,int>>{{0,1,-1},{0,65,-1},{31,129,5},{1023,511,-1},{16383,512,-1},{65531,65,7},{65536,512,-1}})test(first,t,shared);}
