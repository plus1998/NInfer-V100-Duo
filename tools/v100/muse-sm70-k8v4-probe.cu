// SPDX-License-Identifier: Apache-2.0
// Standalone exact SM70 K8V4 codec boundary validator; no model is required.
#include "models/muse_glimmer/muse_sm70_k8v4.cuh"
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

namespace ninfer::models::muse_glimmer::kernels {
__global__ void k8v4_codec_check_kernel(unsigned* errors) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<(256u*65536u)) {
        const unsigned c=i>>16,sc=i&0xffffu;
        const unsigned a=(c|(unsigned(uint8_t(c*13u+85u))<<8)|(unsigned(uint8_t(c*17u+53u))<<16)|(unsigned(uint8_t(255u-c))<<24));
        const unsigned b=a^0x807f7f80u;
        const uint4 w=make_uint4(a,b,sc,0);
        const auto x=ops::kv128::chunk_decode<KvCoding::Fp8Row>(w);
        const auto y=sm70::k8v4_packed_chunk<KvCoding::Fp8Row>(w);
        if(x.x!=y.x||x.y!=y.y||x.z!=y.z||x.w!=y.w)atomicAdd(errors,1u);
    }
    if(i<65536) {
        const unsigned byte=i&255u,sc=i>>8;
        const unsigned a=byte|(unsigned(uint8_t(byte*13u+47u))<<8)|(unsigned(uint8_t(255u-byte))<<16)|(unsigned(uint8_t(byte^0x88u))<<24);
        const auto w=make_uint4(a,0,sc,0);
        const auto x=ops::kv128::chunk_decode<KvCoding::Nvfp4G16>(w);
        const auto y=sm70::k8v4_packed_chunk<KvCoding::Nvfp4G16>(w);
        if(x.x!=y.x||x.y!=y.y||x.z!=y.z||x.w!=y.w)atomicAdd(errors+1,1u);
    }
}


} // namespace ninfer::models::muse_glimmer::kernels

static void check(cudaError_t status) {
    if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
}
int main() {
    unsigned* device=nullptr;
    unsigned errors[2]={};
    check(cudaMalloc(&device,2*sizeof(unsigned)));
    check(cudaMemset(device,0,2*sizeof(unsigned)));
    ninfer::models::muse_glimmer::kernels::k8v4_codec_check_kernel<<<65536,256>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(errors,device,sizeof(errors),cudaMemcpyDeviceToHost));
    check(cudaFree(device));
    std::printf("FP8/scale cases=16777216 mismatch=%u; NVFP4 cases=65536 mismatch=%u\n",
                errors[0],errors[1]);
    return errors[0]||errors[1]?1:0;
}
