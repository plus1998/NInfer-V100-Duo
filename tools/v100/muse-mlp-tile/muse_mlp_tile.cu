// SPDX-License-Identifier: Apache-2.0
#include "ops/linear/sm70/muse_mlp_tile.h"

#include "core/device_buffer.h"
#include "core/device_launch.h"
#include "ninfer/ops/linear.h"
#include "ops/linear/nvfp4/nvfp4_format.h"
#include "ops/linear/sm70/muse_tile_layout.h"
#include "ops/linear/sm70/sm70_dequantize.h"
#include "ops/linear/sm70/sm70_epilogue.cuh"
#include "ops/linear/sm70/sm70_gemm.cuh"
#include "ops/linear/sm70/sm70_project.h"
#include "ops/linear/sm70/sm70_small.cuh"
#include "ops/linear/sm70/sm70_small.h"

#include <cublasLt.h>
#include <algorithm>
#include <memory>
#include <cstdlib>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace ninfer::ops::detail::sm70 {
static void project_muse_mlp_tile_impl(const Tensor& input,const Weight& w,float* out,
    __nv_bfloat16* bf16,WorkspaceArena& workspace,cudaStream_t stream,bool fast);
namespace {

using namespace muse_layout;
static_assert(kRows == kSmallTileRows && kChunk == kSmallChunk);

// The swizzle is a value-preserving byte permutation, not a new quantizer.
// Only code/scale planes are written; their disjoint trailing divisor plane is never touched.
__global__ void muse_mlp_pack_tiles(const uint4* __restrict__ source_codes,
                                   const unsigned* __restrict__ source_scales,
                                   uint4* __restrict__ tile_codes,
                                   unsigned* __restrict__ tile_scales, int chunks, int rows) {
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<std::size_t>(rows) * chunks) { return; }
    const int row = static_cast<int>(i / chunks);
    const int chunk = static_cast<int>(i % chunks);
    const auto* src = source_codes + original_code_at(row, chunk, chunks) / sizeof(uint4);
    tile_codes[code_at(row, chunk, chunks, 0) / sizeof(uint4)] = src[0];
    tile_codes[code_at(row, chunk, chunks, 16) / sizeof(uint4)] = src[1];
    tile_scales[scale_at(row, chunk, chunks) / sizeof(unsigned)] =
        source_scales[original_scale_at(row, chunk, chunks) / sizeof(unsigned)];
}

struct MuseTileNvfp4Decoder : Nvfp4Decoder {
    __device__ __forceinline__ Raw load(int row, int chunk) const {
        const auto* p = reinterpret_cast<const uint4*>(codes + code_at(row, chunk, k / kChunk, 0));
        return Raw{{__ldg(p), __ldg(p + kRows)},
                   __ldg(reinterpret_cast<const unsigned*>(
                       scales + scale_at(row, chunk, k / kChunk)))};
    }
};

#if defined(NINFER_TIER_VOLTA)
template <int Tiles, bool Direct, int Warps>
__launch_bounds__(Warps * 32) __global__ void muse_mlp_tiled_projection_kernel(
    MuseTileNvfp4Decoder decoder, int rows, const std::uint16_t* x,
    const std::uint16_t* xb, const std::uint8_t* beyond, int k, int col0, int cols,
    DestinationEpilogue epilogue) {
    // Exact original FP16 HMMA, saturation correction and FP32 partial order.
    __shared__ SmallShared<Tiles, kSmallChunk, Warps> shared;
    const int row0 = static_cast<int>(blockIdx.x) * kRows;
    small_tile<MuseTileNvfp4Decoder, Tiles, Direct, Warps>(
        decoder, decoder, row0, row0, kRows, rows, rows, x, xb, beyond, k, col0, cols, shared);
    if (threadIdx.x < 32) {
        for (int i = static_cast<int>(threadIdx.x); i < kRows * 8 * Tiles; i += 32) {
            const int r = i / (8 * Tiles);
            const int c = i % (8 * Tiles);
            if (row0 + r < rows && c < cols) { epilogue(row0 + r, col0 + c, shared.partial[0][r][c]); }
        }
    }
}

// Keep SM70's exact 32-row tile, P8 activation, K stripe assignment and FP32
// summation. Specialization only removes runtime matrix geometry from the hot
// load path: this CTA already owns a full tile, and each warp lane has one row.
template <int K>
struct MuseFixedTileNvfp4Decoder : Nvfp4Decoder {
    __device__ __forceinline__ Raw load(int, int chunk) const {
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int row = 8 * ((lane >> 2) & 3) + (lane & 3) + 4 * (lane >> 4);
        const auto* cp = reinterpret_cast<const uint4*>(codes) + chunk * (2 * kRows) + row;
        const auto* sp = reinterpret_cast<const unsigned*>(scales) + chunk * kRows + row;
        return Raw{{__ldg(cp), __ldg(cp + kRows)}, __ldg(sp)};
    }
};

// With a narrow verification batch, materialize the common activation once
// across all output CTAs, retaining original BF16 values and chunk flags so
// small_tile's exact overflow correction is unchanged. Same P8 format as the
// production wide activation converter (sm70_small.cu).
__global__ void muse_pack_narrow_p8(const uint4* __restrict__ x, uint4* __restrict__ out,
                                    std::uint8_t* __restrict__ beyond, int groups,
                                    unsigned* __restrict__ any_saturated) {
    int i=static_cast<int>(blockIdx.x)*blockDim.x+threadIdx.x;
    bool saturated=false;
    if(i<groups) {
        const uint4 v=x[i];
        const unsigned f01=bf16x2_to_f16x2(v.x), f23=bf16x2_to_f16x2(v.y);
        const unsigned f45=bf16x2_to_f16x2(v.z), f67=bf16x2_to_f16x2(v.w);
        out[i]=make_uint4(__byte_perm(f01,f45,0x5410u),__byte_perm(f01,f45,0x7632u),
                          __byte_perm(f23,f67,0x5410u),__byte_perm(f23,f67,0x7632u));
        saturated=bf16x2_beyond_f16(v.x)||bf16x2_beyond_f16(v.y)||
                  bf16x2_beyond_f16(v.z)||bf16x2_beyond_f16(v.w);
    }
    const unsigned ballot=__ballot_sync(0xffffffffu,saturated);
    const int lane=threadIdx.x&31;
    if(i<groups&&(lane&7)==0) beyond[i/8]=((ballot>>lane)&0xffu)!=0u;
    if(any_saturated&&lane==0&&ballot)atomicOr(any_saturated,1u);
}

template <int K,int Warps,bool Direct>
__launch_bounds__(Warps*32) __global__ void muse_mlp_opt_kernel(
    const std::uint8_t* __restrict__ codes,const std::uint8_t* __restrict__ scales,
    const std::uint16_t* __restrict__ x,const std::uint16_t* __restrict__ xb,
    const std::uint8_t* __restrict__ beyond,int cols,DestinationEpilogue epilogue) {
    constexpr int chunks=K/kChunk;
    const auto block=static_cast<std::size_t>(blockIdx.x);
    using Decoder=MuseFixedTileNvfp4Decoder<K>;
    Decoder d{};
    d.codes=codes+block*chunks*kRows*kCodeRow;
    d.scales=scales+block*chunks*kRows*kScaleRow;d.k=K;
    __shared__ SmallShared<1,kChunk,Warps> shared;
    small_tile<Decoder,1,Direct,Warps>(d,d,0,0,kRows,kRows,kRows,x,xb,beyond,K,0,cols,shared);
    if(threadIdx.x<32) {
        const int row0=static_cast<int>(blockIdx.x)*kRows;
        for(int i=static_cast<int>(threadIdx.x);i<kRows*8;i+=32) {
            const int r=i/8,c=i%8;
            if(c<cols) epilogue(row0+r,c,shared.partial[0][r][c]);
        }
    }
}


// Compact exact fallback, including BF16 values outside FP16. Preserve the
// original two-chunk stripe, saturation correction and FP32 reduction order.
template <int K, int Warps>
__launch_bounds__(Warps*32) __global__ void muse_mlp_compact_kernel(
    const std::uint8_t* __restrict__ codes,const std::uint8_t* __restrict__ scales,
    const std::uint16_t* __restrict__ x,const std::uint16_t* __restrict__ xb,
    const std::uint8_t* __restrict__ beyond,int cols,int n,float* __restrict__ out,RowFactor factor,
    const unsigned* __restrict__ any_saturated) {
    // The spare kernel returns before touching outputs. Saturated inputs
    // recompute the complete original path, preserving correction order.
    if(any_saturated&&!*any_saturated)return;
    constexpr int chunks=K/kChunk;
    constexpr int U=Nvfp4Decoder::kUnroll;
    const auto block=static_cast<std::size_t>(blockIdx.x);
    MuseFixedTileNvfp4Decoder<K> dec{};
    dec.codes=codes+block*chunks*kRows*kCodeRow;
    dec.scales=scales+block*chunks*kRows*kScaleRow;dec.k=K;
    __shared__ float partial[Warps][kRows][8];
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    const int q=(lane>>2)&3,h=lane>>4;
    const int column=(lane&3)+4*h;
    const bool live=column<cols;
    const auto* xcol=x+(live?column:0)*K;
    float acc[1][8]{};
    for(int first=warp*U;first<chunks;first+=U*Warps) {
        Nvfp4Decoder::Raw raw[U];
#pragma unroll
        for(int u=0;u<U;++u) {
            if(first+u<chunks)raw[u]=dec.load(0,first+u);
        }
#pragma unroll
        for(int u=0;u<U;++u) {
            const int chunk=first+u;
            if(chunk>=chunks)break;
            const bool sat=__any_sync(0xffffffffu,live&&__ldg(beyond+column*chunks+chunk)!=0);
#pragma unroll
            for(int g=0;g<kChunk/8;++g) {
                const uint4 b=live?__ldg(reinterpret_cast<const uint4*>(xcol+chunk*kChunk)+g):
                    make_uint4(0,0,0,0);
                Fragments a;
                dec.decode(raw[u],g,a);
                hmma884(acc[0],a[0],a[1],b.x,b.y);
                hmma884(acc[0],a[2],a[3],b.z,b.w);
            }
            if(sat) add_saturated(dec,raw[u],xb,K,0,cols,chunk,acc);
        }
    }
#pragma unroll
    for(int i=0;i<8;++i) {
        const int r=8*q+(lane&1)+(i&2)+4*h;
        const int c=(i&4)+(lane&2)+(i&1);
        partial[warp][r][c]=acc[0][i];
    }
    __syncthreads();
    for(int e=threadIdx.x;e<kRows*8;e+=Warps*32) {
        const int r=e/8,c=e%8;
        if(c>=cols)continue;
        float sum=0.0f;
#pragma unroll
        for(int w=1;w<Warps;++w)sum+=partial[w][r][c];
        const int row=static_cast<int>(block)*kRows+r;
        const float value=(partial[0][r][c]+sum)*factor(row);
        out[static_cast<std::size_t>(c)*n+row]=value;
    }
}

// For the common nonsaturated narrow FP32 verification product, consume one
// raw record at a time. This retains the two-chunk *logical* K stripes and
// each lane's exact HMMA / interwarp summation order, but shortens the live
// quantized vectors. In particular, it avoids holding a second raw record
// across all eight P8 groups of the first record. The separate fallback
// still handles every BF16 overflow case without changing a single product.
template <int K,int Warps>
__launch_bounds__(Warps*32) __global__ void muse_mlp_narrow_fast_kernel(
    const std::uint8_t* __restrict__ codes,const std::uint8_t* __restrict__ scales,
    const std::uint16_t* __restrict__ x,int cols,int n,float* __restrict__ out,RowFactor factor,
    const unsigned* __restrict__ any_saturated) {
    if(!any_saturated||*any_saturated)return;
    constexpr int chunks=K/kChunk, U=Nvfp4Decoder::kUnroll;
    const auto block=static_cast<std::size_t>(blockIdx.x);
    MuseFixedTileNvfp4Decoder<K> dec{};
    dec.codes=codes+block*chunks*kRows*kCodeRow;
    dec.scales=scales+block*chunks*kRows*kScaleRow;dec.k=K;
    __shared__ float partial[Warps][kRows][8];
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    const int q=(lane>>2)&3,h=lane>>4;
    const int column=(lane&3)+4*h;
    const bool live=column<cols;
    const auto* xcol=x+(live?column:0)*K;
    float acc[8]{};
    for(int first=warp*U;first<chunks;first+=U*Warps) {
#pragma unroll
        for(int u=0;u<U;++u) {
            const int chunk=first+u;
            if(chunk>=chunks)break;
            const auto raw=dec.load(0,chunk);
#pragma unroll
            for(int g=0;g<kChunk/8;++g) {
                const uint4 b=live?__ldg(reinterpret_cast<const uint4*>(xcol+chunk*kChunk)+g):
                    make_uint4(0,0,0,0);
                Fragments a;
                dec.decode(raw,g,a);
                hmma884(acc,a[0],a[1],b.x,b.y);
                hmma884(acc,a[2],a[3],b.z,b.w);
            }
        }
    }
#pragma unroll
    for(int i=0;i<8;++i) {
        const int r=8*q+(lane&1)+(i&2)+4*h;
        const int c=(i&4)+(lane&2)+(i&1);
        partial[warp][r][c]=acc[i];
    }
    __syncthreads();
    for(int e=threadIdx.x;e<kRows*8;e+=Warps*32) {
        const int r=e/8,c=e%8;
        if(c>=cols)continue;
        float sum=0.0f;
#pragma unroll
        for(int w=1;w<Warps;++w)sum+=partial[w][r][c];
        const int row=static_cast<int>(block)*kRows+r;
        out[static_cast<std::size_t>(c)*n+row]=(partial[0][r][c]+sum)*factor(row);
    }
}
#endif

// Wide Muse prefill uses the same FP16 slabs and cuBLAS/FP32 epilogue as baseline.
// Only its nibble/scale addresses differ; it never interprets tiled storage as the disk layout.
__global__ void muse_mlp_dequant_tiled(const std::uint8_t* __restrict__ codes,
                                       const std::uint8_t* __restrict__ scales,
                                       int row0, int k, __half* __restrict__ out) {
    const int word = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (word >= k / 8) { return; }
    const int row = row0 + static_cast<int>(blockIdx.y);
    const int chunk = word / 8;
    const int local = word % 8;
    const unsigned w = __ldg(reinterpret_cast<const unsigned*>(
        codes + code_at(row, chunk, k / kChunk, local * 4)));
    const unsigned byte = __ldg(scales + scale_at(row, chunk, k / kChunk) + local / 2) & 0x7fu;
    const __half2 scale = __hmul2(bits_half2((byte << 7) | (byte << 23)),
                                 bits_half2(0x5c005c00u));
    unsigned values[4];
#pragma unroll
    for (int p = 0; p != 4; ++p) {
        const unsigned pair = (w >> (8 * p)) & 255u;
        const unsigned lohi = pair | (pair << 12);
        const unsigned f16 = ((lohi << 9) & 0x0e000e00u) | ((lohi << 12) & 0x80008000u);
        const __half2 code = __hmul2(bits_half2(f16), bits_half2(0x74007400u));
        values[p] = half2_bits(__hmul2(code, scale));
    }
    reinterpret_cast<uint4*>(out + static_cast<std::size_t>(blockIdx.y) * k)[word] =
        make_uint4(values[0], values[1], values[2], values[3]);
}

// Use the existing CUDA 12.9.2 tensor-core algorithm's exact four-way K
// partition while covering two complete, original M slabs. The remainder
// keeps the old cuBLAS geometry. Different libraries/geometries stay on
// the generic route rather than assuming an algorithm ID is portable.
struct GroupedDownPlan {
    cublasLtHandle_t lt{};
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t a{}, b{}, c{};
    cublasLtMatmulAlgo_t algo{};
    std::size_t scratch = 0;
    bool valid = false;
    static constexpr int k = 12544, m = 2560, n = 512;
    GroupedDownPlan() {
        if (cublasLtGetVersion() != 120902 || std::getenv("CUBLAS_WORKSPACE_CONFIG")) return;
        if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return;
        const cublasOperation_t trans = CUBLAS_OP_T;
        if (cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA,
                                          &trans, sizeof(trans)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&a, CUDA_R_16F, k, m, k) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&b, CUDA_R_16F, k, n, k) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, m, n, m) != CUBLAS_STATUS_SUCCESS) return;
        if (cublasLtMatmulAlgoInit(lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16F,
            CUDA_R_16F, CUDA_R_32F, CUDA_R_32F, 21, &algo) != CUBLAS_STATUS_SUCCESS) return;
        const int tile = CUBLASLT_MATMUL_TILE_128x128, split = 4;
        const int reduce = CUBLASLT_REDUCTION_SCHEME_INPLACE;
        const int zero = 0;
        const auto set = [&](cublasLtMatmulAlgoConfigAttributes_t at, const int& value) {
            return cublasLtMatmulAlgoConfigSetAttribute(&algo, at, &value, sizeof(value)) == CUBLAS_STATUS_SUCCESS;
        };
        if (!set(CUBLASLT_ALGO_CONFIG_TILE_ID, tile) ||
            !set(CUBLASLT_ALGO_CONFIG_SPLITK_NUM, split) ||
            !set(CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, reduce) ||
            !set(CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, zero) ||
            !set(CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, zero)) return;
        cublasLtMatmulHeuristicResult_t result{};
        if (cublasLtMatmulAlgoCheck(lt, op, a, b, c, c, &algo, &result) != CUBLAS_STATUS_SUCCESS ||
            result.state != CUBLAS_STATUS_SUCCESS || result.workspaceSize > (1u << 20)) return;
        scratch = result.workspaceSize;
        valid = true;
    }
    ~GroupedDownPlan() {
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (c) cublasLtMatrixLayoutDestroy(c);
        if (op) cublasLtMatmulDescDestroy(op);
        if (lt) cublasLtDestroy(lt);
    }
    static GroupedDownPlan& current() {
        static thread_local std::array<std::unique_ptr<GroupedDownPlan>,8> plans;
        int d=-1; CUDA_CHECK(cudaGetDevice(&d));
        if (d < 0 || d >= int(plans.size())) throw std::logic_error("Muse SM70 down device");
        if (!plans[d]) plans[d]=std::make_unique<GroupedDownPlan>();
        return *plans[d];
    }
    void run(const __half* weights, const __half* x, float* out, void* workspace,
             cudaStream_t stream) const {
        constexpr float one=1.0f, zero=0.0f;
        if (cublasLtMatmul(lt,op,&one,weights,a,x,b,&zero,out,c,out,c,&algo,workspace,scratch,
                          stream)!=CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("Muse grouped exact SM70 down GEMM failed");
    }
};
thread_local bool group_probe_enabled=true;
bool muse_try_group_down(const Tensor& input, const Weight& w, WorkspaceArena& workspace,
                         const DestinationEpilogue& epilogue,cudaStream_t stream) {
    const int tokens=input.ne[1];
    if (!group_probe_enabled || w.n != 6656 || w.k != 12544 || tokens != 512 ||
        slab_rows(w.n,w.k) != 1280 || current_device_compute_capability()!=70) return false;
    if (input.dtype != DType::BF16 || input.data == nullptr || !input.is_contiguous() ||
        input.ne[2] != 1 || input.ne[3] != 1) return false;
    cudaStreamCaptureStatus capture= cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream,&capture));
    if (capture!=cudaStreamCaptureStatusNone) return false;
    auto& plan=GroupedDownPlan::current();
    if(!plan.valid)return false;
    constexpr int group=2560, slab=1280;
    const auto quant_bytes=std::size_t(group)*w.k*sizeof(__half);
    const auto out_bytes=std::size_t(group)*tokens*sizeof(float);
    const auto activ_bytes=activation_bytes(w.k,tokens);
    const auto available=workspace.capacity()-workspace.used();
    if (available<activ_bytes+quant_bytes+out_bytes+plan.scratch+4*255)return false;
    auto* x=static_cast<__half*>(workspace.alloc_bytes(activ_bytes).data);
    auto* weights=static_cast<__half*>(workspace.alloc_bytes(quant_bytes).data);
    auto* plane=static_cast<float*>(workspace.alloc_bytes(out_bytes).data);
    auto* scratch=workspace.alloc_bytes(plan.scratch).data;
    const auto* bf16=static_cast<const __nv_bfloat16*>(input.data);
    convert_activation(bf16,w.k,tokens,x,stream);
    const Saturation sat{bf16,beyond_columns(x,w.k,tokens),w.k};
    static thread_local bool logged=false;
    if(!logged) {
        std::fprintf(stderr,"MUSE_GROUPED_DOWN_ENABLED rows=%d tokens=%d workspace_capacity=%zu available=%zu scratch=%zu\n",
                     group,tokens,workspace.capacity(),available,plan.scratch);
        logged=true;
    }
    constexpr int threads=256;
    for(int row=0;row<w.n;){
        const auto count=w.n-row>=group?group:std::min(slab,w.n-row);
        const dim3 grid((w.k/8+threads-1)/threads,count);
        muse_mlp_dequant_tiled<<<grid,threads,0,stream>>>(
            static_cast<const std::uint8_t*>(w.qdata),static_cast<const std::uint8_t*>(w.scales),row,w.k,weights);
        CUDA_CHECK(cudaGetLastError());
        if(count==group)plan.run(weights,x,plane,scratch,stream);
        else gemm(weights,count,w.k,x,tokens,plane,count,stream);
        const dim3 eg((count+threads-1)/threads,tokens);
        epilogue_kernel<DestinationEpilogue><<<eg,threads,0,stream>>>(plane,weights,sat,count,tokens,row,epilogue);
        CUDA_CHECK(cudaGetLastError());
        row+=count;
    }
    return true;
}

Nvfp4WeightGeometry check_geometry(const Weight& w) {
    if (w.output_rows != nullptr || w.n < kRows || w.k < kChunk) {
        throw std::invalid_argument("Muse tile A/B requires unmodified NVFP4 matrix views");
    }
    return validate_nvfp4_weight(w, "Muse tile A/B", true);
}

std::size_t planes_end(const Nvfp4WeightGeometry& g) {
    return g.scale_plane_offset + g.scale_plane_bytes;
}

void repack(const Weight& w, const Nvfp4WeightGeometry& g, DeviceBuffer& scratch,
            cudaStream_t stream) {
    const int chunks = w.k / kChunk;
    const auto records = static_cast<std::size_t>(w.n) * chunks;
    constexpr int block = 256;
    auto* temp = static_cast<std::uint8_t*>(scratch.p);
    muse_mlp_pack_tiles<<<static_cast<unsigned>((records + block - 1) / block), block, 0, stream>>>(
        static_cast<const uint4*>(w.qdata), static_cast<const unsigned*>(w.scales),
        reinterpret_cast<uint4*>(temp),
        reinterpret_cast<unsigned*>(temp + g.scale_plane_offset), chunks, w.n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(const_cast<void*>(w.qdata), temp, g.code_plane_bytes,
                               cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(const_cast<void*>(w.scales), temp + g.scale_plane_offset,
                               g.scale_plane_bytes, cudaMemcpyDeviceToDevice, stream));
}

// Benchmark the actual rank-local matrices, with the same inputs/stream and exact FP32 results.
// The integrity cases cover both decode paths, cuBLAS prefill, and BF16 values outside FP16.
struct ProbeCase { int tokens; bool saturated; };
constexpr std::array<ProbeCase, 13> kCases = {{
    {1, false}, {5, false}, {8, false}, {33, false}, {65, false}, {5, true},
    {64, false}, {127, false}, {128, false}, {129, false}, {511, false}, {512, false}, {512, true},
}};

struct EventPair {
    cudaEvent_t a{}, b{};
    EventPair() {
        CUDA_CHECK(cudaEventCreate(&a));
        const auto rc = cudaEventCreate(&b);
        if (rc != cudaSuccess) { cudaEventDestroy(a); CUDA_CHECK(rc); }
    }
    ~EventPair() { cudaEventDestroy(a); cudaEventDestroy(b); }
};

struct Ref {
    std::vector<float> values;
    float median_us = 0;
};

class Probe {
public:
    const Weight& w;
    cudaStream_t stream;
    DeviceBuffer input, output;
    WorkspaceArena arena;
    std::array<Ref, kCases.size()> baseline;

    Probe(const Weight& weight, cudaStream_t s)
        : w(weight), stream(s), input(std::size_t(w.k) * 512 * sizeof(std::uint16_t)),
          output(std::size_t(w.n) * 512 * sizeof(float)),
          arena(std::max(workspace_bytes(w.n, w.k, 512), small_workspace_bytes(w.k, 65)) + (std::size_t{96} << 20)) {}

    Ref run(ProbeCase c, bool tiled,bool fast=false) {
        std::vector<std::uint16_t> host_x(std::size_t(w.k) * c.tokens);
        std::uint32_t rnd = 42;
        for (auto& h : host_x) {
            rnd = 1664525u * rnd + 1013904223u;
            const float f = static_cast<float>(int((rnd >> 20) & 2047u) - 1024) / 256.0f;
            h = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(f) >> 16);
        }
        if (c.saturated) {
            host_x[w.k - 1] = 0x4800u;
            host_x[std::size_t(w.k) * c.tokens - 1] = 0xc800u;
        }
        CUDA_CHECK(cudaMemcpyAsync(input.p, host_x.data(), host_x.size() * 2,
                                   cudaMemcpyHostToDevice, stream));
        const Tensor x(input.p, DType::BF16, {w.k, c.tokens});
        Tensor y(output.p, DType::FP32, {w.n, c.tokens});
        const auto invoke = [&] {
            if (tiled) {
                project_muse_mlp_tile_impl(x,w,static_cast<float*>(output.p),nullptr,arena,stream,fast);
            }
            else { ops::linear(x, w, y, ops::LinearPolicy::A16Only, arena, stream); }
        };
        invoke(); // Warm first launch, also leaves the comparison result for non-timing cases.
        Ref r;
        if (!c.saturated && (c.tokens <= 8 || c.tokens >= 128)) {
            for (int i = 0; i < 3; ++i) { invoke(); }
            EventPair ev;
            std::array<float, 5> samples{};
            const int loops = c.tokens <= 8 ? 8 : 3;
            for (auto& us : samples) {
                CUDA_CHECK(cudaEventRecord(ev.a, stream));
                for (int i = 0; i < loops; ++i) { invoke(); }
                CUDA_CHECK(cudaEventRecord(ev.b, stream));
                CUDA_CHECK(cudaEventSynchronize(ev.b));
                CUDA_CHECK(cudaEventElapsedTime(&us, ev.a, ev.b));
                us *= 1000.0f / loops;
            }
            std::sort(samples.begin(), samples.end());
            r.median_us = samples[samples.size() / 2];
        }
        r.values.resize(std::size_t(w.n) * c.tokens);
        CUDA_CHECK(cudaMemcpyAsync(r.values.data(), output.p, r.values.size() * 4,
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return r;
    }


    // The original sequence of independently projected 512-row tiles is the
    // numerical contract of weight reuse. Include partial tails and BF16
    // values outside FP16 in both tiles, on the actual rank-local matrices.
    void compare_reuse(std::size_t rank, const char* projection) {
        constexpr int maximum_tokens=1024;
        DeviceBuffer reuse_x(std::size_t(w.k)*maximum_tokens*2);
        DeviceBuffer reuse_y(std::size_t(w.n)*maximum_tokens*4);
        WorkspaceArena work(workspace_bytes(w.n,w.k,maximum_tokens)+(std::size_t{96}<<20));
        for (const auto c : {ProbeCase{513,false}, ProbeCase{769,false}, ProbeCase{1024,false},
                             ProbeCase{1024,true}}) {
            std::vector<std::uint16_t> host_x(std::size_t(w.k)*c.tokens);
            std::uint32_t rnd=42;
            for(auto& h:host_x) {
                rnd=1664525u*rnd+1013904223u;
                const float f=static_cast<float>(int((rnd>>20)&2047u)-1024)/256.0f;
                h=std::uint16_t(std::bit_cast<std::uint32_t>(f)>>16);
            }
            if(c.saturated) {
                host_x[w.k-1]=0x4800u;
                host_x[std::size_t(512)*w.k]=0xc800u;
                host_x.back()=0x4800u;
            }
            CUDA_CHECK(cudaMemcpyAsync(reuse_x.p,host_x.data(),host_x.size()*2,
                                        cudaMemcpyHostToDevice,stream));
            const auto* bx=static_cast<const __nv_bfloat16*>(reuse_x.p);
            auto* by=static_cast<float*>(reuse_y.p);
            const auto invoke = [&](bool reuse) {
                if(reuse) {
                    const Tensor x(reuse_x.p,DType::BF16,{w.k,c.tokens});
                    project_muse_mlp_reuse(x,w,by,work,stream);
                } else {
                    for(int first=0;first<c.tokens;first+=512) {
                        const int cols=std::min(512,c.tokens-first);
                        const Tensor x(const_cast<__nv_bfloat16*>(bx+std::int64_t(first)*w.k),DType::BF16,{w.k,cols});
                        project_muse_mlp_tile_impl(x,w,by+std::int64_t(first)*w.n,nullptr,work,stream,true);
                    }
                }
            };
            const auto trial = [&](bool reuse) {
                invoke(reuse);
                float elapsed=0;
                if(c.tokens==1024&&!c.saturated) {
                    EventPair ev;
                    CUDA_CHECK(cudaEventRecord(ev.a,stream));
                    for(int i=0;i<5;++i)invoke(reuse);
                    CUDA_CHECK(cudaEventRecord(ev.b,stream));
                    CUDA_CHECK(cudaEventSynchronize(ev.b));
                    CUDA_CHECK(cudaEventElapsedTime(&elapsed,ev.a,ev.b));
                    elapsed*=200.0f;
                }
                std::vector<float> h(std::size_t(w.n)*c.tokens);
                CUDA_CHECK(cudaMemcpyAsync(h.data(),by,h.size()*4,cudaMemcpyDeviceToHost,stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                return std::pair{std::move(h),elapsed};
            };
            const auto [a,at]=trial(false);
            const auto [b,bt]=trial(true);
            std::size_t changed=0, nonfinite=0;double max_abs=0;
            for(std::size_t i=0;i<a.size();++i) {
                if(!std::isfinite(a[i])||!std::isfinite(b[i])){++nonfinite;continue;}
                changed+=std::bit_cast<std::uint32_t>(a[i])!=std::bit_cast<std::uint32_t>(b[i]);
                max_abs=std::max(max_abs,std::abs(double(a[i])-double(b[i])));
            }
            std::fprintf(stderr,"MUSE_REUSE_PROBE rank=%zu projection=%s n=%d k=%d m=%d saturated=%d "
                         "a_us=%.3f b_us=%.3f changed=%zu nonfinite=%zu max_abs=%.9g\n",
                         rank,projection,w.n,w.k,c.tokens,int(c.saturated),at,bt,changed,nonfinite,max_abs);
            if(changed||nonfinite)throw std::runtime_error("Muse prefill reuse: numerical parity failed");
        }
    }

    void reference(bool tiled = false) {
        for (std::size_t i = 0; i < kCases.size(); ++i) { baseline[i] = run(kCases[i], tiled,false); }
    }

    void compare(std::size_t rank, const char* projection,bool fast=false,const char* label="MUSE_TILE_PROBE") {
        for (std::size_t i = 0; i < kCases.size(); ++i) {
            const auto c = kCases[i];
            const auto test = run(c, true,fast);
            const auto& ref = baseline[i];
            double maximum = 0.0;
            std::size_t changed = 0, nonfinite = 0;
            for (std::size_t j = 0; j < test.values.size(); ++j) {
                const float a = ref.values[j], b = test.values[j];
                const bool finite = std::isfinite(a) && std::isfinite(b);
                if (!finite) { ++nonfinite; continue; }
                changed += std::bit_cast<std::uint32_t>(a) != std::bit_cast<std::uint32_t>(b);
                maximum = std::max(maximum, std::abs(static_cast<double>(a) - b));
            }
            std::fprintf(stderr,
                "%s rank=%zu projection=%s n=%d k=%d m=%d saturated=%d "
                                "a_us=%.3f b_us=%.3f changed=%zu nonfinite=%zu max_abs=%.9g\n",
                label,rank, projection, w.n, w.k, c.tokens, int(c.saturated), ref.median_us,
                test.median_us, changed, nonfinite, maximum);
            if (changed || nonfinite) {
                throw std::runtime_error("Muse tile A/B: numerical parity failed; refusing candidate");
            }
        }
    }
};

} // namespace

static void project_muse_mlp_tile_impl(const Tensor& input, const Weight& w, float* out, __nv_bfloat16* bf16, WorkspaceArena& workspace,
                           cudaStream_t stream,bool fast) {
    if (input.ne[0] != w.k || input.ne[1] <= 0 || input.ne[1] > kWideColumns || (out == nullptr && bf16 == nullptr)) {
        throw std::invalid_argument("Muse tile A/B: unsupported projection shape");
    }
    auto scope = workspace.scope();
    DestinationEpilogue epilogue;
    epilogue.set[0] = Destination{bf16, w.n, 0, 0, w.n, false, out};
    epilogue.count = 1;
    epilogue.factor = row_factor(w);
    if (takes(input.ne[1])) {
        if (muse_try_group_down(input,w,workspace,epilogue,stream)) return;
        const auto x = prepare(input, w.n, workspace, stream);
        const auto dequantize = [&](int row, int count, __half* dst) {
            constexpr int block = 256;
            const dim3 grid(static_cast<unsigned>((w.k / 8 + block - 1) / block),
                            static_cast<unsigned>(count));
            muse_mlp_dequant_tiled<<<grid, block, 0, stream>>>(
                static_cast<const std::uint8_t*>(w.qdata),
                static_cast<const std::uint8_t*>(w.scales), row, w.k, dst);
            CUDA_CHECK(cudaGetLastError());
            return static_cast<const __half*>(dst);
        };
        product(x.data, Saturation{x.bf16, beyond_columns(x.data, x.k, x.tokens), x.k},
                x.tokens, w.n, w.k, dequantize, epilogue, x.scratch, stream);
        return;
    }

#if defined(NINFER_TIER_VOLTA)
    const auto x = small_prepare(input, workspace, stream);
    const auto* xb = reinterpret_cast<const std::uint16_t*>(x.bf16);
    const auto* packed = reinterpret_cast<const std::uint16_t*>(x.data);
    const auto decoder = MuseTileNvfp4Decoder{{
        static_cast<const std::uint8_t*>(w.qdata), static_cast<const std::uint8_t*>(w.scales), w.k}};
    const unsigned tiles = static_cast<unsigned>(w.n / kRows);
    const auto launch = [&]<int Columns, bool Direct>(int first, int count) {
        const auto issue = [&]<int Warps>() {
            muse_mlp_tiled_projection_kernel<Columns, Direct, Warps><<<tiles, Warps * 32, 0, stream>>>(
                decoder, w.n, Direct ? xb : packed, xb, x.beyond_chunks, w.k, first, count, epilogue);
            CUDA_CHECK(cudaGetLastError());
        };
        // Match the pinned SM70 schedule: the A/B measures layout, not a new warp tuning policy.
        if constexpr (Columns <= 2) {
            if (tiles < 320 && w.k / (kSmallChunk * Nvfp4Decoder::kUnroll) >= 16 * 6) {
                issue.template operator()<16>();
                return;
            }
        }
        issue.template operator()<8>();
    };
    if (x.data == nullptr) {
        // On the measured Muse geometry use exact fixed-shape K stripes and
        // a single prepared narrow P8 activation. Unsupported shapes retain
        // the original tiled reader, and wide prefill is unchanged.
        const bool attention_shape=(w.k==6656&&w.n==4352)||(w.k==2048&&w.n==6656);
        const bool supported = attention_shape || (w.k == 6656 && w.n % 32 == 0) ||
            (w.n == 6656 && (w.k == 5888 || w.k == 7424 || w.k == 12544 ||
                             w.k == 14080 || w.k == 19968));
        if (supported) {
            const bool use_pack = x.tokens > 1;
            const std::uint16_t* plane=xb;
            const std::uint8_t* flags=nullptr;
            unsigned* any=nullptr;
            if(use_pack) {
                const auto groups=w.k*x.tokens/8;
                auto* data=static_cast<std::uint16_t*>(workspace.alloc_bytes(static_cast<std::size_t>(w.k)*x.tokens*2).data);
                auto* beyond=static_cast<std::uint8_t*>(workspace.alloc_bytes(static_cast<std::size_t>(w.k/64)*x.tokens).data);
                const bool measured_fast_shape=attention_shape||(w.k==6656&&(w.n==14848||w.n==25088||w.n==19968))||
                    (w.n==6656&&(w.k==7424||w.k==12544||w.k==19968));
                if(fast&&out&&measured_fast_shape) {
                    any=static_cast<unsigned*>(workspace.alloc_bytes(sizeof(unsigned)).data);
                    CUDA_CHECK(cudaMemsetAsync(any,0,sizeof(unsigned),stream));
                }
                muse_pack_narrow_p8<<<(groups+255)/256,256,0,stream>>>(
                    reinterpret_cast<const uint4*>(xb),reinterpret_cast<uint4*>(data),beyond,groups,any);
                CUDA_CHECK(cudaGetLastError());plane=data;flags=beyond;
            }
            const auto opt = [&]<int K,int Warps>() {
                if(use_pack) {
                    if(out != nullptr) {
                        if(any) {
                            muse_mlp_narrow_fast_kernel<K,Warps><<<tiles,Warps*32,0,stream>>>(
                                decoder.codes,decoder.scales,plane,x.tokens,w.n,out,epilogue.factor,any);
                        }
                        muse_mlp_compact_kernel<K,Warps><<<tiles,Warps*32,0,stream>>>(
                            decoder.codes,decoder.scales,plane,xb,flags,x.tokens,w.n,out,epilogue.factor,any);
                    } else {
                        muse_mlp_opt_kernel<K,Warps,false><<<tiles,Warps*32,0,stream>>>(
                            decoder.codes,decoder.scales,plane,xb,flags,x.tokens,epilogue);
                    }
                } else {
                    muse_mlp_opt_kernel<K,Warps,true><<<tiles,Warps*32,0,stream>>>(
                        decoder.codes,decoder.scales,xb,xb,nullptr,x.tokens,epilogue);
                }
                CUDA_CHECK(cudaGetLastError());
            };
            if(w.k==2048) return opt.template operator()<2048,8>();
            if(w.k==6656) return opt.template operator()<6656,8>();
            if(w.k==5888) return opt.template operator()<5888,8>();
            if(w.k==7424) return opt.template operator()<7424,8>();
            if(w.k==12544) return opt.template operator()<12544,16>();
            if(w.k==14080) return opt.template operator()<14080,16>();
            if(w.k==19968) return opt.template operator()<19968,16>();
        }
        launch.template operator()<1, true>(0, x.tokens);
        return;
    }
    for (int first = 0; first < x.tokens; first += 32) {
        const int count = std::min(32, x.tokens - first);
        if (count <= 8) { launch.template operator()<1, false>(first, count); }
        else if (count <= 16) { launch.template operator()<2, false>(first, count); }
        else { launch.template operator()<4, false>(first, count); }
    }
#else
    throw std::logic_error("Muse tile A/B was not built for Volta");
#endif
}

void project_muse_mlp_tile(const Tensor& input, const Weight& w, float* out, WorkspaceArena& workspace,
                           cudaStream_t stream) {
    project_muse_mlp_tile_impl(input,w,out,nullptr,workspace,stream,true);
}

void project_muse_mlp_reuse(const Tensor& input, const Weight& w, float* out,
                            WorkspaceArena& workspace, cudaStream_t stream) {
    constexpr int tile = 512;
    if (input.ne[0] != w.k || input.ne[1] <= 0 || input.ne[1] > kWideColumns ||
        input.dtype != DType::BF16 || input.data == nullptr || !input.is_contiguous() ||
        input.ne[2] != 1 || input.ne[3] != 1 || out == nullptr) {
        throw std::invalid_argument("Muse wide reuse projection geometry");
    }
    const int tokens = input.ne[1];
    const auto* bf16 = static_cast<const __nv_bfloat16*>(input.data);
    const auto separate = [&](int first, int count) {
        const Tensor x(const_cast<__nv_bfloat16*>(bf16 + std::int64_t(first)*w.k),DType::BF16,{w.k,count});
        project_muse_mlp_tile_impl(x,w,out+std::int64_t(first)*w.n,nullptr,workspace,stream,true);
    };
    const auto all_separate = [&] {
        for(int first=0;first<tokens;first+=tile) separate(first,std::min(tile,tokens-first));
    };
    const int tail = tokens % tile;
    const int wide = tail && !takes(tail) ? tokens-tail : tokens;
    if (!takes(tile) || wide <= tile) { all_separate(); return; }
    const int slab=slab_rows(w.n,w.k);
    const auto act_bytes=activation_bytes(w.k,wide);
    const auto weight_bytes=(std::size_t(slab)*w.k*sizeof(__half)+255)/256*256;
    const auto plane_bytes=(std::size_t(slab)*tile*sizeof(float)+255)/256*256;
    if(workspace.capacity()-workspace.used()<act_bytes+weight_bytes+plane_bytes+3*255) {
        all_separate();return;
    }
    {
        auto scope=workspace.scope();
        auto* x=static_cast<__half*>(workspace.alloc_bytes(act_bytes).data);
        auto* weights=static_cast<__half*>(workspace.alloc_bytes(weight_bytes).data);
        auto* plane=static_cast<float*>(workspace.alloc_bytes(plane_bytes).data);
        convert_activation(bf16,w.k,wide,x,stream);
        const auto* flags=beyond_columns(x,w.k,wide);
        constexpr int threads=256;
        for(int row=0;row<w.n;row+=slab) {
            const int count=std::min(slab,w.n-row);
            const dim3 grid((w.k/8+threads-1)/threads,count);
            muse_mlp_dequant_tiled<<<grid,threads,0,stream>>>(
                static_cast<const std::uint8_t*>(w.qdata),static_cast<const std::uint8_t*>(w.scales),
                row,w.k,weights);
            CUDA_CHECK(cudaGetLastError());
            for(int first=0;first<wide;first+=tile) {
                const int cols=std::min(tile,wide-first);
                gemm(weights,count,w.k,x+std::int64_t(first)*w.k,cols,plane,count,stream);
                const Saturation sat{bf16+std::int64_t(first)*w.k,flags+first,w.k};
                DestinationEpilogue epilogue;
                epilogue.set[0]=Destination{nullptr,w.n,0,0,w.n,false,out+std::int64_t(first)*w.n};
                epilogue.count=1;epilogue.factor=row_factor(w);
                const dim3 eg((count+threads-1)/threads,cols);
                epilogue_kernel<DestinationEpilogue><<<eg,threads,0,stream>>>(
                    plane,weights,sat,count,cols,row,epilogue);
                CUDA_CHECK(cudaGetLastError());
            }
        }
        static thread_local bool logged=false;
        if(!logged){std::fprintf(stderr,"MUSE_PREFILL_REUSE_ENABLED tokens=%d tile=%d n=%d k=%d\n",
                                tokens,tile,w.n,w.k);logged=true;}
    }
    if(wide<tokens) separate(wide,tokens-wide);
}

void project_muse_mlp_tile_bf16(const Tensor& input,const Weight& w,void* out,WorkspaceArena& work,
                              cudaStream_t stream) {
    project_muse_mlp_tile_impl(input,w,nullptr,static_cast<__nv_bfloat16*>(out),work,stream,false);
}

// CUDA's peer memcpy API cannot join the multi-device stream capture on the
// pinned CUDA 12.9 runtime. Peer UVA is already verified by DeviceContext.
// A vectorized device copy runs in exactly the same peer stream, with the
// same fork/join events; no host roundtrip or graph disable is necessary.
__global__ void muse_draft_peer_copy_kernel(uint4* __restrict__ dst,
                                            const uint4* __restrict__ src,std::size_t n) {
    const std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n)dst[i]=src[i];
}

void muse_draft_peer_copy(void* dst,const void* src,std::size_t bytes,cudaStream_t stream) {
    if(!bytes||bytes%sizeof(uint4)||reinterpret_cast<std::uintptr_t>(dst)%alignof(uint4)||
       reinterpret_cast<std::uintptr_t>(src)%alignof(uint4)) {
        throw std::invalid_argument("Muse draft peer copy requires aligned nonempty vectors");
    }
    const auto count=bytes/sizeof(uint4);
    muse_draft_peer_copy_kernel<<<static_cast<unsigned>((count+255)/256),256,0,stream>>>(
        static_cast<uint4*>(dst),static_cast<const uint4*>(src),count);
    CUDA_CHECK(cudaGetLastError());
}

// Copy one contiguous vocabulary shard into the original [tokens][vocab]
// FP32 plane. Each vector owns four adjacent logits; no arithmetic or reduction.
__global__ void muse_head_merge_kernel(uint4* __restrict__ dst,const uint4* __restrict__ src,
                                      int rows4,int full4,int first4,int cols) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<rows4*cols)dst[(i/rows4)*full4+first4+i%rows4]=src[i];
}
void muse_head_merge(void* dst,const void* src,int rows,int full,int first,int cols,cudaStream_t stream) {
    if(rows<=0||full<=0||first<0||first+rows>full||cols<=0||rows%4||full%4||first%4||
       reinterpret_cast<std::uintptr_t>(dst)%alignof(uint4)||reinterpret_cast<std::uintptr_t>(src)%alignof(uint4))
        throw std::invalid_argument("Muse head shard copy geometry");
    const int vectors=rows/4*cols;
    muse_head_merge_kernel<<<(vectors+255)/256,256,0,stream>>>(
        static_cast<uint4*>(dst),static_cast<const uint4*>(src),rows/4,full/4,first/4,cols);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

std::size_t validate_tile_set(std::span<const Weight> weights, bool independent = false) {
#if !defined(NINFER_TIER_VOLTA)
    throw std::invalid_argument("Muse MLP tiling was not built for Volta");
#endif
    if (current_device_compute_capability() != 70 || !current_device_volta() ||
        weights.empty() || (!independent && weights.size() % 2 != 0)) {
        throw std::invalid_argument("Muse MLP tiling requires actual SM70 with matching MLP matrices");
    }
    int current = -1;
    CUDA_CHECK(cudaGetDevice(&current));
    std::size_t max_scratch = 0;
    std::vector<std::pair<std::uintptr_t, std::uintptr_t>> views;
    for (const auto& w : weights) {
        const auto g = check_geometry(w);
        cudaPointerAttributes attributes{};
        const auto queried = cudaPointerGetAttributes(&attributes, w.qdata);
        if (queried == cudaErrorInvalidValue) {
            (void)cudaGetLastError();
            throw std::invalid_argument("Muse MLP tiling needs GPU-local weight storage");
        }
        CUDA_CHECK(queried);
        if (attributes.type != cudaMemoryTypeDevice || attributes.device != current) {
            throw std::invalid_argument("Muse tile A/B refuses nonlocal or host weights");
        }
        max_scratch = std::max(max_scratch, planes_end(g));
        const auto start = reinterpret_cast<std::uintptr_t>(w.qdata);
        if (w.payload_bytes > std::numeric_limits<std::uintptr_t>::max() - start) {
            throw std::invalid_argument("Muse tile A/B invalid device tensor span");
        }
        views.emplace_back(start, start + w.payload_bytes);
    }
    std::sort(views.begin(), views.end());
    for (std::size_t i = 1; i < views.size(); ++i) {
        if (views[i - 1].second > views[i].first) {
            throw std::invalid_argument("Muse tile A/B refuses aliased matrices");
        }
    }
    return max_scratch;
}

} // namespace

bool supports_muse_mlp_tiles(std::span<const Weight> weights, bool check_headroom, bool independent) {
    std::size_t scratch = 0;
    try {
        scratch = validate_tile_set(weights, independent);
    } catch (const std::invalid_argument&) {
        return false;
    }
    if (!check_headroom) { return true; }
    std::size_t available = 0, total = 0;
    CUDA_CHECK(cudaMemGetInfo(&available, &total));
    return has_staging_headroom(available, scratch);
}

void prepare_muse_mlp_tiles(std::span<const Weight> weights, std::size_t rank, bool probe,
                            cudaStream_t stream, bool independent) {
    const auto max_scratch = validate_tile_set(weights, independent);
    DeviceBuffer scratch(max_scratch);
    for (std::size_t i = 0; i < weights.size(); ++i) {
        const auto& w = weights[i];
        if (probe && i < 2) {
            Probe p(w, stream);
            p.reference();
            repack(w, check_geometry(w), scratch, stream);
            p.compare(rank,i==0?"gate_up":"down",true);
            group_probe_enabled=false;
            p.reference(true);
            group_probe_enabled=true;
            p.compare(rank,i==0?"gate_up":"down",true,"MUSE_FAST_PROBE");
            p.compare_reuse(rank,i==0?"gate_up":"down");
        } else {
            repack(w, check_geometry(w), scratch, stream);
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::fprintf(stderr, "MUSE_TILE_ENABLED rank=%zu matrices=%zu scratch_bytes=%zu resident_extra=0\n",
                 rank, weights.size(), max_scratch);
}


// Attention matrices have their own optional all-rank preflight. Repacking
// changes no payload size, quantization, divisor, or wide/prompt matrix
// product; it only changes the local code/scale addresses.
void prepare_muse_attention_tiles(std::span<const Weight> weights,std::size_t rank,
                                  bool probe,cudaStream_t stream) {
    const auto max_scratch=validate_tile_set(weights);
    DeviceBuffer scratch(max_scratch);
    for(std::size_t i=0;i<weights.size();++i) {
        const auto& w=weights[i];
        if(probe&&i<2) {
            Probe p(w,stream);
            p.reference();
            repack(w,check_geometry(w),scratch,stream);
            p.compare(rank,i==0?"qkvg":"output",true,"MUSE_ATTN_TILE_PROBE");
            p.compare_reuse(rank,i==0?"qkvg":"output");
        } else repack(w,check_geometry(w),scratch,stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::fprintf(stderr,"MUSE_ATTN_TILE_ENABLED rank=%zu matrices=%zu scratch_bytes=%zu resident_extra=0\n",
                 rank,weights.size(),max_scratch);
}

} // namespace ninfer::ops::detail::sm70
