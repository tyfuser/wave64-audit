/*
 * Example: Portable CUDA (Warp-32) / ROCm-HIP (Wavefront-64) Attention Kernel
 *
 * Run:
 *   wave64-audit examples/portable_wave64_attn.cu
 *
 * Expected result: 0 findings (Wavefront-64 clean).
 */

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_HCC__)
#include <hip/hip_runtime.h>
#include <rccl/rccl.h>
constexpr int WARP_SIZE = 64;
using lane_mask_t = uint64_t;
#define SHFL_XOR(val, offset) __shfl_xor((val), (offset), WARP_SIZE)
#define BALLOT_ACTIVE(pred) __ballot((pred))
#define GPU_STREAM_SYNC(s) hipStreamSynchronize((s))
#else
#include <cuda_runtime.h>
#include <nccl.h>
constexpr int WARP_SIZE = 32;
using lane_mask_t = uint64_t;
#define SHFL_XOR(val, offset) __shfl_xor_sync(0xffffffffu, (val), (offset), WARP_SIZE)
#define BALLOT_ACTIVE(pred) static_cast<uint64_t>(__ballot_sync(0xffffffffu, (pred)))
#define GPU_STREAM_SYNC(s) cudaStreamSynchronize((s))
#endif

#include <cstdint>
#include <math.h>

constexpr int HEAD_DIM = 128;
constexpr int ELEMS_PER_LANE = HEAD_DIM / WARP_SIZE;

__device__ __forceinline__ float warp_reduce_sum_portable(float val) {
#pragma unroll
    for (int offset = WARP_SIZE >> 1; offset > 0; offset >>= 1) {
        val += SHFL_XOR(val, offset);
    }
    return val;
}

__global__ void decode_attention_portable(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int seq_len,
    float scale) {
    // +1 padded inner dimension prevents 32-bank / LDS bank conflicts
    __shared__ float smem_scores[8][WARP_SIZE + 1];

    const int tid = threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid & (WARP_SIZE - 1);

    // 64-bit lane mask preserves all 64 lanes on Wavefront-64
    uint64_t active_mask = BALLOT_ACTIVE(tid < seq_len);

    // Portable strided loop covers HEAD_DIM across both 32-lane and 64-lane waves
    float acc = 0.0f;
    for (int d = lane_id; d < HEAD_DIM; d += WARP_SIZE) {
        acc += q[d] * k[d];
    }

    float total = warp_reduce_sum_portable(acc) * scale;
    if (active_mask != 0ULL) {
        smem_scores[warp_id][lane_id] = total;
    }
    __syncthreads();

    if (lane_id == 0 && warp_id == 0) {
        out[blockIdx.x] = smem_scores[0][0];
    }
}

void reduce_hidden_states_portable(
    const float* sendbuf,
    float* recvbuf,
    size_t count,
    ncclComm_t comm,
    cudaStream_t stream) {
    // stream-guarded: synchronized before downstream host/device reads
    ncclAllReduce(sendbuf, recvbuf, count, ncclFloat, ncclSum, comm, stream);
    cudaStreamSynchronize(stream);
}
