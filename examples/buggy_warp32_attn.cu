/*
 * Example: Buggy NVIDIA Warp-32 Attention Kernel (fails on ROCm / Hygon DCU Wavefront-64)
 *
 * Run:
 *   wave64-audit examples/buggy_warp32_attn.cu
 *
 * This kernel intentionally demonstrates all 11 Warp-32 -> Wavefront-64 porting hazards
 * detected by wave64-audit (W64-001 through W64-011).
 */

#include <cuda_runtime.h>
#include <nccl.h>
#include <cstdint>
#include <math.h>

// W64-005: Hardcoded WARP_SIZE = 32 without __HIP_PLATFORM_AMD__ guard
constexpr int WARP_SIZE = 32;
constexpr int HEAD_DIM = 128;

__device__ __forceinline__ float warp_reduce_sum_buggy(float val) {
    // W64-002: Butterfly loop starts at 16, missing the offset=32 step on Wavefront-64
    for (int offset = 16; offset > 0; offset >>= 1) {
        // W64-001: 32-bit mask drops lanes 32..63 on Wavefront-64
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__global__ void decode_attention_warp32_buggy(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int seq_len,
    float scale) {
    // W64-006: Unpadded 2D shared memory with inner dim 32 causes 32-bank / LDS conflicts
    __shared__ float smem_scores[8][32];

    const int tid = threadIdx.x;
    // W64-004: Hardcoded Warp-32 bitshift and bitmask
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    // W64-003: 32-bit ballot mask truncates upper 32 lanes on Wavefront-64
    unsigned int active_mask = __ballot_sync(0xffffffffu, tid < seq_len);
    // W64-011: 32-bit __popc on ballot mask drops upper 32 lanes on Wavefront-64
    int active_count = __popc(active_mask);

    // W64-010: Hardcoded Warp-32 head-dim divisor
    constexpr int elems_per_lane = HEAD_DIM / 32;

    // W64-009: Unguarded CUDA-only cooperative_groups tiled_partition<32>
    auto tile = cooperative_groups::tiled_partition<32>(cooperative_groups::this_thread_block());

    // W64-007: Assumes 32 lanes * 4 elements = 128 (leaves lanes 32..63 idle/OOB on Wave64)
    const int d_base = lane_id * 4;

    float acc = 0.0f;
    for (int i = 0; i < elems_per_lane; ++i) {
        acc += q[d_base + i] * k[d_base + i];
    }

    float total = warp_reduce_sum_buggy(acc) * scale;
    if (active_count > 0 && lane_id < tile.size()) {
        smem_scores[warp_id][lane_id] = total;
    }
    __syncthreads();

    if (lane_id == 0 && warp_id == 0) {
        out[blockIdx.x] = smem_scores[0][0];
    }
}

void reduce_hidden_states_buggy(
    const float* sendbuf,
    float* recvbuf,
    size_t count,
    ncclComm_t comm,
    cudaStream_t stream) {
    // W64-008: Multi-GPU collective without synchronization
    ncclAllReduce(sendbuf, recvbuf, count, ncclFloat, ncclSum, comm, stream);
}
