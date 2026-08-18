#include <cuda.h>
#include <cuda_fp16.h>
#include <device_atomic_functions.h>

__device__ __forceinline__ float atomicMinFloat(float *address, float val) {
    int *address_as_i = (int *)address;
    int old = *address_as_i, assumed;
    do {
        assumed = old;
        if (__int_as_float(assumed) <= val)
            break;
        old = atomicCAS(address_as_i, assumed, __float_as_int(val));
    } while (assumed != old);
    return __int_as_float(old);
}

__global__ void sssp_kernel_uint8(uint32_t *offsets, uint32_t *edges,
                                  uint32_t *packed_weights, float *scales,
                                  float *distances, uint32_t *queue,
                                  uint32_t *queue_size, uint32_t *next_queue,
                                  uint32_t *next_queue_size, uint32_t *in_queue,
                                  uint32_t n_vertices) {

    uint64_t gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < *queue_size) {
        const uint32_t u = queue[gid];
        const float distance_u = distances[u];
        const float scale_u = __ldg(&scales[u]);

        in_queue[u] = 0;

        const uint32_t n_begin = offsets[u];
        const uint32_t n_end = offsets[u + 1];

        uint32_t current_block_idx = 0xFFFFFFFF;
        uint32_t packed_block = 0;

        for (uint32_t i = n_begin; i < n_end; ++i) {
            const uint32_t v = edges[i];

            const uint32_t block_idx = i / 4;
            if (block_idx != current_block_idx) {
                packed_block = __ldg(&packed_weights[block_idx]);
                current_block_idx = block_idx;
            }

            const uint32_t bit_offset = (i % 4) * 8;
            const uint8_t uint8_val = (packed_block >> bit_offset) & 0xFF;

            const float w = static_cast<float>(uint8_val) * scale_u;

            float new_dist = distance_u + w;
            float old_dist = atomicMinFloat(&distances[v], new_dist);

            if (new_dist < old_dist) {
                if (atomicCAS(&in_queue[v], 0, 1) == 0) {
                    uint32_t ticket = atomicAdd(next_queue_size, 1);
                    next_queue[ticket] = v;
                }
            }
        }
    }
}

__global__ void sssp_kernel_uint8_logscale(
    uint32_t *offsets, uint32_t *edges, uint32_t *packed_weights, float *scales,
    float *distances, uint32_t *queue, uint32_t *queue_size,
    uint32_t *next_queue, uint32_t *next_queue_size, uint32_t *in_queue,
    uint32_t n_vertices) {

    uint64_t gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < *queue_size) {
        const uint32_t u = queue[gid];
        const float distance_u = distances[u];
        const float scale_u = __ldg(&scales[u]);

        in_queue[u] = 0;

        const uint32_t n_begin = offsets[u];
        const uint32_t n_end = offsets[u + 1];

        uint32_t current_block_idx = 0xFFFFFFFF;
        uint32_t packed_block = 0;

        for (uint32_t i = n_begin; i < n_end; ++i) {
            const uint32_t v = edges[i];

            const uint32_t block_idx = i / 4;
            if (block_idx != current_block_idx) {
                packed_block = __ldg(&packed_weights[block_idx]);
                current_block_idx = block_idx;
            }

            const uint32_t bit_offset = (i % 4) * 8;
            const uint8_t uint8_val = (packed_block >> bit_offset) & 0xFF;

            const float w = exp2f(static_cast<float>(uint8_val) * scale_u);

            float new_dist = distance_u + w;
            float old_dist = atomicMinFloat(&distances[v], new_dist);

            if (new_dist < old_dist) {
                if (atomicCAS(&in_queue[v], 0, 1) == 0) {
                    uint32_t ticket = atomicAdd(next_queue_size, 1);
                    next_queue[ticket] = v;
                }
            }
        }
    }
}