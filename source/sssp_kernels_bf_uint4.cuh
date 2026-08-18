#pragma once
#include <cstdint>
#include <cuda.h>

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

__global__ void bellman_ford_kernel_quantized(
    const uint32_t *__restrict__ offsets, const uint32_t *__restrict__ edges,
    const uint32_t *__restrict__ packed_weights,
    const float *__restrict__ scales, float *__restrict__ distances,
    const uint32_t n_vertices) {
    uint32_t u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n_vertices)
        return;

    float dist_u = distances[u];

    if (dist_u >= 3.402823466e+38F)
        return;

    uint32_t start_edge = offsets[u];
    uint32_t end_edge = offsets[u + 1];
    float scale_u = scales[u];

    for (uint32_t i = start_edge; i < end_edge; i++) {
        uint32_t v = edges[i];

        uint32_t packed_idx = i / 8;
        uint32_t shift = (i % 8) * 4;
        uint32_t packed_val = packed_weights[packed_idx];
        uint32_t int4_weight = (packed_val >> shift) & 0xF;
        float weight = static_cast<float>(int4_weight) * scale_u;
        float new_dist = dist_u + weight;
        atomicMinFloat(&distances[v], new_dist);
    }
}