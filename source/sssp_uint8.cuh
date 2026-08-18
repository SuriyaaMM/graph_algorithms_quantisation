#pragma once
#include "utils.cuh"

__global__ void __sssp_kernel_uint8_u32_f32(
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

            const float w = static_cast<float>(uint8_val) * scale_u;

            float new_dist = distance_u + w;
            float old_dist = __atomic_min_float(&distances[v], new_dist);

            if (new_dist < old_dist) {
                if (atomicCAS(&in_queue[v], 0, 1) == 0) {
                    uint32_t ticket = atomicAdd(next_queue_size, 1);
                    next_queue[ticket] = v;
                }
            }
        }
    }
}

__global__ void __sssp_kernel_uint8_logscale_u32_f32(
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
            float old_dist = __atomic_min_float(&distances[v], new_dist);

            if (new_dist < old_dist) {
                if (atomicCAS(&in_queue[v], 0, 1) == 0) {
                    uint32_t ticket = atomicAdd(next_queue_size, 1);
                    next_queue[ticket] = v;
                }
            }
        }
    }
}

template <auto __kernel>
metrics_t
sssp_uint8(std::vector<uint32_t> &offsets, std::vector<uint32_t> &edges,
           std::vector<uint32_t> &packed_weights, std::vector<float> &scales,
           std::vector<float> &distances, uint32_t start_node,
           const uint32_t &n_vertices, const uint32_t &n_edges) {

    metrics_t metrics = {};
    cudaError_t err;

    uint32_t *d_offsets, *d_edges, *d_queue, *d_queue_size, *d_next_queue,
        *d_next_queue_size, *d_in_queue, *d_packed_weights;
    float *d_scales, *d_distances;

    __SSSP_CONSTANTS(uint32_t, float, n_vertices, n_edges);
    const size_t sib_d_packed = sizeof(uint32_t) * packed_weights.size();
    const size_t sib_d_scales = sizeof(float) * n_vertices;

    __CU_ALLOC(d_offsets, sib_d_offsets);
    __CU_ALLOC(d_edges, sib_d_edges);
    __CU_ALLOC(d_distances, sib_d_distances);
    __CU_ALLOC(d_queue, sib_d_queue);
    __CU_ALLOC(d_queue_size, sizeof(uint32_t));
    __CU_ALLOC(d_next_queue, sib_d_queue);
    __CU_ALLOC(d_next_queue_size, sizeof(uint32_t));
    __CU_ALLOC(d_in_queue, sib_d_in_queue);
    __CU_ALLOC(d_packed_weights, sib_d_packed);
    __CU_ALLOC(d_scales, sib_d_scales);

    __CU_COPYHTD(d_offsets, offsets.data(), sib_d_offsets);
    __CU_COPYHTD(d_edges, edges.data(), sib_d_edges);
    __CU_COPYHTD(d_distances, distances.data(), sib_d_distances);
    __CU_COPYHTD(d_queue, &start_node, sizeof(uint32_t));
    __CU_COPYHTD(d_queue_size, &one, sizeof(uint32_t));
    __CU_COPYHTD(d_next_queue_size, &zero, sizeof(uint32_t));
    __CU_COPYHTD(d_scales, scales.data(), sib_d_scales);
    __CU_COPYHTD(d_packed_weights, packed_weights.data(), sib_d_packed);

    __CU_CLEAR(d_in_queue, sib_d_in_queue);
    __CU_COPYHTD(&d_in_queue[start_node], &initial_in_queue_flag,
                 sizeof(uint32_t));

    metrics.begin_now("sssp_uint8");
    while (queue_size != 0) {
        metrics.n_queue += queue_size;
        metrics.n_iterations++;

        __CU_MLP(queue_size);
        __kernel<<<grid_dim, block_dim>>>(
            d_offsets, d_edges, d_packed_weights, d_scales, d_distances,
            d_queue, d_queue_size, d_next_queue, d_next_queue_size, d_in_queue,
            n_vertices);

        CUDA_CHECK(cudaDeviceSynchronize(), "failed sssp iteration");

        __CU_COPYDTH(&next_queue_size, d_next_queue_size, sizeof(uint32_t));
        __CU_COPYHTD(d_next_queue_size, &zero, sizeof(uint32_t));

        queue_size = next_queue_size;
        __CU_COPYHTD(d_queue_size, &queue_size, sizeof(uint32_t));

        std::swap(d_queue, d_next_queue);
    }
    metrics.end_now("sssp_uint8");

    __CU_COPYDTH(distances.data(), d_distances, sib_d_distances);

    cudaFree(d_offsets);
    cudaFree(d_edges);
    cudaFree(d_distances);
    cudaFree(d_queue);
    cudaFree(d_queue_size);
    cudaFree(d_next_queue);
    cudaFree(d_next_queue_size);
    cudaFree(d_in_queue);
    cudaFree(d_scales);
    cudaFree(d_packed_weights);

    return metrics;
}