#pragma once
#include "utils.cuh"

__global__ void
__sssp_kernel_u32_fp32(uint32_t *offsets, uint32_t *edges, float *weights,
                       float *distances, uint32_t *queue, uint32_t *queue_size,
                       uint32_t *next_queue, uint32_t *next_queue_size,
                       uint32_t *in_queue, uint32_t n_vertices) {

    uint64_t gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < *queue_size) {
        const uint32_t u = queue[gid];
        const float distance_u = distances[u];

        in_queue[u] = 0;

        const uint32_t n_begin = offsets[u];
        const uint32_t n_end = offsets[u + 1];

        for (uint32_t i = n_begin; i < n_end; ++i) {
            const uint32_t v = edges[i];
            const float w = weights[i];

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

metrics_t sssp(std::vector<uint32_t> &offsets, std::vector<uint32_t> &edges,
               std::vector<float> &weights, std::vector<float> &distances,
               uint32_t start_node, const uint32_t &n_vertices,
               const uint32_t &n_edges) {

    metrics_t metrics = {};
    cudaError_t err;

    uint32_t *d_offsets, *d_edges, *d_queue, *d_queue_size, *d_next_queue,
        *d_next_queue_size, *d_in_queue;
    float *d_weights, *d_distances;

    __SSSP_CONSTANTS(uint32_t, float, n_vertices, n_edges);

    __CU_ALLOC(d_offsets, sib_d_offsets);
    __CU_ALLOC(d_edges, sib_d_edges);
    __CU_ALLOC(d_weights, sib_d_weights);
    __CU_ALLOC(d_distances, sib_d_distances);
    __CU_ALLOC(d_queue, sib_d_queue);
    __CU_ALLOC(d_queue_size, sizeof(uint32_t));
    __CU_ALLOC(d_next_queue, sib_d_queue);
    __CU_ALLOC(d_next_queue_size, sizeof(uint32_t));
    __CU_ALLOC(d_in_queue, sib_d_in_queue);

    __CU_COPYHTD(d_offsets, offsets.data(), sib_d_offsets);
    __CU_COPYHTD(d_edges, edges.data(), sib_d_edges);
    __CU_COPYHTD(d_weights, weights.data(), sib_d_weights);
    __CU_COPYHTD(d_distances, distances.data(), sib_d_distances);
    __CU_COPYHTD(d_queue, &start_node, sizeof(uint32_t));
    __CU_COPYHTD(d_queue_size, &one, sizeof(uint32_t));
    __CU_COPYHTD(d_next_queue_size, &zero, sizeof(uint32_t));

    __CU_CLEAR(d_in_queue, sib_d_in_queue);
    __CU_COPYHTD(&d_in_queue[start_node], &initial_in_queue_flag,
                 sizeof(uint32_t));

    metrics.begin_now("sssp");
    while (queue_size != 0) {
        metrics.n_queue += queue_size;
        metrics.n_iterations++;

        __CU_MLP(queue_size);
        __sssp_kernel_u32_fp32<<<grid_dim, block_dim>>>(
            d_offsets, d_edges, d_weights, d_distances, d_queue, d_queue_size,
            d_next_queue, d_next_queue_size, d_in_queue, n_vertices);

        CUDA_CHECK(cudaDeviceSynchronize(), "failed sssp iteration");

        __CU_COPYDTH(&next_queue_size, d_next_queue_size, sizeof(uint32_t));
        __CU_COPYHTD(d_next_queue_size, &zero, sizeof(uint32_t));

        queue_size = next_queue_size;
        __CU_COPYHTD(d_queue_size, &queue_size, sizeof(uint32_t));

        std::swap(d_queue, d_next_queue);
    }
    metrics.end_now("sssp");

    __CU_COPYDTH(distances.data(), d_distances, sib_d_distances);

    cudaFree(d_offsets);
    cudaFree(d_edges);
    cudaFree(d_weights);
    cudaFree(d_distances);
    cudaFree(d_queue);
    cudaFree(d_queue_size);
    cudaFree(d_next_queue);
    cudaFree(d_next_queue_size);
    cudaFree(d_in_queue);

    return metrics;
}