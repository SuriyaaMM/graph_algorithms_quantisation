#pragma once
#include "utils.cuh"
#include <algorithm>
#include <cmath>
#include <vector>

__global__ void __bc_forward_kernel_uint8_f32(
    uint32_t *offsets, uint32_t *edges, uint32_t *packed_weights, float *scales,
    float *distances, float *sigma, uint32_t *queue, uint32_t queue_size) {

    uint64_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < queue_size) {
        const uint32_t u = queue[gid];
        const float dist_u = distances[u];
        const float sigma_u = sigma[u];
        const float scale_u = __ldg(&scales[u]);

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

            if (fabsf((dist_u + w) - distances[v]) <=
                __BC_EPSILON(distances[v])) {
                atomicAdd(&sigma[v], sigma_u);
            }
        }
    }
}

__global__ void __bc_forward_kernel_uint8_logscale_f32(
    uint32_t *offsets, uint32_t *edges, uint32_t *packed_weights, float *scales,
    float *distances, float *sigma, uint32_t *queue, uint32_t queue_size) {

    uint64_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < queue_size) {
        const uint32_t u = queue[gid];
        const float dist_u = distances[u];
        const float sigma_u = sigma[u];
        const float scale_u = __ldg(&scales[u]);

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

            if (fabsf((dist_u + w) - distances[v]) <=
                __BC_EPSILON(distances[v])) {
                atomicAdd(&sigma[v], sigma_u);
            }
        }
    }
}

__global__ void __bc_backward_kernel_uint8_f32(
    uint32_t *offsets, uint32_t *edges, uint32_t *packed_weights, float *scales,
    float *distances, float *sigma, float *dependencies, uint32_t *queue,
    uint32_t queue_size) {

    uint64_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < queue_size) {
        const uint32_t u = queue[gid];
        const float dist_u = distances[u];
        const float sigma_u = sigma[u];
        const float scale_u = __ldg(&scales[u]);

        const uint32_t n_begin = offsets[u];
        const uint32_t n_end = offsets[u + 1];
        float local_dependencies = 0.0f;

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

            if (fabsf((dist_u + w) - distances[v]) <=
                __BC_EPSILON(distances[v])) {
                if (sigma[v] > 0.0f) {
                    local_dependencies +=
                        (sigma_u / sigma[v]) * (1.0f + dependencies[v]);
                }
            }
        }
        dependencies[u] = local_dependencies;
    }
}

__global__ void __bc_backward_kernel_uint8_logscale_f32(
    uint32_t *offsets, uint32_t *edges, uint32_t *packed_weights, float *scales,
    float *distances, float *sigma, float *dependencies, uint32_t *queue,
    uint32_t queue_size) {

    uint64_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < queue_size) {
        const uint32_t u = queue[gid];
        const float dist_u = distances[u];
        const float sigma_u = sigma[u];
        const float scale_u = __ldg(&scales[u]);

        const uint32_t n_begin = offsets[u];
        const uint32_t n_end = offsets[u + 1];
        float local_dependencies = 0.0f;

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

            if (fabsf((dist_u + w) - distances[v]) <=
                __BC_EPSILON(distances[v])) {
                if (sigma[v] > 0.0f) {
                    local_dependencies +=
                        (sigma_u / sigma[v]) * (1.0f + dependencies[v]);
                }
            }
        }
        dependencies[u] = local_dependencies;
    }
}

template <auto __sssp_kernel, auto __forward_kernel, auto __backward_kernel>
metrics_t bc_uint8(std::vector<uint32_t> &offsets, std::vector<uint32_t> &edges,
                   std::vector<uint32_t> &packed_weights,
                   std::vector<float> &scales, std::vector<float> &centrality,
                   uint32_t start_node, const uint32_t &n_vertices,
                   const uint32_t &n_edges) {

    metrics_t metrics = {};
    cudaError_t err;

    __SSSP_CONSTANTS(uint32_t, float, n_vertices, n_edges);
    const size_t sib_d_packed = sizeof(uint32_t) * packed_weights.size();
    const size_t sib_d_scales = sizeof(float) * n_vertices;
    const size_t sib_d_float_vertices = sizeof(float) * n_vertices;

    uint32_t *d_offsets, *d_edges, *d_queue, *d_queue_size, *d_next_queue,
        *d_next_queue_size, *d_in_queue, *d_packed_weights;
    float *d_scales, *d_distances, *d_sigma, *d_dependencies, *d_centrality;

    __CU_ALLOC(d_offsets, sib_d_offsets);
    __CU_ALLOC(d_edges, sib_d_edges);
    __CU_ALLOC(d_distances, sib_d_float_vertices);
    __CU_ALLOC(d_sigma, sib_d_float_vertices);
    __CU_ALLOC(d_dependencies, sib_d_float_vertices);
    __CU_ALLOC(d_centrality, sib_d_float_vertices);
    __CU_ALLOC(d_queue, sib_d_queue);
    __CU_ALLOC(d_queue_size, sizeof(uint32_t));
    __CU_ALLOC(d_next_queue, sib_d_queue);
    __CU_ALLOC(d_next_queue_size, sizeof(uint32_t));
    __CU_ALLOC(d_in_queue, sib_d_in_queue);
    __CU_ALLOC(d_packed_weights, sib_d_packed);
    __CU_ALLOC(d_scales, sib_d_scales);

    std::vector<float> h_distances(n_vertices,
                                   std::numeric_limits<float>::max());
    h_distances[start_node] = 0.0f;

    __CU_COPYHTD(d_offsets, offsets.data(), sib_d_offsets);
    __CU_COPYHTD(d_edges, edges.data(), sib_d_edges);
    __CU_COPYHTD(d_distances, h_distances.data(), sib_d_float_vertices);
    __CU_COPYHTD(d_centrality, centrality.data(), sib_d_float_vertices);
    __CU_COPYHTD(d_queue, &start_node, sizeof(uint32_t));
    __CU_COPYHTD(d_queue_size, &one, sizeof(uint32_t));
    __CU_COPYHTD(d_next_queue_size, &zero, sizeof(uint32_t));
    __CU_COPYHTD(d_scales, scales.data(), sib_d_scales);
    __CU_COPYHTD(d_packed_weights, packed_weights.data(), sib_d_packed);

    __CU_CLEAR(d_in_queue, sib_d_in_queue);
    __CU_COPYHTD(&d_in_queue[start_node], &initial_in_queue_flag,
                 sizeof(uint32_t));

    metrics.begin_now("bc_uint8");

    while (queue_size != 0) {
        metrics.n_queue += queue_size;
        metrics.n_iterations++;

        __CU_MLP(queue_size);
        __sssp_kernel<<<grid_dim, block_dim>>>(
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

    __CU_COPYDTH(h_distances.data(), d_distances, sib_d_float_vertices);
    std::vector<uint32_t> reachable;
    for (uint32_t i = 0; i < n_vertices; ++i) {
        if (h_distances[i] < std::numeric_limits<float>::max()) {
            reachable.push_back(i);
        }
    }
    std::sort(reachable.begin(), reachable.end(), [&](uint32_t a, uint32_t b) {
        return h_distances[a] < h_distances[b];
    });

    std::vector<std::vector<uint32_t>> levels;
    if (!reachable.empty()) {
        levels.push_back({reachable[0]});
        for (size_t i = 1; i < reachable.size(); ++i) {
            uint32_t u = reachable[i];
            uint32_t prev = levels.back().back();

            if (std::fabs(h_distances[u] - h_distances[prev]) <=
                __BC_EPSILON(h_distances[prev])) {
                levels.back().push_back(u);
            } else {
                levels.push_back({u});
            }
        }
    }

    __CU_CLEAR(d_sigma, sib_d_float_vertices);
    float initial_sigma = 1.0f;
    __CU_COPYHTD(&d_sigma[start_node], &initial_sigma, sizeof(float));

    for (const auto &level : levels) {
        uint32_t lvl_size = level.size();
        __CU_COPYHTD(d_queue, level.data(), sizeof(uint32_t) * lvl_size);

        __CU_MLP(lvl_size);
        __forward_kernel<<<grid_dim, block_dim>>>(
            d_offsets, d_edges, d_packed_weights, d_scales, d_distances,
            d_sigma, d_queue, lvl_size);
        CUDA_CHECK(cudaDeviceSynchronize(), "failed uint8 forward phase");
    }

    __CU_CLEAR(d_dependencies, sib_d_float_vertices);
    for (auto it = levels.rbegin(); it != levels.rend(); ++it) {
        uint32_t lvl_size = it->size();
        __CU_COPYHTD(d_queue, it->data(), sizeof(uint32_t) * lvl_size);

        __CU_MLP(lvl_size);
        __backward_kernel<<<grid_dim, block_dim>>>(
            d_offsets, d_edges, d_packed_weights, d_scales, d_distances,
            d_sigma, d_dependencies, d_queue, lvl_size);
        CUDA_CHECK(cudaDeviceSynchronize(), "failed uint8 backward phase");
    }

    __CU_MLP(n_vertices);
    __bc_accumulate_kernel<<<grid_dim, block_dim>>>(
        d_centrality, d_dependencies, n_vertices, start_node);
    CUDA_CHECK(cudaDeviceSynchronize(), "failed centrality accumulation");

    metrics.end_now("bc_uint8");
    __CU_COPYDTH(centrality.data(), d_centrality, sib_d_float_vertices);

    cudaFree(d_offsets);
    cudaFree(d_edges);
    cudaFree(d_distances);
    cudaFree(d_sigma);
    cudaFree(d_dependencies);
    cudaFree(d_centrality);
    cudaFree(d_queue);
    cudaFree(d_queue_size);
    cudaFree(d_next_queue);
    cudaFree(d_next_queue_size);
    cudaFree(d_in_queue);
    cudaFree(d_scales);
    cudaFree(d_packed_weights);

    return metrics;
}