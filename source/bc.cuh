#pragma once
#include "utils.cuh"

__global__ void __bc_weighted_forward_kernel_fp32(
    uint32_t *offsets, uint32_t *edges, float *weights, float *distances,
    float *sigma, uint32_t *queue, uint32_t queue_size) {
    uint64_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < queue_size) {
        const uint32_t u = queue[gid];
        const float sigma_u = sigma[u];
        const float dist_u = distances[u];

        const uint32_t n_begin = offsets[u];
        const uint32_t n_end = offsets[u + 1];

        for (uint32_t i = n_begin; i < n_end; ++i) {
            const uint32_t v = edges[i];
            const float w = weights[i];

            if (fabsf((dist_u + w) - distances[v]) <=
                __BC_EPSILON(distances[v])) {
                atomicAdd(&sigma[v], sigma_u);
            }
        }
    }
}

__global__ void __bc_weighted_backward_kernel_fp32(
    uint32_t *offsets, uint32_t *edges, float *weights, float *distances,
    float *sigma, float *dependencies, uint32_t *queue, uint32_t queue_size) {

    uint64_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < queue_size) {
        const uint32_t u = queue[gid];
        const float dist_u = distances[u];
        const float sigma_u = sigma[u];

        const uint32_t n_begin = offsets[u];
        const uint32_t n_end = offsets[u + 1];
        float local_dependencies = 0.0f;

        for (uint32_t i = n_begin; i < n_end; ++i) {
            const uint32_t v = edges[i];
            const float w = weights[i];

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

__global__ void __bc_accumulate_kernel(float *centrality, float *dependencies,
                                       uint32_t n_vertices,
                                       uint32_t start_node) {
    uint64_t u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u < n_vertices && u != start_node) {
        atomicAdd(&centrality[u], dependencies[u]);
    }
}

template <auto __sssp_kernel>
metrics_t bc_fp32(std::vector<uint32_t> &offsets, std::vector<uint32_t> &edges,
                  std::vector<float> &weights, std::vector<float> &centrality,
                  uint32_t start_node, const uint32_t &n_vertices,
                  const uint32_t &n_edges) {

    metrics_t metrics = {};
    cudaError_t err;

    __SSSP_CONSTANTS(uint32_t, float, n_vertices, n_edges);

    uint32_t *d_offsets, *d_edges, *d_queue, *d_queue_size, *d_next_queue,
        *d_next_queue_size, *d_in_queue;
    float *d_weights, *d_distances, *d_sigma, *d_dependencies, *d_centrality;

    const size_t sib_d_float_vertices = sizeof(float) * n_vertices;

    __CU_ALLOC(d_offsets, sib_d_offsets);
    __CU_ALLOC(d_edges, sib_d_edges);
    __CU_ALLOC(d_weights, sib_d_weights);
    __CU_ALLOC(d_distances, sib_d_distances);
    __CU_ALLOC(d_sigma, sib_d_float_vertices);
    __CU_ALLOC(d_dependencies, sib_d_float_vertices);
    __CU_ALLOC(d_centrality, sib_d_float_vertices);
    __CU_ALLOC(d_queue, sib_d_queue);
    __CU_ALLOC(d_queue_size, sizeof(uint32_t));
    __CU_ALLOC(d_next_queue, sib_d_queue);
    __CU_ALLOC(d_next_queue_size, sizeof(uint32_t));
    __CU_ALLOC(d_in_queue, sib_d_in_queue);

    std::vector<float> h_distances(n_vertices,
                                   std::numeric_limits<float>::max());
    h_distances[start_node] = 0.0f;

    __CU_COPYHTD(d_offsets, offsets.data(), sib_d_offsets);
    __CU_COPYHTD(d_edges, edges.data(), sib_d_edges);
    __CU_COPYHTD(d_weights, weights.data(), sib_d_weights);
    __CU_COPYHTD(d_distances, h_distances.data(), sib_d_distances);
    __CU_COPYHTD(d_centrality, centrality.data(), sib_d_float_vertices);

    __CU_COPYHTD(d_queue, &start_node, sizeof(uint32_t));
    __CU_COPYHTD(d_queue_size, &one, sizeof(uint32_t));
    __CU_COPYHTD(d_next_queue_size, &zero, sizeof(uint32_t));

    __CU_CLEAR(d_in_queue, sib_d_in_queue);
    __CU_COPYHTD(&d_in_queue[start_node], &initial_in_queue_flag,
                 sizeof(uint32_t));

    metrics.begin_now("bc_fp32");

    while (queue_size != 0) {
        metrics.n_queue += queue_size;
        metrics.n_iterations++;

        __CU_MLP(queue_size);
        __sssp_kernel<<<grid_dim, block_dim>>>(
            d_offsets, d_edges, d_weights, d_distances, d_queue, d_queue_size,
            d_next_queue, d_next_queue_size, d_in_queue, n_vertices);

        CUDA_CHECK(cudaDeviceSynchronize(), "failed sssp phase");

        __CU_COPYDTH(&next_queue_size, d_next_queue_size, sizeof(uint32_t));
        __CU_COPYHTD(d_next_queue_size, &zero, sizeof(uint32_t));

        queue_size = next_queue_size;
        __CU_COPYHTD(d_queue_size, &queue_size, sizeof(uint32_t));
        std::swap(d_queue, d_next_queue);
    }

    __CU_COPYDTH(h_distances.data(), d_distances, sib_d_distances);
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
        __bc_weighted_forward_kernel_fp32<<<grid_dim, block_dim>>>(
            d_offsets, d_edges, d_weights, d_distances, d_sigma, d_queue,
            lvl_size);
        CUDA_CHECK(cudaDeviceSynchronize(), "failed weighted forward phase");
    }

    __CU_CLEAR(d_dependencies, sib_d_float_vertices);
    for (auto it = levels.rbegin(); it != levels.rend(); ++it) {
        uint32_t lvl_size = it->size();
        __CU_COPYHTD(d_queue, it->data(), sizeof(uint32_t) * lvl_size);

        __CU_MLP(lvl_size);
        __bc_weighted_backward_kernel_fp32<<<grid_dim, block_dim>>>(
            d_offsets, d_edges, d_weights, d_distances, d_sigma, d_dependencies,
            d_queue, lvl_size);
        CUDA_CHECK(cudaDeviceSynchronize(), "failed weighted backward phase");
    }

    __CU_MLP(n_vertices);
    __bc_accumulate_kernel<<<grid_dim, block_dim>>>(
        d_centrality, d_dependencies, n_vertices, start_node);
    CUDA_CHECK(cudaDeviceSynchronize(), "failed bc accumulation pass");

    metrics.end_now("bc_fp32");
    __CU_COPYDTH(centrality.data(), d_centrality, sib_d_float_vertices);

    cudaFree(d_offsets);
    cudaFree(d_edges);
    cudaFree(d_weights);
    cudaFree(d_distances);
    cudaFree(d_sigma);
    cudaFree(d_dependencies);
    cudaFree(d_centrality);
    cudaFree(d_queue);
    cudaFree(d_queue_size);
    cudaFree(d_next_queue);
    cudaFree(d_next_queue_size);
    cudaFree(d_in_queue);

    return metrics;
}