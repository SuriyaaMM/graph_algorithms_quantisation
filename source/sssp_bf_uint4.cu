#include "sssp_kernels_bf_uint4.cuh"
#include <bits/stdc++.h>
#include <cuda.h>

#define CUDA_CHECK(__ERR__, __MESSAGE__)                                       \
    err = __ERR__;                                                             \
    if (err != cudaSuccess) {                                                  \
        std::cout << __MESSAGE__ << "\n" << cudaGetLastError() << std::endl;   \
        std::exit(err);                                                        \
    }

void strict_bellman_ford(std::vector<uint32_t> &offsets,
                         std::vector<uint32_t> &edges,
                         std::vector<uint32_t> &packed_weights,
                         std::vector<float> &scales,
                         std::vector<float> &distances, uint32_t start_node,
                         const uint32_t &n_vertices, const uint32_t &n_edges) {

    cudaError_t err;

    uint32_t *d_offsets, *d_edges, *d_packed_weights;
    float *d_scales, *d_distances;

    const size_t sib_d_offsets = sizeof(uint32_t) * (n_vertices + 1);
    const size_t sib_d_edges = sizeof(uint32_t) * n_edges;
    const size_t sib_d_packed = sizeof(uint32_t) * packed_weights.size();
    const size_t sib_d_scales = sizeof(float) * n_vertices;
    const size_t sib_d_distances = sizeof(float) * n_vertices;

    // --- Allocations ---
    CUDA_CHECK(cudaMalloc(&d_offsets, sib_d_offsets), "alloc offsets");
    CUDA_CHECK(cudaMalloc(&d_edges, sib_d_edges), "alloc edges");
    CUDA_CHECK(cudaMalloc(&d_packed_weights, sib_d_packed), "alloc packed");
    CUDA_CHECK(cudaMalloc(&d_scales, sib_d_scales), "alloc scales");
    CUDA_CHECK(cudaMalloc(&d_distances, sib_d_distances), "alloc d_distances");

    // --- Memcpys ---
    CUDA_CHECK(cudaMemcpy(d_offsets, offsets.data(), sib_d_offsets,
                          cudaMemcpyHostToDevice),
               "copy offsets");
    CUDA_CHECK(
        cudaMemcpy(d_edges, edges.data(), sib_d_edges, cudaMemcpyHostToDevice),
        "copy edges");
    CUDA_CHECK(cudaMemcpy(d_packed_weights, packed_weights.data(), sib_d_packed,
                          cudaMemcpyHostToDevice),
               "copy packed");
    CUDA_CHECK(cudaMemcpy(d_scales, scales.data(), sib_d_scales,
                          cudaMemcpyHostToDevice),
               "copy scales");
    CUDA_CHECK(cudaMemcpy(d_distances, distances.data(), sib_d_distances,
                          cudaMemcpyHostToDevice),
               "copy d_distances");

    // --- Launch ---
    const auto timer_begin = std::chrono::high_resolution_clock::now();

    // Fixed block and grid dimensions for the entire graph
    dim3 block_dim(1024);
    dim3 grid_dim((n_vertices + 1023) / 1024);

    // Strict Bellman-Ford: Execute exactly V - 1 times
    int32_t n_iters = n_vertices - 1;

    for (int i = 0; i < n_iters; ++i) {
        // Call the simplified brute-force kernel
        bellman_ford_kernel_quantized<<<grid_dim, block_dim>>>(
            d_offsets, d_edges, d_packed_weights, d_scales, d_distances,
            n_vertices);

        CUDA_CHECK(cudaDeviceSynchronize(), "failed bellman-ford iteration");
    }
    const auto timer_end = std::chrono::high_resolution_clock::now();

    std::cout << "elapsed time: "
              << std::chrono::duration<double, std::milli>(timer_end -
                                                           timer_begin)
                     .count()
              << "ms" << std::endl;
    std::cout << "n_iters = " << n_iters << " (Fixed Sweep)" << std::endl;

    CUDA_CHECK(cudaMemcpy(distances.data(), d_distances, sib_d_distances,
                          cudaMemcpyDeviceToHost),
               "copy distances");

    cudaFree(d_offsets);
    cudaFree(d_edges);
    cudaFree(d_packed_weights);
    cudaFree(d_scales);
    cudaFree(d_distances);
}

template <typename T>
void load_binary(const std::string &filename, std::vector<T> &vec) {
    std::ifstream file(filename, std::ios::binary | std::ios::ate);
    if (!file) {
        std::cerr << "Failed to open " << filename << "\n";
        exit(1);
    }

    std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);

    size_t num_elements = size / sizeof(T);
    vec.resize(num_elements);

    if (!file.read(reinterpret_cast<char *>(vec.data()), size)) {
        std::cerr << "Failed to read " << filename << "\n";
        exit(1);
    }
}

int main(int, char **) {
    std::vector<uint32_t> offsets;
    std::vector<uint32_t> edges;
    std::vector<uint32_t> packed_weights;
    std::vector<float> scales;

    // Adjust paths if necessary
    load_binary("/home/suriyaa/dev/graphResearchProject/quantisation/datasets/"
                "soc-LiveJournal1/offsets.bin",
                offsets);
    load_binary("/home/suriyaa/dev/graphResearchProject/quantisation/datasets/"
                "soc-LiveJournal1/edges.bin",
                edges);
    load_binary("/home/suriyaa/dev/graphResearchProject/quantisation/datasets/"
                "soc-LiveJournal1/packed_weights.bin",
                packed_weights);
    load_binary("/home/suriyaa/dev/graphResearchProject/quantisation/datasets/"
                "soc-LiveJournal1/scales.bin",
                scales);

    uint32_t n_vertices = offsets.size() - 1;
    uint32_t n_edges = edges.size();
    uint32_t start_node = 0;

    std::vector<float> distances(n_vertices, std::numeric_limits<float>::max());
    distances[start_node] = 0.0f;

    strict_bellman_ford(offsets, edges, packed_weights, scales, distances,
                        start_node, n_vertices, n_edges);

    std::cout << "distances = ";
    for (int32_t i = 0; i < 40; ++i) {
        std::cout << distances[i] << " ";
    }
    std::cout << std::endl;

    return 0;
}