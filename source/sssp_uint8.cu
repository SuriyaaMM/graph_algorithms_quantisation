#include "sssp_kernels_uint8.cuh"
#include <bits/stdc++.h>
#include <cuda.h>

#define CUDA_CHECK(__ERR__, __MESSAGE__)                                       \
  err = __ERR__;                                                               \
  if (err != cudaSuccess) {                                                    \
    std::cout << __MESSAGE__ << "\n" << cudaGetLastError() << std::endl;       \
    std::exit(err);                                                            \
  }

void sssp(std::vector<uint32_t> &offsets, std::vector<uint32_t> &edges,
          std::vector<uint32_t> &packed_weights, std::vector<float> &scales,
          std::vector<float> &distances, uint32_t start_node,
          const uint32_t &n_vertices, const uint32_t &n_edges) {

  cudaError_t err;

  uint32_t *d_offsets, *d_edges, *d_queue, *d_queue_size, *d_next_queue,
      *d_next_queue_size, *d_in_queue, *d_packed_weights;
  float *d_scales, *d_distances;

  uint32_t queue_size = 1, next_queue_size = 0, avg_queue_size = 0;

  const size_t sib_d_offsets = sizeof(uint32_t) * (n_vertices + 1);
  const size_t sib_d_edges = sizeof(uint32_t) * n_edges;
  const size_t sib_d_packed = sizeof(uint32_t) * packed_weights.size();
  const size_t sib_d_scales = sizeof(float) * n_vertices;
  const size_t sib_d_distances = sizeof(float) * n_vertices;
  const size_t sib_d_queue = sizeof(uint32_t) * n_vertices;
  const size_t sib_d_in_queue = sizeof(uint32_t) * n_vertices;

  const uint32_t one = 1, zero = 0;

  CUDA_CHECK(cudaMalloc(&d_offsets, sib_d_offsets), "alloc offsets");
  CUDA_CHECK(cudaMalloc(&d_edges, sib_d_edges), "alloc edges");
  CUDA_CHECK(cudaMalloc(&d_packed_weights, sib_d_packed),
             "alloc packed weights");
  CUDA_CHECK(cudaMalloc(&d_scales, sib_d_scales), "alloc scales");
  CUDA_CHECK(cudaMalloc(&d_distances, sib_d_distances), "alloc d_distances");
  CUDA_CHECK(cudaMalloc(&d_queue, sib_d_queue), "alloc d_queue");
  CUDA_CHECK(cudaMalloc(&d_queue_size, sizeof(uint32_t)), "alloc d_queue_size");
  CUDA_CHECK(cudaMalloc(&d_next_queue, sib_d_queue), "alloc d_next_queue");
  CUDA_CHECK(cudaMalloc(&d_next_queue_size, sizeof(uint32_t)),
             "alloc d_next_queue_size");
  CUDA_CHECK(cudaMalloc(&d_in_queue, sib_d_in_queue), "alloc d_in_queue");

  CUDA_CHECK(cudaMemcpy(d_offsets, offsets.data(), sib_d_offsets,
                        cudaMemcpyHostToDevice),
             "copy offsets");
  CUDA_CHECK(
      cudaMemcpy(d_edges, edges.data(), sib_d_edges, cudaMemcpyHostToDevice),
      "copy edges");
  CUDA_CHECK(cudaMemcpy(d_packed_weights, packed_weights.data(), sib_d_packed,
                        cudaMemcpyHostToDevice),
             "copy packed weights");
  CUDA_CHECK(
      cudaMemcpy(d_scales, scales.data(), sib_d_scales, cudaMemcpyHostToDevice),
      "copy scales");
  CUDA_CHECK(cudaMemcpy(d_distances, distances.data(), sib_d_distances,
                        cudaMemcpyHostToDevice),
             "copy d_distances");
  CUDA_CHECK(cudaMemcpy(d_queue, &start_node, sizeof(uint32_t),
                        cudaMemcpyHostToDevice),
             "copy d_queue");
  CUDA_CHECK(
      cudaMemcpy(d_queue_size, &one, sizeof(uint32_t), cudaMemcpyHostToDevice),
      "copy d_queue_size");
  CUDA_CHECK(cudaMemset(d_in_queue, 0, sib_d_in_queue), "memset d_in_queue");
  CUDA_CHECK(cudaMemcpy(d_next_queue_size, &zero, sizeof(uint32_t),
                        cudaMemcpyHostToDevice),
             "copy next_queue_size");

  uint32_t initial_in_queue_flag = 1;
  CUDA_CHECK(cudaMemcpy(&d_in_queue[start_node], &initial_in_queue_flag,
                        sizeof(uint32_t), cudaMemcpyHostToDevice),
             "set flag");

  int32_t n_iters = 0;

  const auto timer_begin = std::chrono::high_resolution_clock::now();
  while (queue_size != 0) {
    dim3 block_dim(1024);
    dim3 grid_dim((queue_size + 1023) / 1024);
    avg_queue_size += queue_size;
    n_iters++;

    sssp_kernel_uint8_logscale<<<grid_dim, block_dim>>>(
        d_offsets, d_edges, d_packed_weights, d_scales, d_distances, d_queue,
        d_queue_size, d_next_queue, d_next_queue_size, d_in_queue, n_vertices);

    CUDA_CHECK(cudaDeviceSynchronize(), "failed sssp iteration");

    CUDA_CHECK(cudaMemcpy(&next_queue_size, d_next_queue_size, sizeof(uint32_t),
                          cudaMemcpyDeviceToHost),
               "copy next_q_size");
    CUDA_CHECK(cudaMemcpy(d_next_queue_size, &zero, sizeof(uint32_t),
                          cudaMemcpyHostToDevice),
               "zero next_q_size");
    queue_size = next_queue_size;
    CUDA_CHECK(cudaMemcpy(d_queue_size, &queue_size, sizeof(uint32_t),
                          cudaMemcpyHostToDevice),
               "update q_size");
    std::swap(d_queue, d_next_queue);
  }
  const auto timer_end = std::chrono::high_resolution_clock::now();

  std::cout << "elapsed time: "
            << std::chrono::duration<double, std::milli>(timer_end -
                                                         timer_begin)
                   .count()
            << "ms" << std::endl;
  std::cout << "avg queue size = " << (double)avg_queue_size / n_iters
            << std::endl;
  std::cout << "n_iters = " << n_iters << std::endl;
  CUDA_CHECK(cudaMemcpy(distances.data(), d_distances, sib_d_distances,
                        cudaMemcpyDeviceToHost),
             "copy distances");

  cudaFree(d_offsets);
  cudaFree(d_edges);
  cudaFree(d_packed_weights);
  cudaFree(d_scales);
  cudaFree(d_distances);
  cudaFree(d_queue);
  cudaFree(d_queue_size);
  cudaFree(d_next_queue);
  cudaFree(d_next_queue_size);
  cudaFree(d_in_queue);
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

template <typename T>
void save_binary(const std::string &filename, const std::vector<T> &vec) {
  std::ofstream file(filename, std::ios::binary | std::ios::trunc);
  if (!file) {
    std::cerr << "Failed to open " << filename << " for writing\n";
    exit(1);
  }

  file.write(reinterpret_cast<const char *>(vec.data()),
             vec.size() * sizeof(T));
  file.close();

  std::cout << "Successfully exported distances to " << filename << std::endl;
}

int main(int, char **) {
  std::vector<uint32_t> offsets;
  std::vector<uint32_t> edges;
  std::vector<uint32_t> packed_weights;
  std::vector<float> scales;

  load_binary("/home/suriyaa/dev/graphResearchProject/quantisation/datasets/"
              "soc-orkut_logscale/offsets.bin",
              offsets);
  load_binary("/home/suriyaa/dev/graphResearchProject/quantisation/datasets/"
              "soc-orkut_logscale/edges.bin",
              edges);
  load_binary("/home/suriyaa/dev/graphResearchProject/quantisation/datasets/"
              "soc-orkut_logscale/packed_weights_uint8.bin",
              packed_weights);
  load_binary("/home/suriyaa/dev/graphResearchProject/quantisation/datasets/"
              "soc-orkut_logscale/scales_uint8.bin",
              scales);

  uint32_t n_vertices = offsets.size() - 1;
  uint32_t n_edges = edges.size();
  uint32_t start_node = 0;

  std::vector<float> distances(n_vertices, std::numeric_limits<float>::max());
  distances[start_node] = 0.0f;

  sssp(offsets, edges, packed_weights, scales, distances, start_node,
       n_vertices, n_edges);

  std::cout << "distances = ";
  for (int32_t i = 0; i < 40; ++i) {
    std::cout << distances[i] << " ";
  }
  std::cout << std::endl;

  save_binary("/home/suriyaa/dev/graphResearchProject/quantisation/datasets/"
              "soc-orkut_logscale/calculated_distances_uint8.bin",
              distances);
  return 0;
}