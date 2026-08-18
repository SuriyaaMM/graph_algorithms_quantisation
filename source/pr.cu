#pragma once
#include "utils.cuh"

__global__ void __pr_apply_damping(float *ranks, float *next_ranks,
                                   const float damping,
                                   const uint32_t n_vertices) {
  uint64_t u = blockIdx.x * blockDim.x + threadIdx.x;
  if (u < n_vertices) {

    const float base = (1.0f - damping) / static_cast<float>(n_vertices);
    ranks[u] = base + damping * next_ranks[u];

    next_ranks[u] = 0.0f;
  }
}

__global__ void __pr_kernel_f32(uint32_t *offsets, uint32_t *edges,
                                float *weights, float *ranks, float *next_ranks,
                                uint32_t n_vertices) {

  uint64_t u = blockIdx.x * blockDim.x + threadIdx.x;

  if (u < n_vertices) {
    const float rank_u = ranks[u];

    const uint32_t n_begin = offsets[u];
    const uint32_t n_end = offsets[u + 1];

    for (uint32_t i = n_begin; i < n_end; ++i) {
      const uint32_t v = edges[i];
      const float w = weights[i];

      atomicAdd(&next_ranks[v], rank_u * w);
    }
  }
}

__global__ void __pr_kernel_uint8_u32_f32(uint32_t *offsets, uint32_t *edges,
                                          uint32_t *packed_weights,
                                          float *scales, float *ranks,
                                          float *next_ranks,
                                          uint32_t n_vertices) {

  uint64_t u = blockIdx.x * blockDim.x + threadIdx.x;

  if (u < n_vertices) {
    const float rank_u = ranks[u];
    const float scale_u = scales[u];

    const uint32_t n_begin = offsets[u];
    const uint32_t n_end = offsets[u + 1];

    uint32_t current_block_idx = 0xFFFFFFFF;
    uint32_t packed_block = 0;

    for (uint32_t i = n_begin; i < n_end; ++i) {
      const uint32_t v = edges[i];
      const uint32_t block_idx = i / 4; // 4 uint8s per uint32

      if (block_idx != current_block_idx) {
        packed_block = __ldg(&packed_weights[block_idx]);
        current_block_idx = block_idx;
      }

      const uint32_t bit_offset = (i % 4) * 8;
      const uint32_t uint8_val = (packed_block >> bit_offset) & 0xFF;

      const float w = static_cast<float>(uint8_val) * scale_u;

      atomicAdd(&next_ranks[v], rank_u * w);
    }
  }
}

__global__ void __pr_kernel_uint4_u32_f32(uint32_t *offsets, uint32_t *edges,
                                          uint32_t *packed_weights,
                                          float *scales, float *ranks,
                                          float *next_ranks,
                                          uint32_t n_vertices) {

  uint64_t u = blockIdx.x * blockDim.x + threadIdx.x;

  if (u < n_vertices) {
    const float rank_u = ranks[u];
    const float scale_u = scales[u];

    const uint32_t n_begin = offsets[u];
    const uint32_t n_end = offsets[u + 1];

    uint32_t current_block_idx = 0xFFFFFFFF;
    uint32_t packed_block = 0;

    for (uint32_t i = n_begin; i < n_end; ++i) {
      const uint32_t v = edges[i];
      const uint32_t block_idx = i / 8;

      if (block_idx != current_block_idx) {
        packed_block = __ldg(&packed_weights[block_idx]);
        current_block_idx = block_idx;
      }

      const uint32_t bit_offset = (i % 8) * 4;
      const uint32_t uint4_val = (packed_block >> bit_offset) & 0xF;

      const float w = static_cast<float>(uint4_val) * scale_u;

      atomicAdd(&next_ranks[v], rank_u * w);
    }
  }
}

template <auto __kernel>
metrics_t
pagerank_quantized(std::vector<uint32_t> &offsets, std::vector<uint32_t> &edges,
                   std::vector<uint32_t> &packed_weights,
                   std::vector<float> &scales, std::vector<float> &ranks,
                   const uint32_t &n_vertices, const uint32_t &n_edges,
                   const uint32_t max_iter = 20, const float damping = 0.85f) {

  metrics_t metrics = {};
  cudaError_t err;

  uint32_t *d_offsets, *d_edges, *d_packed_weights;
  float *d_scales, *d_ranks, *d_next_ranks;

  __SSSP_CONSTANTS(uint32_t, float, n_vertices, n_edges);
  const size_t sib_d_packed = sizeof(uint32_t) * packed_weights.size();
  const size_t sib_d_scales = sizeof(float) * n_vertices;
  const size_t sib_d_ranks = sizeof(float) * n_vertices;

  __CU_ALLOC(d_offsets, sib_d_offsets);
  __CU_ALLOC(d_edges, sib_d_edges);
  __CU_ALLOC(d_ranks, sib_d_ranks);
  __CU_ALLOC(d_next_ranks, sib_d_ranks);
  __CU_ALLOC(d_packed_weights, sib_d_packed);
  __CU_ALLOC(d_scales, sib_d_scales);

  __CU_COPYHTD(d_offsets, offsets.data(), sib_d_offsets);
  __CU_COPYHTD(d_edges, edges.data(), sib_d_edges);
  __CU_COPYHTD(d_ranks, ranks.data(), sib_d_ranks);
  __CU_COPYHTD(d_scales, scales.data(), sib_d_scales);
  __CU_COPYHTD(d_packed_weights, packed_weights.data(), sib_d_packed);

  __CU_CLEAR(d_next_ranks, sib_d_ranks);
  uint32_t active_nodes = n_vertices;

  metrics.begin_now("pagerank_quantized");
  for (uint32_t iter = 0; iter < max_iter; ++iter) {
    metrics.n_queue += active_nodes;
    metrics.n_iterations++;

    __CU_MLP(active_nodes);
    __kernel<<<grid_dim, block_dim>>>(d_offsets, d_edges, d_packed_weights,
                                      d_scales, d_ranks, d_next_ranks,
                                      n_vertices);
    CUDA_CHECK(cudaDeviceSynchronize(), "failed pr push");

    __pr_apply_damping<<<grid_dim, block_dim>>>(d_ranks, d_next_ranks, damping,
                                                n_vertices);
    CUDA_CHECK(cudaDeviceSynchronize(), "failed pr damping");
  }
  metrics.end_now("pagerank_quantized");

  __CU_COPYDTH(ranks.data(), d_ranks, sib_d_ranks);

  cudaFree(d_offsets);
  cudaFree(d_edges);
  cudaFree(d_ranks);
  cudaFree(d_next_ranks);
  cudaFree(d_scales);
  cudaFree(d_packed_weights);

  return metrics;
}

metrics_t pagerank_f32(std::vector<uint32_t> &offsets,
                       std::vector<uint32_t> &edges,
                       std::vector<float> &weights, std::vector<float> &ranks,
                       const uint32_t &n_vertices, const uint32_t &n_edges,
                       const uint32_t max_iter = 20,
                       const float damping = 0.85f) {

  metrics_t metrics = {};
  cudaError_t err;

  uint32_t *d_offsets, *d_edges;
  float *d_weights, *d_ranks, *d_next_ranks;

  __SSSP_CONSTANTS(uint32_t, float, n_vertices, n_edges);
  const size_t sib_d_ranks = sizeof(float) * n_vertices;

  __CU_ALLOC(d_offsets, sib_d_offsets);
  __CU_ALLOC(d_edges, sib_d_edges);
  __CU_ALLOC(d_weights, sib_d_weights);
  __CU_ALLOC(d_ranks, sib_d_ranks);
  __CU_ALLOC(d_next_ranks, sib_d_ranks);

  __CU_COPYHTD(d_offsets, offsets.data(), sib_d_offsets);
  __CU_COPYHTD(d_edges, edges.data(), sib_d_edges);
  __CU_COPYHTD(d_weights, weights.data(), sib_d_weights);
  __CU_COPYHTD(d_ranks, ranks.data(), sib_d_ranks);

  __CU_CLEAR(d_next_ranks, sib_d_ranks);

  uint32_t active_nodes = n_vertices;

  metrics.begin_now("pagerank_f32");
  for (uint32_t iter = 0; iter < max_iter; ++iter) {
    metrics.n_queue += active_nodes;
    metrics.n_iterations++;

    __CU_MLP(active_nodes);

    __pr_kernel_f32<<<grid_dim, block_dim>>>(d_offsets, d_edges, d_weights,
                                             d_ranks, d_next_ranks, n_vertices);
    CUDA_CHECK(cudaDeviceSynchronize(), "failed pr push");

    __pr_apply_damping<<<grid_dim, block_dim>>>(d_ranks, d_next_ranks, damping,
                                                n_vertices);
    CUDA_CHECK(cudaDeviceSynchronize(), "failed pr damping");
  }
  metrics.end_now("pagerank_f32");

  __CU_COPYDTH(ranks.data(), d_ranks, sib_d_ranks);

  cudaFree(d_offsets);
  cudaFree(d_edges);
  cudaFree(d_weights);
  cudaFree(d_ranks);
  cudaFree(d_next_ranks);

  return metrics;
}

int main(int argc, char **argv) {
  std::vector<uint32_t> offsets, edges, packed_weights_uint4,
      packed_weights_uint8;
  std::vector<float> weights, scales_uint4, scales_uint8;

  arguments args(argc, argv);
  args.print();

  load_binary(args.file_offsets, offsets);
  load_binary(args.file_edges, edges);
  load_binary(args.file_weights, weights);
  load_binary(args.file_scales_uint4, scales_uint4);
  load_binary(args.file_scales_uint8, scales_uint8);
  load_binary(args.file_packed_weights_uint4, packed_weights_uint4);
  load_binary(args.file_packed_weights_uint8, packed_weights_uint8);

  uint32_t n_vertices = offsets.size() - 1;
  uint32_t n_edges = edges.size();

  std::vector<float> ranks(n_vertices, 1.0f / n_vertices);

  metrics_t metrics =
      pagerank_f32(offsets, edges, weights, ranks, n_vertices, n_edges);
  metrics.print();
  save_binary(args.file_distances, ranks);

  ranks.assign(n_vertices, 1.0f / n_vertices);

  metrics = pagerank_quantized<__pr_kernel_uint8_u32_f32>(
      offsets, edges, packed_weights_uint8, scales_uint8, ranks, n_vertices,
      n_edges);
  metrics.print();
  save_binary(args.file_distances_uint8, ranks);

  ranks.assign(n_vertices, 1.0f / n_vertices);

  metrics = pagerank_quantized<__pr_kernel_uint4_u32_f32>(
      offsets, edges, packed_weights_uint4, scales_uint4, ranks, n_vertices,
      n_edges);
  metrics.print();
  save_binary(args.file_distances_uint4, ranks);
}