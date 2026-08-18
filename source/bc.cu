#include "bc.cuh"
#include "bc_uint4.cuh"
#include "bc_uint8.cuh"
#include "sssp.cuh"
#include "sssp_uint4.cuh"
#include "sssp_uint8.cuh"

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
    uint32_t start_node = 0;

    std::vector<float> centrality(n_vertices, 0.0f);
    metrics_t metrics = bc_fp32<__sssp_kernel_u32_fp32>(
        offsets, edges, weights, centrality, start_node, n_vertices, n_edges);

    save_binary(args.file_distances, centrality);
    metrics.print();

    centrality.assign(n_vertices, 0.0f);

    metrics =
        bc_uint8<__sssp_kernel_uint8_u32_f32, __bc_forward_kernel_uint8_f32,
                 __bc_backward_kernel_uint8_f32>(
            offsets, edges, packed_weights_uint8, scales_uint8, centrality,
            start_node, n_vertices, n_edges);

    save_binary(args.file_distances_uint8, centrality);
    metrics.print();

    centrality.assign(n_vertices, 0.0f);

    metrics =
        bc_uint4<__sssp_kernel_uint4_u32_f32, __bc_forward_kernel_uint4_f32,
                 __bc_backward_kernel_uint4_f32>(
            offsets, edges, packed_weights_uint4, scales_uint4, centrality,
            start_node, n_vertices, n_edges);

    save_binary(args.file_distances_uint4, centrality);
    metrics.print();

    return 0;
}