import sys
import os
import argparse
import numpy as np
import pathlib
import matplotlib.pyplot as plt
import math

from typing import Literal
from scipy.io import mmread
from numba import njit, prange

@njit(parallel=True, fastmath=True)
def compute_scales_and_quantise_uint8(
    indptr: np.ndarray, 
    data: np.ndarray, 
    n_vertices: int, 
    scales: np.ndarray, 
    temp_quantised: np.ndarray
):
    for i in prange(n_vertices):
        start = indptr[i]
        end = indptr[i + 1]
        
        if start == end:
            continue
        
        max_weight = 0.0
        for j in range(start, end):
            max_weight = max(max_weight, data[j])
            
        scales[i] = max_weight / 255.0
        inv_scale = 1.0 / (scales[i] + 1e-15)

        for j in range(start, end):
            quantised_value = int(round(data[j] * inv_scale))
            temp_quantised[j] = np.uint32(max(1, min(255, quantised_value)))

@njit(parallel=True, fastmath=True)
def compute_scales_and_quantise_uint8_logscale(
    indptr: np.ndarray, 
    data: np.ndarray, 
    n_vertices: int, 
    scales: np.ndarray, 
    temp_quantised: np.ndarray
):
    for i in prange(n_vertices):
        start = indptr[i]
        end = indptr[i + 1]
        
        if start == end:
            continue
        
        max_weight = 0.0
        for j in range(start, end):
            max_weight = max(max_weight, data[j])

        max_weight_logscale = math.log2(max_weight)    

        scales[i] = max_weight_logscale / 255.0
        inv_scale = 1.0 / (scales[i] + 1e-15)

        for j in range(start, end):
            data_logscale = math.log2(data[j])
            quantised_value = int(round(data_logscale * inv_scale))
            temp_quantised[j] = np.uint32(max(0, min(255, quantised_value)))

@njit(parallel=True, fastmath=True)
def compute_scales_and_quantise_uint8_percentile(
    indptr: np.ndarray, 
    data: np.ndarray, 
    n_vertices: int, 
    scales: np.ndarray, 
    temp_quantised: np.ndarray,
    percentile: float,
):
    for i in prange(n_vertices):
        start = indptr[i]
        end = indptr[i + 1]
        edge_count = end - start
        
        if edge_count == 0:
            continue
            
        local_weights = np.empty(edge_count, dtype=np.float32)
        for j in range(edge_count):
            local_weights[j] = data[start + j]
            
        local_weights.sort()
        
        p_idx = int(percentile * edge_count)
        if p_idx >= edge_count:
            p_idx = edge_count - 1
            
        p_max_weight = local_weights[p_idx]
        
        if p_max_weight < 1.0:
            p_max_weight = 1.0 
            
        scales[i] = p_max_weight / 255.0
        inv_scale = 1.0 / (scales[i] + 1e-15)

        for j in range(start, end):
            w = data[j]
            if w > p_max_weight:
                w = p_max_weight
                
            quantised_value = int(round(w * inv_scale))
            temp_quantised[j] = np.uint32(max(1, min(255, quantised_value)))

@njit(parallel=True, fastmath=True)
def pack_uint8_blocks(
    temp_quantised: np.ndarray, 
    packed_weights: np.ndarray, 
    n_edges: int
):
    n_blocks = packed_weights.shape[0]

    for b in prange(n_blocks):
        block_val = np.uint32(0)
        
        for k in range(4):
            edge_idx = b * 4 + k
            
            if edge_idx < n_edges:
                val = np.uint32(temp_quantised[edge_idx])
                block_val |= (val << (k * 8))
                
        packed_weights[b] = block_val

@njit(parallel=True, fastmath=True)
def compute_scales_and_quantise_uint4(
    indptr: np.ndarray, 
    data: np.ndarray, 
    n_vertices: int, 
    scales: np.ndarray, 
    temp_quantised: np.ndarray
):
    for i in prange(n_vertices):
        start = indptr[i]
        end = indptr[i + 1]
        
        if start == end:
            continue
        
        max_weight = 0.0
        for j in range(start, end):
            max_weight = max(max_weight, data[j])
            
        scales[i] = max_weight / 15.0
        inv_scale = 1.0 / (scales[i] + 1e-15)

        for j in range(start, end):
            quantised_value = int(round(data[j] * inv_scale))
            temp_quantised[j] = np.uint32(max(1, min(15, quantised_value)))

@njit(parallel=True, fastmath=True)
def compute_scales_and_quantise_uint4_logscale(
    indptr: np.ndarray, 
    data: np.ndarray, 
    n_vertices: int, 
    scales: np.ndarray, 
    temp_quantised: np.ndarray
):
    for i in prange(n_vertices):
        start = indptr[i]
        end = indptr[i + 1]
        
        if start == end:
            continue
        
        max_weight = 0.0
        for j in range(start, end):
            max_weight = max(max_weight, data[j])
            
        max_weight_logscale = math.log2(max_weight)
        scales[i] = max_weight_logscale / 15.0
        inv_scale = 1.0 / (scales[i] + 1e-15)

        for j in range(start, end):
            data_logscale = math.log2(data[j])
            quantised_value = int(round(data_logscale * inv_scale))
            temp_quantised[j] = np.uint32(max(0, min(15, quantised_value)))

@njit(parallel=True, fastmath=True)
def compute_scales_and_quantise_uint4_percentile(
    indptr: np.ndarray, 
    data: np.ndarray, 
    n_vertices: int, 
    scales: np.ndarray, 
    temp_quantised: np.ndarray,
    percentile: float,
):
    for i in prange(n_vertices):
        start = indptr[i]
        end = indptr[i + 1]
        edge_count = end - start
        
        if edge_count == 0:
            continue
            
        local_weights = np.empty(edge_count, dtype=np.float32)
        for j in range(edge_count):
            local_weights[j] = data[start + j]
            
        local_weights.sort()
        
        p_idx = int(percentile * edge_count)
        if p_idx >= edge_count:
            p_idx = edge_count - 1
            
        p_max_weight = local_weights[p_idx]
        
        if p_max_weight < 1.0:
            p_max_weight = 1.0 
            
        scales[i] = p_max_weight / 15.0
        inv_scale = 1.0 / (scales[i] + 1e-15)

        for j in range(start, end):
            w = data[j]
            if w > p_max_weight:
                w = p_max_weight
                
            quantised_value = int(round(w * inv_scale))
        
            temp_quantised[j] = np.uint32(max(1, min(15, quantised_value)))

@njit(parallel=True, fastmath=True)
def pack_uint4_blocks(
    temp_quantised: np.ndarray, 
    packed_weights: np.ndarray, 
    n_edges: int
):
    n_blocks = packed_weights.shape[0]

    for b in prange(n_blocks):
        block_val = np.uint32(0)
        
        for k in range(8):
            edge_idx = b * 8 + k
            
            if edge_idx < n_edges:
                val = np.uint32(temp_quantised[edge_idx])
                block_val |= (val << (k * 4))
                
        packed_weights[b] = block_val


def process_and_pack_graph(
    mtx_file_str: str, 
    output_dir_str: str,
    scales_uint4_file_str: str,
    scales_uint8_file_str: str,
    packed_weights_uint4_file_str: str,
    packed_weights_uint8_file_str: str,
    range_min: float,
    range_max: float,
    algorithm: Literal["symmetric", "logscale", "percentile_clipping"],
    percentile: float,
    plot_uint4: bool,
    plot_uint8: bool,
):
    mtx_file_path = pathlib.Path(mtx_file_str)
    output_dir_path = pathlib.Path(output_dir_str)

    if not mtx_file_path.exists():
        raise FileNotFoundError(f"mtx file {mtx_file_path} doesn't exist")
    if not output_dir_path.exists():
        os.makedirs(output_dir_path, exist_ok=True)
        print(f"creating output directory {output_dir_path}")

    try:
        print(f"loading mtx toppolgy from {mtx_file_path}")
        graph = mmread(mtx_file_path).tocsr()
    except Exception as e:
        print(f"reading graph failed, details: {e}")
        sys.exit(1)
             
    n_vertices = graph.shape[0]
    n_edges = graph.nnz

    n_packed_blocks_uint4 = int(np.ceil(n_edges / 8.0))
    n_packed_blocks_uint8 = int(np.ceil(n_edges / 4.0))
    
    print(f"graph loaded with vertices = {n_vertices} & edges = {n_edges}")

    print(f"injecting random fp32 weights in range[{range_min}, {range_max}]")
    graph.data = np.random.uniform(range_min, range_max, size=n_edges).astype(np.float32)
    
    # from scipy.io import mmwrite
    # gunrock_mtx_path = os.path.join(output_dir_path, mtx_file_path.name)

    # print(f"exporting random weighted graph for gunrock in mtx format: {gunrock_mtx_path}")

    # mmwrite(gunrock_mtx_path, graph)

    # print(f"exported random weights to {gunrock_mtx_path}")
    
    scales_uint4 = np.zeros(n_vertices, dtype=np.float32)
    packed_weights_uint4 = np.zeros(n_packed_blocks_uint4, dtype=np.uint32)
    scales_uint8 = np.zeros(n_vertices, dtype=np.float32)
    packed_weights_uint8 = np.zeros(n_packed_blocks_uint8, dtype=np.uint32)

    temp_quantised_uint8 = np.zeros(n_edges, dtype=np.uint8)
    temp_quantised_uint4 = np.zeros(n_edges, dtype=np.uint8)
    
    print("quantising weights to uint8")
    print(f"algorithm => {algorithm}")
    if algorithm == "symmetric":
        compute_scales_and_quantise_uint8(
            graph.indptr, 
            graph.data, 
            n_vertices, 
            scales_uint8, 
            temp_quantised_uint8,
        )
    elif algorithm == "logscale":
        compute_scales_and_quantise_uint8_logscale(
            graph.indptr, 
            graph.data, 
            n_vertices, 
            scales_uint8, 
            temp_quantised_uint8,
        )
    elif algorithm == "percentile_clipping":
        compute_scales_and_quantise_uint8_percentile(
            graph.indptr, 
            graph.data, 
            n_vertices, 
            scales_uint8, 
            temp_quantised_uint8,
            percentile,
        )

    print("quantising weights to uint4")
    print(f"algorithm => {algorithm}")
    if algorithm == "symmetric":
        compute_scales_and_quantise_uint4(
            graph.indptr, 
            graph.data, 
            n_vertices, 
            scales_uint4, 
            temp_quantised_uint4,
        )
    elif algorithm == "logscale":
        compute_scales_and_quantise_uint4_logscale(
            graph.indptr, 
            graph.data, 
            n_vertices, 
            scales_uint4, 
            temp_quantised_uint4,
        )
    elif algorithm == "percentile_clipping":
        compute_scales_and_quantise_uint4_percentile(
            graph.indptr, 
            graph.data, 
            n_vertices, 
            scales_uint4, 
            temp_quantised_uint4,
            percentile,
        )

    if plot_uint8:
        plt.figure()
        plt.hist(x=temp_quantised_uint8, bins=255)
        plt.xlabel("bins")
        plt.ylabel("weight")
        plt.yscale("log")
        plt.title("uint8 weights distribution (quantised)")
        plt.savefig(f"plots/uint8_{mtx_file_path.stem}_{algorithm}_weights_distribution.png", dpi=300)

    if plot_uint4:
        plt.figure()
        plt.hist(x=temp_quantised_uint4, bins=15)
        plt.xlabel("bins")
        plt.ylabel("weight")
        plt.yscale("log")
        plt.title("uint4 weights distribution (quantised)")
        plt.savefig(f"plots/uint4_{mtx_file_path.stem}_{algorithm}_weights_distribution.png", dpi=300)
        
    print("packing weights uint8")
    pack_uint8_blocks(
        temp_quantised_uint8, 
        packed_weights_uint8, 
        n_edges
    )

    print("packing weights uint4")
    pack_uint4_blocks(
        temp_quantised_uint4, 
        packed_weights_uint4, 
        n_edges
    )

    print("exporting to csr (.bin) files")
    offsets_out = os.path.join(output_dir_path, "offsets.bin")
    graph.indptr.astype(np.uint32).tofile(offsets_out)
    print(f"exported offsets to {offsets_out}")

    edges_out = os.path.join(output_dir_path, "edges.bin")
    graph.indices.astype(np.uint32).tofile(edges_out)
    print(f"exported edges to {edges_out}")

    weights_out = os.path.join(output_dir_path, "weights.bin")
    graph.data.astype(np.float32).tofile(weights_out)
    print(f"exported weights to {weights_out}")
    
    print("exporting quantised weights & scales")
    scales_uint8_out = os.path.join(output_dir_path, scales_uint8_file_str)
    packed_weights_uint8_out = os.path.join(output_dir_path, packed_weights_uint8_file_str)
    
    scales_uint4_out = os.path.join(output_dir_path, scales_uint4_file_str)
    packed_weights_uint4_out = os.path.join(output_dir_path, packed_weights_uint4_file_str)
    
    scales_uint8.tofile(scales_uint8_out)
    packed_weights_uint8.tofile(packed_weights_uint8_out)

    scales_uint4.tofile(scales_uint4_out)
    packed_weights_uint4.tofile(packed_weights_uint4_out)
    
    print("summary")
    print("-" * 40)
    print(f"Original FP32 Size : {graph.data.nbytes / (1024 * 1024):.4f} MB")
    print(f"Packed UINT8 Size  : {packed_weights_uint8.nbytes / (1024 * 1024):.4f} MB")
    print(f"Scales Size        : {scales_uint8.nbytes / (1024 * 1024):.4f} MB")
    print(f"Memory Reduction   : ~{graph.data.nbytes / (packed_weights_uint8.nbytes + scales_uint8.nbytes):.2f}x")
    print("-" * 40)
    print(f"Packed UINT4 Size  : {packed_weights_uint4.nbytes / (1024 * 1024):.4f} MB")
    print(f"Scales Size        : {scales_uint4.nbytes / (1024 * 1024):.4f} MB")
    print(f"Memory Reduction   : ~{graph.data.nbytes / (packed_weights_uint4.nbytes + scales_uint4.nbytes):.2f}x")
    print("-" * 40)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="injects random weights into given mtx graphs and exports it as uint4 and uint8"
    )
    parser.add_argument(
        "-m", 
        "--market", 
        required=True, 
        help="input .mtx file"
    )
    parser.add_argument(
        "-o", 
        "--outdir", 
        required=True, 
        help="directory to write the packed .bin files"
    )
    parser.add_argument(
        "--scales_uint4", 
        default="scales_uint4.bin", 
        help="filename for scales"
    )
    parser.add_argument(
        "--packed_weights_uint4", 
        default="packed_weights_uint4.bin", 
        help="filename for packed_weights"
    )
    parser.add_argument(
        "--scales_uint8", 
        default="scales_uint8.bin", 
        help="filename for scales"
    )
    parser.add_argument(
        "--packed_weights_uint8", 
        default="packed_weights_uint8.bin", 
        help="filename for packed_weights"
    )
    parser.add_argument(
        "--range_min", 
        default=1.0, 
        help="filename for packed_weights"
    )
    parser.add_argument(
        "--range_max", 
        default=1024.0, 
        help="filename for packed_weights"
    )
    parser.add_argument(
        "--algorithm",
        default="symmetric",
        help="algorithm to use from [symmetric, logscale, percentile_clipping]"
    )
    parser.add_argument(
        "--percentile_clip",
        default=0.70,
        help="percentile to clip at for algorithm = percentile_clipping"
    )
    parser.add_argument(
        "--plot_uint4",
        default=True,
        help="plot histogram for quantised weights (uint4)"
    )
    parser.add_argument(
        "--plot_uint8",
        default=True,
        help="plot histogram for quantised weights (uint8)"
    )
    
    args = parser.parse_args()
    process_and_pack_graph(
        args.market, args.outdir, 
        args.scales_uint4, 
        args.scales_uint8,
        args.packed_weights_uint4,
        args.packed_weights_uint8,
        args.range_min, args.range_max,
        args.algorithm, args.percentile_clip,
        args.plot_uint4, args.plot_uint8
    )