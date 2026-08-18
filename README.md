# Graph Quantization

This repository provides a toolset for quantizing graph edge weights (from FP32 to UINT8 and UINT4) and executing parallelized graph algorithms like Single-Source Shortest Path (SSSP), PageRank (PR), and Betweenness Centrality (BC) on NVIDIA GPUs.

The pipeline reduces the memory footprint of large graphs by packing weights and scales, calculating shortest paths directly on the compressed representations.

## Features

* **Graph Preprocessing (`pack.py`)**: Injects FP32 weights into standard `.mtx` topology files, quantizes them, and packs the results into contiguous memory blocks.
* **Multiple Quantization Algorithms**: Supports `symmetric`, `logscale`, and `percentile_clipping` quantization strategies.
* **High-Performance CUDA Kernels**: Highly parallelized traversal kernels that unpack and scale weights on the fly during algorithm execution.

## Prerequisites

* NVIDIA GPU
* CUDA Toolkit
* Python 3.12+

---

## Quickstart Guide

### 1. Pack and Quantize the Graph

Use the Python script to read a Matrix Market (`.mtx`) file, generate the quantized weights, and export the binary CSR format to a target directory.

```bash
python pack.py \
    -m ../gunrock/datasets/road_usa/road_usa.mtx \
    -o ./datasets/road_usa_percentile_clipping \
    --algorithm percentile_clipping

```

### 2. Compile the CUDA Code

Compile the desired graph algorithm

```bash
nvcc -O3 -arch=sm_86 pr.cu -o pr

```

### 3. Run the Executable

Run the compiled binary

```bash
./pr --input_dir datasets/soc-orkut_symmetric/ \
--output_distance_file_fp32 pr_ranks_fp32.bin \
--output_distance_file_uint4 pr_ranks_uint4.bin \
--output_distance_file_uint8 pr_ranks_uint8.bin

```

### 4. Evaluate Metrics

Compare the results of the quantized executions against the standard FP32 baseline to measure precision loss and performance gains.

```bash
python calculate_metrics.py

```