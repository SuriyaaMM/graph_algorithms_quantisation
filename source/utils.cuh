#pragma once
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cuda.h>
#include <device_atomic_functions.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#define CUDA_CHECK(__ERR__, __MESSAGE__)                                       \
  err = __ERR__;                                                               \
  if (err != cudaSuccess) {                                                    \
    std::cout << __MESSAGE__ << "\n" << cudaGetLastError() << std::endl;       \
    std::exit(err);                                                            \
  }

// cudaMalloc
#define __CU_ALLOC(__DEVICE_POINTER__, __SIZE__)                               \
  CUDA_CHECK(cudaMalloc(&__DEVICE_POINTER__, __SIZE__),                        \
             "failed alloc " #__DEVICE_POINTER__);

// cudaMemcpy Device->Host
#define __CU_COPYDTH(__DST__, __SRC__, __SIZE__)                               \
  CUDA_CHECK(cudaMemcpy(__DST__, __SRC__, __SIZE__, cudaMemcpyDeviceToHost),   \
             "failed memcpy from " #__DST__ " to " #__SRC__);

// cudaMemcpy Host->Device
#define __CU_COPYHTD(__DST__, __SRC__, __SIZE__)                               \
  CUDA_CHECK(cudaMemcpy(__DST__, __SRC__, __SIZE__, cudaMemcpyHostToDevice),   \
             "failed memcpy from " #__DST__ " to " #__SRC__);

// cudaMemset value=0
#define __CU_CLEAR(__DEVICE_POINTER__, __SIZE__)                               \
  CUDA_CHECK(cudaMemset(__DEVICE_POINTER__, 0, __SIZE__),                      \
             "failed to clear " #__DEVICE_POINTER__);

// set this to configure __CU_MLP
#define __CU_BLOCK_SIZE 1024

// makes launch parameters
// variable_names -> grid_dim & block_dim
#define __CU_MLP(__N__)                                                        \
  dim3 block_dim(__CU_BLOCK_SIZE);                                             \
  dim3 grid_dim((__N__ + (__CU_BLOCK_SIZE - 1)) / __CU_BLOCK_SIZE)

// helper to bring constants into scope for SSSP
#define __SSSP_CONSTANTS(__T__, __T_WEIGHTS__, __N_VERTICES__, __N_EDGES__)    \
  const size_t sib_d_offsets = sizeof(__T__) * (__N_VERTICES__ + 1);           \
  const size_t sib_d_edges = sizeof(__T__) * __N_EDGES__;                      \
  const size_t sib_d_weights = sizeof(__T_WEIGHTS__) * __N_EDGES__;            \
  const size_t sib_d_distances = sizeof(__T_WEIGHTS__) * __N_VERTICES__;       \
  const size_t sib_d_queue = sizeof(__T__) * __N_VERTICES__;                   \
  const size_t sib_d_in_queue = sizeof(__T__) * __N_VERTICES__;                \
  uint32_t queue_size = 1, next_queue_size = 0;                                \
  const uint32_t one = 1, zero = 0, initial_in_queue_flag = 1;

#define __BC_BASE_EPS (float)1e-5
#define __BC_REL_EPS (float)2e-6
#define __BC_EPSILON(__DIST__) fmaxf(__BC_BASE_EPS, (__DIST__) * __BC_REL_EPS)

// #define __BC_EPSILON(__DIST__)(__DIST__ * 0.01f)

// atomic min function for floating points
__device__ __forceinline__ float __atomic_min_float(float *address, float val) {
  int *address_as_i = (int *)address;
  int old = *address_as_i, assumed;

  do {
    assumed = old;
    if (__int_as_float(assumed) <= val) {
      break;
    }
    old = atomicCAS(address_as_i, assumed, __float_as_int(val));
  } while (assumed != old);

  return __int_as_float(old);
}

struct Edge {
  uint32_t u, v;
  float weight;
  bool operator<(const Edge &other) const { return weight < other.weight; }
};

struct DSU {
  std::vector<uint32_t> parent;
  DSU(uint32_t n) {
    parent.resize(n);
    for (uint32_t i = 0; i < n; ++i)
      parent[i] = i;
  }
  uint32_t find(uint32_t i) {
    if (parent[i] == i)
      return i;
    return parent[i] = find(parent[i]);
  }
  bool unite(uint32_t i, uint32_t j) {
    uint32_t root_i = find(i);
    uint32_t root_j = find(j);
    if (root_i != root_j) {
      parent[root_i] = root_j;
      return true;
    }
    return false;
  }
};

// arguments structure
struct arguments {
  std::filesystem::path file_offsets;
  std::filesystem::path file_edges;
  std::filesystem::path file_weights;
  std::filesystem::path file_scales_uint4;
  std::filesystem::path file_scales_uint8;
  std::filesystem::path file_packed_weights_uint4;
  std::filesystem::path file_packed_weights_uint8;
  std::filesystem::path file_distances;
  std::filesystem::path file_distances_uint4;
  std::filesystem::path file_distances_uint8;
  std::filesystem::path file_terminals;
  std::filesystem::path file_root_dir;

  uint32_t n_runs;
  uint32_t start_node;

  arguments(int argc, char **argv)
      : file_offsets(), file_edges(), file_weights(), file_scales_uint4(),
        file_scales_uint8(), file_packed_weights_uint4(),
        file_packed_weights_uint8(), file_distances(), file_root_dir(),
        n_runs(5), start_node(0) {
    for (int32_t i = 1; i < argc; ++i) {
      // --input_dir
      if (std::string_view(argv[i]) == "--input_dir") {
        std::string temp = "";
        if (i + 1 < argc) {
          temp = std::string(argv[i + 1]);
        } else {
          std::cerr << "--input_dir is empty" << std::endl;
          std::exit(-1);
        }

        file_root_dir = std::filesystem::path(temp);
        if (!std::filesystem::is_directory(file_root_dir)) {
          std::cerr << file_root_dir.string() << " is not a dir" << std::endl;
          std::exit(-1);
        }
        if (!std::filesystem::exists(file_root_dir)) {
          std::cerr << file_root_dir.string() << " doesn't exist" << std::endl;
          std::exit(-1);
        }
      }
      // --n_runs
      else if (std::string_view(argv[i]) == "--n_runs") {
        if (i + 1 < argc) {
          n_runs = std::stoi(argv[i + 1]);
        }
      }
      // --start_node
      else if (std::string_view(argv[i]) == "--start_node") {
        if (i + 1 < argc) {
          start_node = std::stoi(argv[i + 1]);
        }
      }
      // --output_distance_file_fp32
      else if (std::string_view(argv[i]) == "--output_distance_file_fp32") {
        std::string temp = "";
        if (i + 1 < argc) {
          temp = std::string(argv[i + 1]);
        } else {
          std::cerr << "--output_distance_file_fp32 was empty" << std::endl;
          std::exit(-1);
        }

        file_distances = file_root_dir / temp;
      }
      // --output_distance_file_uint4
      else if (std::string_view(argv[i]) == "--output_distance_file_uint4") {
        std::string temp = "";
        if (i + 1 < argc) {
          temp = std::string(argv[i + 1]);
        } else {
          std::cerr << "--output_distance_file_uint4 was empty" << std::endl;
          std::exit(-1);
        }

        file_distances_uint4 = file_root_dir / temp;
      }
      // --output_distance_file_uint8
      else if (std::string_view(argv[i]) == "--output_distance_file_uint8") {
        std::string temp = "";
        if (i + 1 < argc) {
          temp = std::string(argv[i + 1]);
        } else {
          std::cerr << "--output_distance_file_uint8 was empty" << std::endl;
          std::exit(-1);
        }

        file_distances_uint8 = file_root_dir / temp;
      }
    }

    if (!std::filesystem::is_directory(file_root_dir)) {
      std::cerr << file_root_dir
                << " is not a valid directory. --input_dir is a required "
                   "argument"
                << std::endl;
      std::exit(-1);
    }

    file_offsets = file_root_dir / "offsets.bin";
    file_edges = file_root_dir / "edges.bin";
    file_weights = file_root_dir / "weights.bin";
    file_scales_uint4 = file_root_dir / "scales_uint4.bin";
    file_scales_uint8 = file_root_dir / "scales_uint8.bin";
    file_packed_weights_uint4 = file_root_dir / "packed_weights_uint4.bin";
    file_packed_weights_uint8 = file_root_dir / "packed_weights_uint8.bin";
    file_terminals = file_root_dir / "terminals.bin";
  }

  inline void print() {

    constexpr const uint32_t width = 22;

    auto row = [&](const char *name, const auto &value) {
      std::cout << std::left << std::setw(width) << name << " : " << value
                << '\n';
    };

    std::cout << "\n----------- arguments -----------\n";
    row("offsets file", file_offsets);
    row("edges file", file_edges);
    row("weights file", file_weights);
    row("scales file (uint4)", file_scales_uint4);
    row("scales file (uint8)", file_scales_uint8);
    row("packed weights file (uint4)", file_packed_weights_uint4);
    row("packed weights file (uint8)", file_packed_weights_uint8);
    row("distances file", file_distances);
    row("distances file (uint4)", file_distances_uint4);
    row("distances file (uint8)", file_distances_uint8);
    row("n_runs", n_runs);
    row("start_node", start_node);
  }
};

struct metrics_t {
  std::unordered_map<std::string,
                     std::chrono::high_resolution_clock::time_point>
      __starts;
  std::unordered_map<std::string,
                     std::chrono::high_resolution_clock::time_point>
      __ends;

  uint64_t n_iterations;
  uint64_t n_queue;

  metrics_t() : n_iterations(0), n_queue(0), __starts(), __ends() {}

  void begin_now(std::string __name) {
    if (__starts.count(__name)) {
      std::cerr << __name << " already exists in the timer" << std::endl;
    } else {
      __starts[__name] = std::chrono::high_resolution_clock::now();
    }
  }
  void end_now(std::string __name) {
    if (__starts.count(__name) == 0) {
      std::cerr << __name << " was never started to measure" << std::endl;
    } else {
      __ends[__name] = std::chrono::high_resolution_clock::now();
    }
  }

  void print() const {
    constexpr uint32_t width = 24;

    auto row = [&](const std::string &name, const auto &value) {
      std::cout << std::left << std::setw(width) << name << " : " << value
                << '\n';
    };

    std::cout << "\n----------- metrics -----------\n";

    row("n_iterations", n_iterations);
    row("n_queue", n_queue);

    std::cout << "\n----------- timers ------------\n";

    for (const auto &[name, start] : __starts) {
      auto it = __ends.find(name);

      if (it == __ends.end()) {
        row(name, "<running>");
        continue;
      }

      double duration =
          std::chrono::duration<double, std::milli>(it->second - start).count();

      row(name + " (ms)", duration);
    }
  }
};

// loads .bin file packped using pack.py into the vector
template <typename T>
void load_binary(const std::filesystem::path &filename, std::vector<T> &vec) {
  std::ifstream file(filename, std::ios::binary | std::ios::ate);

  if (!file) {
    std::cerr << "failed to open " << filename << "\n";
    exit(1);
  }

  std::streamsize size = file.tellg();
  file.seekg(0, std::ios::beg);

  size_t n_elements = size / sizeof(T);
  vec.resize(n_elements);

  if (!file.read(reinterpret_cast<char *>(vec.data()), size)) {
    std::cerr << "failed to read " << filename << "\n";
    std::exit(1);
  }

  std::cout << "loaded binary from " << filename << std::endl;
}

// saves into .bin file packped the corresponding vector
template <typename T>
void save_binary(const std::filesystem::path &filename,
                 const std::vector<T> &vec) {
  std::ofstream file(filename, std::ios::binary | std::ios::trunc);
  if (!file) {
    std::cerr << "failed to open " << filename << " for writing\n";
    std::exit(1);
  }

  file.write(reinterpret_cast<const char *>(vec.data()),
             vec.size() * sizeof(T));
  file.close();

  std::cout << "saved binary to " << filename << std::endl;
}