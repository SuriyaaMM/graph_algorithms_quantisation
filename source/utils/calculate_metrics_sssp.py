import numpy as np

def evaluate_accuracy(fp32_path, quant_path, quant_name):
    # Read the raw float32 binary files
    fp32_dist = np.fromfile(fp32_path, dtype=np.float32)
    quant_dist = np.fromfile(quant_path, dtype=np.float32)
    
    # Graphs often have unreachable nodes (represented by a massive number)
    # We must mask them out so they don't corrupt our error math
    valid_mask = (fp32_dist < 1e10) & (quant_dist < 1e10)
    
    y_true = fp32_dist[valid_mask]
    y_pred = quant_dist[valid_mask]
    
    mae = np.mean(np.abs(y_true - y_pred))
    mse = np.mean((y_true - y_pred)**2)
    
    # Avoid division by zero by setting a tiny floor for true distances of 0 (the start node)
    safe_y_true = np.where(y_true == 0, 1e-9, y_true)
    mape = np.mean(np.abs((y_true - y_pred) / safe_y_true)) * 100
    
    print(f"--- {quant_name} vs FP32 ---")
    print(f"MAE:  {mae:.4f}")
    print(f"MSE:  {mse:.4f}")
    print(f"MAPE: {mape:.2f}%\n")


FP32_DISTANCES_PATH = "/home/suriyaa/dev/graphResearchProject/quantisation/datasets/asia_osm_percentile_clipping/sssp_distances_fp32.bin"
UINT4_DISTANCES_PATH = "/home/suriyaa/dev/graphResearchProject/quantisation/datasets/asia_osm_percentile_clipping/sssp_distances_uint4.bin"
UINT8_DISTANCES_PATH = "/home/suriyaa/dev/graphResearchProject/quantisation/datasets/asia_osm_percentile_clipping/sssp_distances_uint8.bin"

evaluate_accuracy(FP32_DISTANCES_PATH, UINT8_DISTANCES_PATH,"UINT8")
evaluate_accuracy(FP32_DISTANCES_PATH, UINT4_DISTANCES_PATH, "UINT4")