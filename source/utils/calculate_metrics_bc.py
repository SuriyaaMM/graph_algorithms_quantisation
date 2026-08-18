import numpy as np
from scipy.stats import spearmanr

def evaluate_centrality(fp32_path, quant_path, quant_name, top_k_list=[10, 100, 1000]):
    # Read the raw float32 binary files
    fp32_cent = np.fromfile(fp32_path, dtype=np.float32)
    quant_cent = np.fromfile(quant_path, dtype=np.float32)
    
    # 1. Cosine Similarity
    # Measures the angle between the two centrality vectors. 
    # 1.0 means the distributions are geometrically identical.
    dot_product = np.dot(fp32_cent, quant_cent)
    norm_fp32 = np.linalg.norm(fp32_cent)
    norm_quant = np.linalg.norm(quant_cent)
    cosine_sim = dot_product / (norm_fp32 * norm_quant) if (norm_fp32 * norm_quant) > 0 else 0.0

    # 2. Top-K Intersection (The Practical Metric)
    # How many of the absolute most important nodes survived quantization?
    # argsort sorts ascending, so we take the last K elements for the highest scores.
    print(f"--- {quant_name} vs FP32 Centrality ---")
    print(f"Cosine Similarity: {cosine_sim:.6f}")
    
    for k in top_k_list:
        if k > len(fp32_cent):
            continue
            
        fp32_top_k = set(np.argsort(fp32_cent)[-k:])
        quant_top_k = set(np.argsort(quant_cent)[-k:])
        
        intersection = len(fp32_top_k.intersection(quant_top_k))
        accuracy = (intersection / k) * 100
        print(f"Top-{k} Overlap:    {intersection}/{k} ({accuracy:.1f}%)")

    # 3. Spearman Rank Correlation
    # Measures how well the relative ordering of ALL nodes is preserved.
    # We add a small noise to break ties among the millions of 0.0 scores, 
    # which otherwise heavily skew the spearman calculation in sparse graphs.
    valid_mask = (fp32_cent > 0) | (quant_cent > 0)
    if np.sum(valid_mask) > 1:
        # Only compare nodes that were actually reached/used in at least one graph
        corr, _ = spearmanr(fp32_cent[valid_mask], quant_cent[valid_mask])
        print(f"Rank Correlation:  {corr:.4f} (on {np.sum(valid_mask)} non-zero nodes)")
    else:
        print("Rank Correlation:  N/A (Not enough non-zero nodes)")

    # 4. Standard Error (for sanity check)
    mae = np.mean(np.abs(fp32_cent - quant_cent))
    print(f"Absolute MAE:      {mae:.4f}\n")


# Define your paths (Ensure these point to the new centrality binaries)
FP32_CENTRALITY_PATH = "/home/suriyaa/dev/graphResearchProject/quantisation/datasets/asia_osm_percentile_clipping/bc_distances_fp32.bin"
UINT4_CENTRALITY_PATH = "/home/suriyaa/dev/graphResearchProject/quantisation/datasets/asia_osm_percentile_clipping/bc_distances_uint8.bin"
UINT8_CENTRALITY_PATH = "/home/suriyaa/dev/graphResearchProject/quantisation/datasets/asia_osm_percentile_clipping/bc_distances_uint4.bin"

evaluate_centrality(FP32_CENTRALITY_PATH, UINT8_CENTRALITY_PATH, "UINT8")
evaluate_centrality(FP32_CENTRALITY_PATH, UINT4_CENTRALITY_PATH, "UINT4")