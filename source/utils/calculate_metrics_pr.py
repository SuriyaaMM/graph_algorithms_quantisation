import numpy as np
from scipy import stats
from numpy.linalg import norm

def evaluate_pagerank(fp32_path, quant_path, quant_name, top_k_list=[10, 100, 1000]):
    # Read the raw float32 binary files
    fp32_ranks = np.fromfile(fp32_path, dtype=np.float32)
    quant_ranks = np.fromfile(quant_path, dtype=np.float32)
    
    # 1. Cosine Similarity
    # How similar are the two probability vectors?
    dot_product = np.dot(fp32_ranks, quant_ranks)
    cosine_sim = dot_product / (norm(fp32_ranks) * norm(quant_ranks))
    
    # 2. Mean Absolute Error (Keep for parity, but expect tiny numbers)
    mae = np.mean(np.abs(fp32_ranks - quant_ranks))
    
    # 3. Spearman Rank Correlation (Requires scipy)
    # How well is the relative ordering preserved across the entire graph?
    spearman_corr, _ = stats.spearmanr(fp32_ranks, quant_ranks)
    
    print(f"--- {quant_name} vs FP32 PageRank ---")
    print(f"Cosine Similarity: {cosine_sim:.6f}")
    print(f"Spearman Corr:     {spearman_corr:.6f}")
    print(f"MAE:               {mae:.2e}")
    
    # 4. Top-K Overlap
    # Get the indices of the highest ranked nodes (descending order)
    fp32_top_indices = np.argsort(fp32_ranks)[::-1]
    quant_top_indices = np.argsort(quant_ranks)[::-1]
    
    print("Top-K Overlap:")
    for k in top_k_list:
        # Prevent out-of-bounds if graph is smaller than K
        actual_k = min(k, len(fp32_ranks)) 
        
        fp32_set = set(fp32_top_indices[:actual_k])
        quant_set = set(quant_top_indices[:actual_k])
        
        intersection = len(fp32_set.intersection(quant_set))
        overlap_pct = (intersection / actual_k) * 100
        
        print(f"  Top {actual_k:<5}: {overlap_pct:>6.2f}%")
    print("\n")

# --- Execution ---
FP32_RANKS_PATH = "/home/suriyaa/dev/graphResearchProject/quantisation/datasets/soc-orkut_symmetric/pr_ranks_fp32.bin"
UINT4_RANKS_PATH = "/home/suriyaa/dev/graphResearchProject/quantisation/datasets/soc-orkut_symmetric/pr_ranks_uint8.bin"
UINT8_RANKS_PATH = "/home/suriyaa/dev/graphResearchProject/quantisation/datasets/soc-orkut_symmetric/pr_ranks_uint4.bin"

evaluate_pagerank(FP32_RANKS_PATH, UINT8_RANKS_PATH, "UINT8")
evaluate_pagerank(FP32_RANKS_PATH, UINT4_RANKS_PATH, "UINT4")