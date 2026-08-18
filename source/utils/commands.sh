# compile 
nvcc -O3 -arch=sm_86 pr.cu -o pr

# run 
./pr --input_dir datasets/soc-orkut_symmetric/ \
--output_distance_file_fp32 pr_ranks_fp32.bin \
--output_distance_file_uint4 pr_ranks_uint4.bin \
--output_distance_file_uint8 pr_ranks_uint8.bin

# pack
python pack.py \
    -m ../gunrock/datasets/road_usa/road_usa.mtx \
    -o ./datasets/road_usa_percentile_clipping \
    --algorithm percentile_clipping

# compute metrics
python calculate_metrics.py