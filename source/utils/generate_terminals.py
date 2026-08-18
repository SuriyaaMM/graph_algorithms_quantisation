import argparse
import pathlib
import sys
import numpy as np
from scipy.io import mmread

def generate_terminals_from_mtx(
    mtx_filepath: str, 
    num_terminals: int, 
    output_filepath: str
):
    mtx_path = pathlib.Path(mtx_filepath)
    output_path = pathlib.Path(output_filepath)
    
    if not mtx_path.exists():
        print(f"error: .mtx file {mtx_path} does not exist.")
        sys.exit(1)

    print(f"loading mtx file from {mtx_path}")
    graph = mmread(mtx_path)
    n_vertices = graph.shape[0]

    if num_terminals > n_vertices:
        print(f"requested terminals ({num_terminals}) exceeds total vertices ({n_vertices}). Capping to {n_vertices}.")
        sys.exit(-1)

    print(f"detected {n_vertices} vertices. generating {num_terminals} unique random terminals...")
    
    terminals = np.random.choice(n_vertices, size=num_terminals, replace=False).astype(np.uint32)

    terminals.tofile(output_path)
    print(f"saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="read .mtx file to get vertex count and generate random terminal nodes"
    )
    parser.add_argument(
        "--mtx", 
        type=str, 
        required=True, 
        help="path to the input .mtx graph file"
    )
    parser.add_argument(
        "--terminals", 
        type=int, 
        required=True, 
        help="number of random terminal nodes to pick"
    )
    parser.add_argument(
        "--out", 
        type=str, 
        default="terminals.bin", 
        help="output binary file path"
    )
    
    args = parser.parse_args()

    generate_terminals_from_mtx(
        mtx_filepath=args.mtx,
        num_terminals=args.terminals,
        output_filepath=args.out
    )