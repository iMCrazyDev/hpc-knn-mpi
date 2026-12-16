# Parallel exact k-NN search with MPI

HPPL final project: parallelizing the retrieval step of RAG with MPI.

Team: Arsen Andrian, Majd Ibrahim, Andrey Islentyev.

We search for the k nearest vectors (squared L2, exact) for every query and compare three ways to parallelize it with `mpi4py`: splitting the queries, sharding the database, and different ways to merge the per-shard top-k lists.

Results and plots: `results/FINDINGS.md` and `results/figures/`.

## Files

| file | what |
|---|---|
| `knn_core.py` | local top-k search, top-k merge, small helpers |
| `knn_mpi.py` | the MPI program: `--mode query` or `--mode shard`, `--agg gather / tree / reduce` |
| `single.py` | single-process baselines: our `cpu_matmul` and a blocked version |
| `test_correctness.py` | runs every MPI variant for p = 1, 2, 3, 4, 8 and compares with `cpu_matmul` |
| `bench.py` | the experiments, raw results go to `results/raw.jsonl` |
| `plots.py` | figures to `results/figures/`, tables to `results/summary.md` |

## How it works

Distances are computed with ‖q−x‖² = ‖q‖² + ‖x‖² − 2q·x, so most of the work is one matrix product. Queries are processed in blocks (512 by default) to keep the distance matrix small, then `argpartition` picks the top k.

**Query split.** Every process loads the full database and handles its share of the queries (`N // p`, the first `N % p` get one more). The root collects the answers with `Gatherv`. Simple, but every process keeps a full copy of the database.

**Database sharding.** Every process reads only its slice of the database (the `.npy` is memory-mapped) and runs all queries against it. Local index `j` becomes `offset + j`. Now each process has its own top-k for every query, and these lists have to be merged:

- `gather`: everyone sends their lists to the root, the root picks the best k out of p·k.
- `tree`: pairwise merging with `Send`/`Recv` in ⌈log₂ p⌉ rounds, merges in the same round run in parallel.
- `reduce`: `comm.Reduce` with our own `MPI.Op`. One record (k distances + k indices of one query) is a derived datatype `MPI.DOUBLE.Create_contiguous(2k)`, so MPI can't cut a record in half when it splits a large reduction into pieces.

## Running

```bash
pip install numpy mpi4py matplotlib
python test_correctness.py
python bench.py                      # everything, ~15-20 min
python bench.py strong --repeat 3    # a single experiment
python plots.py
```

Set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1` for MPI runs (`bench.py` does it). Otherwise every process starts its own BLAS thread pool, and 8 processes end up slower than one.

Times are measured inside the program: `Barrier`, `MPI.Wtime()`, the phase, `Barrier`. Process start-up and file loading are not included (loading is reported separately).
