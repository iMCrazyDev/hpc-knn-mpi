# Parallel exact k-NN retrieval with MPI

Exact top-k nearest-neighbour search (squared L2) over a vector database, the retrieval step of RAG, parallelised with MPI (`mpi4py`).

## Files

| file | what |
|---|---|
| `knn_core.py` | local top-k search (matmul identity, processed in query blocks), top-k merge, helpers |
| `knn_mpi.py` | MPI search: `--mode query` (split queries, every rank holds the full database) or `--mode shard` (split database, every rank gets all queries) with `--agg gather / tree / reduce` |
| `single.py` | single-process baselines: the team `cpu_matmul` and the blocked version |
| `test_correctness.py` | checks every MPI variant for p = 1, 2, 3, 4, 8 against `cpu_matmul` |
| `bench.py` | all experiments, raw results appended to `results/raw.jsonl` |
| `plots.py` | figures to `results/figures/`, tables to `results/summary.md` |

## Methods

**Query parallelisation.** Queries are split evenly across ranks (`N // p`, plus one for the first `N % p`). Each rank loads the whole database, computes the top-k for its queries, and the root collects the rows with `Gatherv`. No top-k merging is needed, but every rank keeps a full copy of the database.

**Database sharding.** Each rank reads only its slice of the database (memory-mapped `.npy`, so only those rows are read from disk) and searches all queries. A local index `j` becomes the global index `offset + j`. Each rank ends up with a local top-k per query, and these lists must then be merged across ranks:

- `gather`: the root receives all p local lists (`Gather`) and selects the k best of the p·k candidates in one `argpartition`. The root receives (p−1)·m·k pairs and does all the merging.
- `tree`: binary-tree reduction with `Send`/`Recv`. At step s, rank r with `r % 2s == s` sends its current top-k to rank `r − s`, which merges the two lists. There are ⌈log₂ p⌉ steps, and the merges at the same step run in parallel.
- `reduce`: `comm.Reduce` with a user-defined operation `MPI.Op.Create(merge)`. The send buffer is described by a derived datatype `MPI.DOUBLE.Create_contiguous(2k)` (one record = k distances + k indices of one query), so that MPI never splits a query's list when it pipelines a large reduction. MPI chooses the reduction algorithm itself.

The local search computes ‖q−x‖² = ‖q‖² + ‖x‖² − 2q·x in blocks of `--block` queries (default 512), so the distance matrix never exceeds `block × n_local` and stays small.

## Running

```bash
pip install numpy mpi4py matplotlib
python test_correctness.py
python bench.py                      # all experiments, ~15-20 min
python bench.py strong --repeat 3    # one experiment
python plots.py
```

MPI runs use `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1`. Without these, every MPI process starts its own BLAS thread pool, and the cores are oversubscribed (see `oversub`).

Timing is done inside the MPI program: `Barrier` → `MPI.Wtime()` → phase → `Barrier`. It excludes process start-up and file loading (load time is reported separately), and a phase lasts as long as its slowest rank.
