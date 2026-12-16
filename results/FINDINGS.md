# Findings: database sharding and top-k aggregation

Machine: MacBook Air M3 (4 performance + 4 efficiency cores, 16 GB), numpy 1.26 + OpenBLAS, Open MPI 5.0.7.
Exact search, squared L2, k = 15, float64, d = 256. Medians of 3 interleaved repetitions. Timing is done inside MPI and excludes start-up and file loading.
All MPI variants return exactly the same indices as our `cpu_matmul` (checked on every benchmark run and in `test_correctness.py`).

Two workloads:
- many_queries: n = 10 000 vectors, m = 20 000 queries
- big_db: n = 100 000 vectors, m = 2 000 queries

## 1. Which strategy wins depends on the shape of the workload

| p = 8 | query split | shard + gather | shard + tree | shard + reduce |
|---|---|---|---|---|
| many_queries, time / speedup | **0.87 s / 4.1×** | 1.00 s / 3.5× | 1.01 s / 3.5× | 1.05 s / 3.4× |
| big_db, time / speedup | 2.18 s / 1.8× | 1.55 s / 2.5× | **1.52 s / 2.6×** | **1.51 s / 2.6×** |

- **Many queries, small database → split the queries.** No merging is needed, and the small database stays in cache.
- **Big database → shard it.** With the query split, every process streams the whole 205 MB database from shared RAM, so 8 processes generate 8× the memory traffic and stall at 1.8×. With sharding, each process reads only 1/8 of the database, which is 1.43× faster at p = 8.
- Memory: the query split keeps a full copy of the database in every process (8 × 205 MB). Sharding keeps 26 MB per process (`figures/memory_per_rank.png`). A database larger than one node's RAM can only be searched by sharding.
- Peak memory (`figures/memory_peak.png`, `bench.py memory`, peak RSS of each process): the input data is only part of it. Most of the peak is the distance block (512 × n_local float64) and its temporaries. For big_db at p = 8: query split 463 MB per process (3.4 GB for all 8), sharding 237 MB per process (1.8 GB). At p = 1 the peak is 1.43 GB for 209 MB of input. About 43 MB of every process is the Python interpreter with NumPy and MPI.

## 2. The cost of top-k aggregation is m·k, not n

- The aggregation time does not depend on database size. It is proportional to the number of queries × k: the lists being merged hold m·k (distance, index) pairs per rank.
- many_queries at p = 8: aggregation takes ~0.1 s of 1.0 s (10%), so sharding loses to the query split on this workload.
- big_db at p = 8: 13–20 ms (≈1%), negligible.
- It grows linearly with k (p = 8, many_queries):

| k | gather | tree | reduce (custom MPI.Op) |
|---|---|---|---|
| 15 | 99 ms | 99 ms | 108 ms |
| 50 | 346 ms | 303 ms | 314 ms |
| 200 | 1409 ms | **1276 ms** | 1403 ms |

- At k = 200, aggregation (~1.3 s) takes **longer than the local search itself** (~0.9 s).
- The tree is the best of the three, but only by ~10%. On one node, a "message" is a memory copy, so the cost is the merge itself (`argpartition` over p·k candidates). The tree spreads the merges over ⌈log₂ p⌉ levels instead of doing them all at the root. On a real cluster, the root's network link would also become a bottleneck, and the gap would grow.
- `Reduce` with a user-defined operation is short to write, but MPI calls our Python callback for each pairwise merge, so it is no faster than the tree.

## 3. BLAS threads broke the first MPI measurements

`figures/oversubscription.png`: query split on many_queries.

| p | BLAS threads not limited | `OMP_NUM_THREADS=1` |
|---|---|---|
| 1 | 3.67 s | 3.66 s |
| 2 | 4.92 s | 1.86 s |
| 4 | 4.84 s | 1.10 s |
| 8 | 4.34 s | 0.87 s |

- Each MPI process starts its own pool of OpenBLAS threads, so 8 processes × 8 threads compete for 8 cores. The result is **slower than one process**: this is the flat curve from our first notebook (8.4 → 5.9 → 6.3 s).
- Open MPI also binds processes to cores by default (bind-to-core for p ≤ 2), which probably explains why p = 2 is the worst case. This was not measured separately.
- Limiting each process to 1 BLAS thread makes the scaling work: up to **5× faster at p = 8**.

## 4. Why MPI beats multithreaded BLAS within one machine

| many_queries | time |
|---|---|
| `cpu_matmul`, 1 thread | 3.64 s |
| `cpu_matmul`, all 8 BLAS threads | 2.31 s (only 1.6×) |
| MPI query split, 8 × 1 thread | **0.87 s (4.2×)** |

One block of 512 queries × 100 k vectors: matmul 1.05 s, `argpartition` 0.79 s, element-wise norm updates 0.06 s. BLAS threads only speed up the matmul. `argpartition` (≈40% of the work) and the element-wise operations stay single-threaded: Amdahl's serial part. MPI parallelises the whole pipeline, including the top-k selection.

## 5. Scaling limits on this machine

- Strong scaling (`figures/strong_*.png`): S(4) = 3.2 and S(8) = 4.1 for many_queries. From S(4), Amdahl gives a serial fraction f ≈ 0.08 and predicts S(8) ≈ 5.1. The measured value is lower because cores 5–8 are the slower efficiency cores, and the clock drops under all-core load on a fanless laptop.
- Weak scaling (`figures/weak.png`, 12 500 vectors per process, m = 2 000): sharding goes from 0.51 s to 1.38 s at p = 8 (efficiency 0.37). The query split goes from 0.45 s to 2.09 s (0.22). In weak scaling the query split loses even more, because the database every process must stream grows with p.
- Load balance: at p = 8 the local compute time of all ranks is within ±5% (`figures/imbalance_p8.png`), so the `N // p + 1` split is balanced and imbalance is not the bottleneck.
- Memory-bound: big_db scales worse than many_queries for all methods. The distance block (512 × n_local) does not fit in cache and is re-read from RAM by several passes, and all cores share one memory bus.

## 6. Full distance matrix vs query blocks

- `cpu_matmul` materialises the full m × n distance matrix. For the team's LARGE_M setting (50 000 × 10 000) that is 4 GB, plus 4 GB of `argpartition` indices. On a 16 GB laptop this went into swap: the first runs took 44 s instead of ~6 s.
- Processing queries in blocks of 512 keeps memory at block × n_local and gives the same speed (block-size sweep: 3.5–3.8 s for all sizes from 64 to 16 384, `figures/block_size.png`). So blocking is a fix for memory capacity, not a speed-up.

## Methodology notes

- The first full benchmark run was taken while the laptop was under background load. Identical runs at p = 1 varied from 5.4 to 9.5 s. It was discarded (`raw_run1_noisy.jsonl`) and repeated with interleaved repetitions (all p and methods in a round-robin order). The repeated run varies by ±3% at p = 1.
- T(1) for speedup is the median of all p = 1 runs of a workload: at p = 1 all methods run the same code, and aggregation takes < 10 ms.
