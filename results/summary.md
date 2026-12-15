# Benchmark summary

Machine: macOS-26.4.1-arm64-arm-64bit, 8 cores, numpy 1.26.4

## Single-process baselines (median search time, s)

| config | team cpu_matmul, all threads | team cpu_matmul, 1 thread | blocked, 1 thread |
|---|---|---|---|
| many_queries | 2.31 | 3.64 | 3.48 |
| big_db | 2.20 | 3.58 | 3.52 |

## Strong scaling (median search time, 1 BLAS thread per process)

| config | method | p | time, s | speedup vs p=1 (pooled median) | speedup vs team cpu_matmul (all threads) |
|---|---|---|---|---|---|
| many_queries | query | 1 | 3.66 | 0.97 | 0.63 |
| many_queries | query | 2 | 1.86 | 1.90 | 1.24 |
| many_queries | query | 4 | 1.10 | 3.21 | 2.09 |
| many_queries | query | 8 | 0.87 | 4.09 | 2.67 |
| many_queries | shard/gather | 1 | 3.53 | 1.00 | 0.65 |
| many_queries | shard/gather | 2 | 1.96 | 1.81 | 1.18 |
| many_queries | shard/gather | 4 | 1.21 | 2.92 | 1.91 |
| many_queries | shard/gather | 8 | 1.00 | 3.52 | 2.30 |
| many_queries | shard/tree | 1 | 3.52 | 1.00 | 0.66 |
| many_queries | shard/tree | 2 | 2.02 | 1.75 | 1.14 |
| many_queries | shard/tree | 4 | 1.25 | 2.83 | 1.85 |
| many_queries | shard/tree | 8 | 1.01 | 3.51 | 2.30 |
| many_queries | shard/reduce | 1 | 3.52 | 1.01 | 0.66 |
| many_queries | shard/reduce | 2 | 1.97 | 1.80 | 1.18 |
| many_queries | shard/reduce | 4 | 1.24 | 2.85 | 1.86 |
| many_queries | shard/reduce | 8 | 1.05 | 3.38 | 2.21 |
| big_db | query | 1 | 3.78 | 1.04 | 0.58 |
| big_db | query | 2 | 2.87 | 1.38 | 0.77 |
| big_db | query | 4 | 2.32 | 1.70 | 0.95 |
| big_db | query | 8 | 2.18 | 1.81 | 1.01 |
| big_db | shard/gather | 1 | 3.88 | 1.02 | 0.57 |
| big_db | shard/gather | 2 | 2.83 | 1.39 | 0.78 |
| big_db | shard/gather | 4 | 2.04 | 1.93 | 1.08 |
| big_db | shard/gather | 8 | 1.55 | 2.54 | 1.42 |
| big_db | shard/tree | 1 | 4.01 | 0.98 | 0.55 |
| big_db | shard/tree | 2 | 2.77 | 1.42 | 0.79 |
| big_db | shard/tree | 4 | 2.02 | 1.95 | 1.09 |
| big_db | shard/tree | 8 | 1.52 | 2.60 | 1.45 |
| big_db | shard/reduce | 1 | 4.03 | 0.98 | 0.55 |
| big_db | shard/reduce | 2 | 2.76 | 1.43 | 0.80 |
| big_db | shard/reduce | 4 | 1.98 | 1.99 | 1.11 |
| big_db | shard/reduce | 8 | 1.51 | 2.61 | 1.45 |

## Aggregation time at p=8 vs k (many_queries, ms)

| k | gather | tree | reduce |
|---|---|---|---|
| 15 | 99 | 99 | 108 |
| 50 | 346 | 303 | 314 |
| 200 | 1409 | 1276 | 1403 |
