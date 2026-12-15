import argparse
import json
import time

import numpy as np

from knn_core import local_topk, sort_topk


def cpu_matmul(database, requests, k, sorted=False):
    n, dim = database.shape
    assert requests.shape[1] == dim, "Vectors' ranks do not match"
    if not 1 <= k <= n:
        raise ValueError("k must be between 1 and the database size")
    db_norm2 = np.einsum("ij,ij->i", database, database)
    req_norm2 = np.einsum("ij,ij->i", requests, requests)
    dist2 = requests @ database.T
    dist2 *= -2
    dist2 += db_norm2[None, :]
    dist2 += req_norm2[:, None]
    np.maximum(dist2, 0.0, out=dist2)
    result = np.argpartition(dist2, k - 1, axis=1)[:, :k].copy()
    if sorted:
        selected_dist2 = np.take_along_axis(dist2, result, axis=1)
        order = np.argsort(selected_dist2, axis=1)
        result = np.take_along_axis(result, order, axis=1)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("database")
    p.add_argument("requests")
    p.add_argument("k", type=int)
    p.add_argument("--impl", choices=["team", "blocked"], default="team")
    p.add_argument("--block", type=int, default=512)
    p.add_argument("--out", default="")
    a = p.parse_args()

    t0 = time.perf_counter()
    database = np.load(a.database)
    requests = np.load(a.requests)
    t_load = time.perf_counter() - t0

    t1 = time.perf_counter()
    if a.impl == "team":
        idx = cpu_matmul(database, requests, a.k, True)
    else:
        d, i = local_topk(database, requests, a.k, a.block)
        _, idx = sort_topk(d, i)
    t_search = time.perf_counter() - t1

    if a.out:
        np.save(a.out, idx)
    print(json.dumps({"impl": a.impl, "block": a.block, "load": t_load, "search": t_search}))


if __name__ == "__main__":
    main()
