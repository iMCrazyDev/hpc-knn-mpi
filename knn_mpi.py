import argparse
import json
import resource
import sys

import numpy as np
from mpi4py import MPI

from knn_core import local_topk, merge_topk, pack, sort_topk, split_range, unpack


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("database")
    p.add_argument("requests")
    p.add_argument("k", type=int)
    p.add_argument("--mode", choices=["query", "shard"], default="shard")
    p.add_argument("--agg", choices=["gather", "tree", "reduce"], default="tree")
    p.add_argument("--block", type=int, default=512)
    p.add_argument("--out", default="")
    return p.parse_args()


# Query split: every process loads the full database and its own slice of requests.
def load_query_mode(args, comm):
    rank, size = comm.Get_rank(), comm.Get_size()
    database = np.load(args.database)
    req_all = np.load(args.requests, mmap_mode="r")
    start, count = split_range(req_all.shape[0], size, rank)
    requests = np.ascontiguousarray(req_all[start:start + count])
    return database, requests, 0, start, req_all.shape[0]


# Database sharding: every process reads only its slice of the database
# (memory-mapped, so other rows are never read) and all requests.
def load_shard_mode(args, comm):
    rank, size = comm.Get_rank(), comm.Get_size()
    db_all = np.load(args.database, mmap_mode="r")
    start, count = split_range(db_all.shape[0], size, rank)
    database = np.ascontiguousarray(db_all[start:start + count])
    requests = np.load(args.requests)
    return database, requests, start, 0, requests.shape[0]


# Query split needs no merging: the root just collects the rows with Gatherv.
def agg_query(comm, d, i, m, k):
    rank, size = comm.Get_rank(), comm.Get_size()
    counts = np.array([split_range(m, size, r)[1] * k * 2 for r in range(size)])
    displs = np.concatenate([[0], np.cumsum(counts)[:-1]])
    send = pack(d, i)
    recv = np.empty((m, k, 2)) if rank == 0 else None
    comm.Gatherv(send, [recv, counts, displs, MPI.DOUBLE] if rank == 0 else None, root=0)
    merge_time = 0.0
    if rank == 0:
        return unpack(recv), merge_time
    return None, merge_time


# Gather: the root receives all p local lists and picks the best k out of p*k.
def agg_gather(comm, d, i, m, k):
    rank, size = comm.Get_rank(), comm.Get_size()
    send = pack(d, i)
    recv = np.empty((size, m, k, 2)) if rank == 0 else None
    comm.Gather(send, recv, root=0)
    if rank != 0:
        return None, 0.0
    t0 = MPI.Wtime()
    allc = recv.transpose(1, 0, 2, 3).reshape(m, size * k, 2)
    cd, ci = unpack(allc)
    sel = np.argpartition(cd, k - 1, axis=1)[:, :k]
    res = np.take_along_axis(cd, sel, axis=1), np.take_along_axis(ci, sel, axis=1)
    return res, MPI.Wtime() - t0


# Tree: pairwise merging in log2(p) rounds.
# In each round a rank divisible by 2*step receives from rank+step and merges,
# the sender drops out. After the last round rank 0 holds the global top-k.
def agg_tree(comm, d, i, m, k):
    rank, size = comm.Get_rank(), comm.Get_size()
    merge_time = 0.0
    step = 1
    while step < size:
        if rank % (2 * step) == 0:
            partner = rank + step
            if partner < size:
                buf = np.empty((m, k, 2))
                comm.Recv(buf, source=partner, tag=step)
                t0 = MPI.Wtime()
                pd, pi = unpack(buf)
                d, i = merge_topk(d, i, pd, pi, k)
                merge_time += MPI.Wtime() - t0
        else:
            comm.Send(pack(d, i), dest=rank - step, tag=step)
            return None, merge_time
        step *= 2
    return (d, i), merge_time


_K = 0


# Merge callback for comm.Reduce: MPI passes two buffers of records
# and expects the result to be written into inoutbuf.
def _merge_records(inbuf, inoutbuf, datatype):
    a = np.frombuffer(inbuf, dtype=np.float64).reshape(-1, _K, 2)
    b = np.frombuffer(inoutbuf, dtype=np.float64).reshape(-1, _K, 2)
    ad, ai = unpack(a)
    bd, bi = unpack(b)
    md, mi = merge_topk(ad, ai, bd, bi, _K)
    b[..., 0] = md
    b[..., 1] = mi


def agg_reduce(comm, d, i, m, k):
    global _K
    _K = k
    rank = comm.Get_rank()
    # One record = k distances + k indices of one request, so MPI never
    # splits a request's list when it cuts a large reduction into pieces.
    record = MPI.DOUBLE.Create_contiguous(2 * k).Commit()
    op = MPI.Op.Create(_merge_records, commute=True)
    send = pack(d, i)
    recv = np.empty_like(send) if rank == 0 else None
    comm.Reduce([send, m, record], [recv, m, record] if rank == 0 else None, op=op, root=0)
    op.Free()
    record.Free()
    if rank == 0:
        return unpack(recv), 0.0
    return None, 0.0


# Peak resident memory of this process in bytes (macOS reports bytes, Linux kilobytes).
def peak_rss():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r if sys.platform == "darwin" else r * 1024


def main():
    args = parse_args()
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    k = args.k

    # Every phase is timed between barriers, so it lasts as long as the slowest rank.
    rss_base = peak_rss()
    comm.Barrier()
    t0 = MPI.Wtime()
    if args.mode == "query":
        database, requests, db_offset, _, m = load_query_mode(args, comm)
    else:
        database, requests, db_offset, _, m = load_shard_mode(args, comm)
    t_load = MPI.Wtime() - t0

    comm.Barrier()
    t1 = MPI.Wtime()
    d, i = local_topk(database, requests, k, args.block)
    # local index -> global index in the full database
    i += db_offset
    t_compute = MPI.Wtime() - t1
    comm.Barrier()
    t_compute_wall = MPI.Wtime() - t1

    t2 = MPI.Wtime()
    if args.mode == "query":
        res, t_merge = agg_query(comm, d, i, m, k)
    elif args.agg == "gather":
        res, t_merge = agg_gather(comm, d, i, m, k)
    elif args.agg == "tree":
        res, t_merge = agg_tree(comm, d, i, m, k)
    else:
        res, t_merge = agg_reduce(comm, d, i, m, k)
    if rank == 0:
        fd, fi = sort_topk(*res)
    t_agg = MPI.Wtime() - t2
    comm.Barrier()
    t_agg_wall = MPI.Wtime() - t2

    computes = comm.gather(t_compute, root=0)
    loads = comm.gather(t_load, root=0)
    merges = comm.gather(t_merge, root=0)
    mem = comm.gather(database.nbytes + requests.nbytes, root=0)
    rss = comm.gather(peak_rss(), root=0)
    rss0 = comm.gather(rss_base, root=0)

    if rank == 0:
        if args.out:
            np.save(args.out, fi)
        print(json.dumps({
            "mode": args.mode,
            "agg": args.agg if args.mode == "shard" else "gatherv",
            "p": size,
            "block": args.block,
            "load": max(loads),
            "compute": t_compute_wall,
            "agg_time": t_agg_wall,
            "search": t_compute_wall + t_agg_wall,
            "compute_per_rank": computes,
            "merge_per_rank": merges,
            "load_per_rank": loads,
            "bytes_per_rank": mem,
            "peak_rss_per_rank": rss,
            "base_rss_per_rank": rss0,
            "root_agg": t_agg,
        }))


if __name__ == "__main__":
    main()
