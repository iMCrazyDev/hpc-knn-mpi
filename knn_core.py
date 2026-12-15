import numpy as np


def split_range(total, size, rank):
    base, rem = divmod(total, size)
    start = rank * base + min(rank, rem)
    count = base + (1 if rank < rem else 0)
    return start, count


def local_topk(database, requests, k, block=0):
    n = database.shape[0]
    m = requests.shape[0]
    if not 1 <= k <= n:
        raise ValueError("k must be between 1 and the local database size")
    db_norm2 = np.einsum("ij,ij->i", database, database)
    out_d = np.empty((m, k))
    out_i = np.empty((m, k), dtype=np.int64)
    step = m if block <= 0 else block
    for s in range(0, m, step):
        q = requests[s:s + step]
        dist2 = q @ database.T
        dist2 *= -2.0
        dist2 += db_norm2[None, :]
        dist2 += np.einsum("ij,ij->i", q, q)[:, None]
        sel = np.argpartition(dist2, k - 1, axis=1)[:, :k]
        out_i[s:s + step] = sel
        out_d[s:s + step] = np.take_along_axis(dist2, sel, axis=1)
    return out_d, out_i


def merge_topk(d_a, i_a, d_b, i_b, k):
    d = np.concatenate([d_a, d_b], axis=1)
    i = np.concatenate([i_a, i_b], axis=1)
    sel = np.argpartition(d, k - 1, axis=1)[:, :k]
    return np.take_along_axis(d, sel, axis=1), np.take_along_axis(i, sel, axis=1)


def sort_topk(d, i):
    order = np.argsort(d, axis=1, kind="stable")
    return np.take_along_axis(d, order, axis=1), np.take_along_axis(i, order, axis=1)


def pack(d, i):
    buf = np.empty(d.shape + (2,))
    buf[..., 0] = d
    buf[..., 1] = i
    return buf


def unpack(buf):
    return buf[..., 0], buf[..., 1].astype(np.int64)
