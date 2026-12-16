import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"
PY = sys.executable

CONFIGS = {
    "many_queries": dict(n=10_000, m=20_000, dim=256, k=15),
    "big_db": dict(n=100_000, m=2_000, dim=256, k=15),
}
PROCS = [1, 2, 4, 8]
ONE_THREAD = {v: "1" for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"]}


def env(one_thread):
    e = {k: v for k, v in os.environ.items() if k not in ONE_THREAD}
    if one_thread:
        e.update(ONE_THREAD)
    return e


def dataset(name, n, m, dim, seed=42):
    folder = DATA / name
    db, q = folder / "db.npy", folder / "q.npy"
    if not db.exists():
        folder.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(seed)
        np.save(db, rng.random((n, dim)))
        np.save(q, rng.random((m, dim)))
    return db, q


def run(cmd, one_thread):
    r = subprocess.run(cmd, env=env(one_thread), capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-3000:])
    return json.loads(r.stdout.strip().splitlines()[-1])


def single(db, q, k, impl, one_thread, block=512, out=""):
    cmd = [PY, str(HERE / "single.py"), str(db), str(q), str(k), "--impl", impl, "--block", str(block)]
    if out:
        cmd += ["--out", str(out)]
    return run(cmd, one_thread)


def mpi(db, q, k, p, mode, agg, one_thread=True, block=512, out=""):
    cmd = ["mpirun", "-n", str(p), PY, str(HERE / "knn_mpi.py"), str(db), str(q), str(k),
           "--mode", mode, "--agg", agg, "--block", str(block)]
    if out:
        cmd += ["--out", str(out)]
    return run(cmd, one_thread)


class Log:
    def __init__(self, path):
        self.f = open(path, "a")

    def __call__(self, exp, cfg, rec, **extra):
        rec = dict(rec, exp=exp, cfg=cfg, **extra)
        self.f.write(json.dumps(rec) + "\n")
        self.f.flush()
        short = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items() if not isinstance(v, list)}
        print(short, flush=True)


def reference(name, db, q, k, log):
    ref = DATA / name / f"ref_k{k}.npy"
    if not ref.exists():
        log("reference", name, single(db, q, k, "blocked", False, out=ref))
    return np.load(ref)


def check(out, ref):
    got = np.load(out)
    if not np.array_equal(got, ref):
        raise AssertionError(f"result mismatch: {(got != ref).sum()} entries")


def exp_baselines(log, repeat):
    for name, c in CONFIGS.items():
        db, q = dataset(name, c["n"], c["m"], c["dim"])
        reference(name, db, q, c["k"], log)
        for _ in range(repeat):
            log("baseline", name, single(db, q, c["k"], "team", False), threads="all")
            log("baseline", name, single(db, q, c["k"], "team", True), threads="1")
            log("baseline", name, single(db, q, c["k"], "blocked", True), threads="1")


def exp_strong(log, repeat):
    out = RESULTS / "tmp_out.npy"
    for name, c in CONFIGS.items():
        db, q = dataset(name, c["n"], c["m"], c["dim"])
        ref = reference(name, db, q, c["k"], log)
        for r in range(repeat):
            for p in PROCS:
                for mode, agg in [("query", "gather"), ("shard", "gather"), ("shard", "tree"), ("shard", "reduce")]:
                    rec = mpi(db, q, c["k"], p, mode, agg, out=out if r == 0 else "")
                    if r == 0:
                        check(out, ref)
                    log("strong", name, rec)


def exp_oversub(log, repeat):
    for name in ["many_queries"]:
        c = CONFIGS[name]
        db, q = dataset(name, c["n"], c["m"], c["dim"])
        for _ in range(repeat):
            for p in PROCS:
                log("oversub", name, mpi(db, q, c["k"], p, "query", "gather", one_thread=False), threads="all")


def exp_block(log, repeat):
    name = "many_queries"
    c = CONFIGS[name]
    db, q = dataset(name, c["n"], c["m"], c["dim"])
    for block in [0, 64, 256, 1024, 4096, 16384]:
        for _ in range(repeat):
            log("block", name, single(db, q, c["k"], "blocked", True, block=block), threads="1")


def exp_weak(log, repeat):
    per_rank, m, dim, k = 12_500, 2_000, 256, 15
    out = RESULTS / "tmp_out.npy"
    for r in range(repeat):
        for p in PROCS:
            name = f"weak_n{per_rank * p}"
            db, q = dataset(name, per_rank * p, m, dim)
            ref = reference(name, db, q, k, log)
            for mode, agg in [("shard", "tree"), ("query", "gather")]:
                rec = mpi(db, q, k, p, mode, agg, out=out if r == 0 else "")
                if r == 0:
                    check(out, ref)
                log("weak", name, rec, n=per_rank * p)


def exp_kagg(log, repeat):
    name = "many_queries"
    c = CONFIGS[name]
    db, q = dataset(name, c["n"], c["m"], c["dim"])
    out = RESULTS / "tmp_out.npy"
    for r in range(repeat):
        for k in [15, 50, 200]:
            ref = reference(name, db, q, k, log)
            for agg in ["gather", "tree", "reduce"]:
                rec = mpi(db, q, k, 8, "shard", agg, out=out if r == 0 else "")
                if r == 0:
                    check(out, ref)
                log("kagg", name, rec, k=k)


def exp_memory(log, repeat):
    for name, c in CONFIGS.items():
        db, q = dataset(name, c["n"], c["m"], c["dim"])
        for r in range(repeat):
            for p in PROCS:
                for mode in ["query", "shard"]:
                    log("memory", name, mpi(db, q, c["k"], p, mode, "tree"))


EXPERIMENTS = {
    "baselines": exp_baselines,
    "strong": exp_strong,
    "oversub": exp_oversub,
    "block": exp_block,
    "weak": exp_weak,
    "kagg": exp_kagg,
    "memory": exp_memory,
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("experiments", nargs="*", default=list(EXPERIMENTS))
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--log", default=str(RESULTS / "raw.jsonl"))
    a = p.parse_args()
    RESULTS.mkdir(exist_ok=True)
    log = Log(a.log)
    log("machine", "-", {"platform": platform.platform(), "machine": platform.machine(),
                          "cpu_count": os.cpu_count(), "numpy": np.__version__})
    for name in a.experiments:
        EXPERIMENTS[name](log, a.repeat)


if __name__ == "__main__":
    main()
