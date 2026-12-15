import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from single import cpu_matmul

CASES = [
    ("query", "gather"),
    ("shard", "gather"),
    ("shard", "tree"),
    ("shard", "reduce"),
]


def main():
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    rng = np.random.default_rng(7)
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for n, m, dim, k in [(5003, 777, 64, 15), (97, 13, 8, 1), (64, 5, 16, 8)]:
            db = rng.random((n, dim))
            q = rng.random((m, dim))
            np.save(tmp / "db.npy", db)
            np.save(tmp / "q.npy", q)
            ref = cpu_matmul(db, q, k, True)
            for p in (1, 2, 3, 4, 8):
                for mode, agg in CASES:
                    out = tmp / "out.npy"
                    if out.exists():
                        out.unlink()
                    cmd = ["mpirun", "-n", str(p), sys.executable, str(HERE / "knn_mpi.py"),
                           str(tmp / "db.npy"), str(tmp / "q.npy"), str(k),
                           "--mode", mode, "--agg", agg, "--block", "100", "--out", str(out)]
                    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
                    ok = r.returncode == 0 and out.exists() and np.array_equal(np.load(out), ref)
                    failures += not ok
                    print(f"n={n} m={m} k={k} p={p} {mode}/{agg}: {'OK' if ok else 'FAIL'}")
                    if not ok:
                        print(r.stderr[-2000:])
    print("ALL PASSED" if failures == 0 else f"{failures} FAILED")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
