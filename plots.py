import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIG = RESULTS / "figures"

COLORS = {
    "query": "#2a6fdb",
    "shard/gather": "#e07a1f",
    "shard/tree": "#1f9e6e",
    "shard/reduce": "#a347c2",
    "ideal": "#9a9a9a",
}
TITLES = {
    "many_queries": "many queries (n=10k, m=20k, d=256)",
    "big_db": "big database (n=100k, m=2k, d=256)",
}

plt.rcParams.update({
    "figure.dpi": 140,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 10,
})


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def med(xs):
    return statistics.median(xs)


def label(r):
    return "query" if r["mode"] == "query" else f"shard/{r['agg']}"


def group(rows, exp, cfg=None):
    g = defaultdict(list)
    for r in rows:
        if r["exp"] == exp and (cfg is None or r["cfg"] == cfg):
            g[(label(r), r["p"])].append(r)
    return g


def baseline(rows, cfg, impl="team", threads="all"):
    xs = [r["search"] for r in rows if r["exp"] == "baseline" and r["cfg"] == cfg and r["impl"] == impl and r["threads"] == threads]
    return med(xs) if xs else None


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name)
    plt.close(fig)


def fig_strong(rows, summary):
    for cfg in TITLES:
        g = group(rows, "strong", cfg)
        if not g:
            continue
        base = baseline(rows, cfg)
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        procs = sorted({p for _, p in g})
        t1 = med([r["search"] for (lab, p), rs in g.items() if p == 1 for r in rs])
        for lab in ["query", "shard/gather", "shard/tree", "shard/reduce"]:
            ts = [med([r["search"] for r in g[(lab, p)]]) for p in procs if (lab, p) in g]
            if not ts:
                continue
            axes[0].plot(procs, ts, "o-", color=COLORS[lab], label=lab)
            axes[1].plot(procs, [t1 / t for t in ts], "o-", color=COLORS[lab], label=lab)
            axes[2].plot(procs, [t1 / t / p for t, p in zip(ts, procs)], "o-", color=COLORS[lab], label=lab)
            for p, t in zip(procs, ts):
                summary.append((cfg, lab, p, t, t1 / t, base / t if base else None))
        if base:
            axes[0].axhline(base, ls="--", color="#444", lw=1, label="team cpu_matmul (all BLAS threads)")
            b1 = baseline(rows, cfg, threads="1")
            if b1:
                axes[0].axhline(b1, ls=":", color="#444", lw=1, label="team cpu_matmul (1 thread)")
        axes[1].plot(procs, procs, "--", color=COLORS["ideal"], label="ideal")
        axes[2].axhline(1, ls="--", color=COLORS["ideal"])
        axes[0].set(title="search time", xlabel="MPI processes", ylabel="seconds", xticks=procs)
        axes[1].set(title="speedup S(p) = T(1) / T(p)", xlabel="MPI processes", ylabel="S(p)", xticks=procs)
        axes[2].set(title="parallel efficiency S(p)/p", xlabel="MPI processes", ylabel="E(p)", xticks=procs, ylim=(0, 1.15))
        axes[0].legend(fontsize=8)
        axes[1].legend(fontsize=8)
        fig.suptitle(f"Strong scaling, {TITLES[cfg]}, 1 BLAS thread per process")
        save(fig, f"strong_{cfg}.png")


def fig_breakdown(rows):
    for cfg in TITLES:
        g = group(rows, "strong", cfg)
        if not g:
            continue
        labs = ["query", "shard/gather", "shard/tree", "shard/reduce"]
        procs = sorted({p for _, p in g})
        fig, ax = plt.subplots(figsize=(12, 4))
        width = 0.2
        for j, lab in enumerate(labs):
            xs, comp, agg, load_ = [], [], [], []
            for i, p in enumerate(procs):
                rs = g.get((lab, p))
                if not rs:
                    continue
                xs.append(i + (j - 1.5) * width)
                comp.append(med([r["compute"] for r in rs]))
                agg.append(med([r["agg_time"] for r in rs]))
                load_.append(med([r["load"] for r in rs]))
            ax.bar(xs, comp, width, color=COLORS[lab], label=f"{lab}: compute")
            ax.bar(xs, agg, width, bottom=comp, color=COLORS[lab], alpha=0.45, hatch="//", label=f"{lab}: aggregation")
        ax.set_xticks(range(len(procs)), [f"p={p}" for p in procs])
        ax.set(ylabel="seconds", title=f"Where the time goes, {TITLES[cfg]} (solid = local top-k, hatched = top-k aggregation)")
        ax.legend(fontsize=7, ncol=4)
        save(fig, f"breakdown_{cfg}.png")


def fig_aggregation(rows):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, cfg in zip(axes[:2], TITLES):
        g = group(rows, "strong", cfg)
        procs = sorted({p for _, p in g})
        for lab in ["shard/gather", "shard/tree", "shard/reduce"]:
            ts = [med([r["agg_time"] for r in g[(lab, p)]]) * 1000 for p in procs if (lab, p) in g]
            ax.plot(procs, ts, "o-", color=COLORS[lab], label=lab)
        ax.set(title=f"aggregation time, {cfg}", xlabel="MPI processes", ylabel="ms", xticks=procs)
        ax.legend(fontsize=8)
    kg = defaultdict(list)
    for r in rows:
        if r["exp"] == "kagg":
            kg[(label(r), r["k"])].append(r["agg_time"])
    ks = sorted({k for _, k in kg})
    for lab in ["shard/gather", "shard/tree", "shard/reduce"]:
        ts = [med(kg[(lab, k)]) * 1000 for k in ks if (lab, k) in kg]
        if ts:
            axes[2].plot(ks, ts, "o-", color=COLORS[lab], label=lab)
    axes[2].set(title="aggregation time vs k (many_queries, p=8)", xlabel="k", ylabel="ms", xticks=ks)
    axes[2].legend(fontsize=8)
    save(fig, "aggregation.png")


def fig_imbalance(rows):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, cfg in zip(axes, TITLES):
        rs = [r for r in rows if r["exp"] == "strong" and r["cfg"] == cfg and r["p"] == 8 and label(r) == "shard/tree"]
        if not rs:
            continue
        per = [med([r["compute_per_rank"][i] for r in rs]) for i in range(8)]
        ax.bar(range(8), per, color=COLORS["shard/tree"])
        ax.axhline(sum(per) / 8, ls="--", color="#444", lw=1, label="mean")
        ax.set(title=f"local compute per rank, p=8, {cfg}", xlabel="rank", ylabel="seconds", xticks=range(8))
        ax.legend(fontsize=8)
    save(fig, "imbalance_p8.png")


def fig_oversub(rows):
    over = defaultdict(list)
    pinned = defaultdict(list)
    for r in rows:
        if r["exp"] == "oversub":
            over[r["p"]].append(r["search"])
        if r["exp"] == "strong" and r["cfg"] == "many_queries" and label(r) == "query":
            pinned[r["p"]].append(r["search"])
    if not over:
        return
    procs = sorted(over)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(procs, [med(over[p]) for p in procs], "o-", color="#c0392b", label="BLAS threads not limited (oversubscribed)")
    ax.plot(procs, [med(pinned[p]) for p in procs if p in pinned], "o-", color=COLORS["query"], label="OMP/OPENBLAS_NUM_THREADS=1")
    ax.set(title="Query parallelization: effect of BLAS threads", xlabel="MPI processes", ylabel="search time, s", xticks=procs)
    ax.legend(fontsize=8)
    save(fig, "oversubscription.png")


def fig_block(rows):
    g = defaultdict(list)
    for r in rows:
        if r["exp"] == "block":
            g[r["block"]].append(r["search"])
    if not g:
        return
    blocks = sorted(g, key=lambda b: (b == 0, b))
    names = ["full" if b == 0 else str(b) for b in blocks]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(names, [med(g[b]) for b in blocks], color="#2a6fdb")
    ax.set(title="Query block size (1 process, 1 thread, many_queries)", xlabel="queries per block", ylabel="search time, s")
    save(fig, "block_size.png")


def fig_weak(rows):
    g = defaultdict(list)
    for r in rows:
        if r["exp"] == "weak":
            g[(label(r), r["p"])].append(r)
    if not g:
        return
    procs = sorted({p for _, p in g})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for lab in ["shard/tree", "query"]:
        ts = [med([r["search"] for r in g[(lab, p)]]) for p in procs if (lab, p) in g]
        axes[0].plot(procs, ts, "o-", color=COLORS[lab], label=lab)
        axes[1].plot(procs, [ts[0] / t for t in ts], "o-", color=COLORS[lab], label=lab)
    axes[0].set(title="weak scaling: 12.5k vectors per process, m=2k", xlabel="MPI processes", ylabel="search time, s", xticks=procs)
    axes[1].axhline(1, ls="--", color=COLORS["ideal"], label="ideal")
    axes[1].set(title="weak-scaling efficiency T(1)/T(p)", xlabel="MPI processes", ylabel="efficiency", xticks=procs, ylim=(0, 1.15))
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    save(fig, "weak.png")


def fig_memory(rows):
    g = defaultdict(list)
    for r in rows:
        if r["exp"] == "strong" and r["cfg"] == "big_db":
            g[(label(r), r["p"])].append(max(r["bytes_per_rank"]) / 1e6)
    if not g:
        return
    procs = sorted({p for _, p in g})
    fig, ax = plt.subplots(figsize=(6, 4))
    for lab in ["query", "shard/tree"]:
        ax.plot(procs, [med(g[(lab, p)]) for p in procs], "o-", color=COLORS[lab], label=lab)
    ax.set(title="Input data held per process (big_db)", xlabel="MPI processes", ylabel="MB per process", xticks=procs)
    ax.legend(fontsize=8)
    save(fig, "memory_per_rank.png")


def fig_memory_peak(rows):
    peak, inp, total = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in rows:
        if r["exp"] == "memory" and r["cfg"] == "big_db":
            peak[(label(r), r["p"])].append(max(r["peak_rss_per_rank"]) / 1e6)
            inp[(label(r), r["p"])].append(max(r["bytes_per_rank"]) / 1e6)
            total[(label(r), r["p"])].append(sum(r["peak_rss_per_rank"]) / 1e9)
    if not peak:
        return
    procs = sorted({p for _, p in peak})
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    for lab in ["query", "shard/tree"]:
        a.plot(procs, [med(peak[(lab, p)]) for p in procs], "o-", color=COLORS[lab], label=f"{lab}: peak RSS")
        a.plot(procs, [med(inp[(lab, p)]) for p in procs], "o--", color=COLORS[lab], alpha=0.6, label=f"{lab}: input data")
        b.plot(procs, [med(total[(lab, p)]) for p in procs], "o-", color=COLORS[lab], label=lab)
    a.set(title="Memory per process (big_db)", xlabel="MPI processes", ylabel="MB", xticks=procs)
    b.set(title="Peak RSS, all processes together", xlabel="MPI processes", ylabel="GB", xticks=procs)
    a.legend(fontsize=8)
    b.legend(fontsize=8)
    save(fig, "memory_peak.png")
    fig, ax = plt.subplots(figsize=(6, 4))
    for lab in ["query", "shard/tree"]:
        ax.plot(procs, [med(peak[(lab, p)]) for p in procs], "o-", color=COLORS[lab], label=f"{lab}: peak RSS")
        ax.plot(procs, [med(inp[(lab, p)]) for p in procs], "o--", color=COLORS[lab], alpha=0.6, label=f"{lab}: input data")
    ax.set(title="Memory per process (big_db)", xlabel="MPI processes", ylabel="MB", xticks=procs)
    ax.legend(fontsize=8)
    save(fig, "memory_peak_per_rank.png")


def fig_comparison(rows):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, cfg in zip(axes, TITLES):
        g = group(rows, "strong", cfg)
        procs = sorted({p for _, p in g})
        for lab in ["query", "shard/gather", "shard/tree", "shard/reduce"]:
            ts = [med([r["search"] for r in g[(lab, p)]]) for p in procs if (lab, p) in g]
            ax.plot(procs, ts, "o-", color=COLORS[lab], label=lab, lw=2)
        base = baseline(rows, cfg)
        if base:
            ax.axhline(base, ls="--", color="#444", lw=1.2, label="cpu_matmul, 8 BLAS threads")
        b1 = baseline(rows, cfg, threads="1")
        if b1:
            ax.axhline(b1, ls=":", color="#444", lw=1.2, label="cpu_matmul, 1 thread")
        ax.set(title=TITLES[cfg], xlabel="MPI processes (1 BLAS thread each)", ylabel="search time, s", xticks=procs, ylim=(0, None))
        ax.legend(fontsize=8)
    save(fig, "comparison.png")


def write_summary(rows, summary):
    lines = ["# Benchmark summary", ""]
    m = next((r for r in rows if r["exp"] == "machine"), None)
    if m:
        lines += [f"Machine: {m['platform']}, {m['cpu_count']} cores, numpy {m['numpy']}", ""]
    lines += ["## Single-process baselines (median search time, s)", "", "| config | team cpu_matmul, all threads | team cpu_matmul, 1 thread | blocked, 1 thread |", "|---|---|---|---|"]
    for cfg in TITLES:
        vals = [baseline(rows, cfg, "team", "all"), baseline(rows, cfg, "team", "1"), baseline(rows, cfg, "blocked", "1")]
        lines.append(f"| {cfg} | " + " | ".join(f"{v:.2f}" if v else "-" for v in vals) + " |")
    lines += ["", "## Strong scaling (median search time, 1 BLAS thread per process)", "", "| config | method | p | time, s | speedup vs p=1 (pooled median) | speedup vs team cpu_matmul (all threads) |", "|---|---|---|---|---|---|"]
    for cfg, lab, p, t, s, sb in summary:
        lines.append(f"| {cfg} | {lab} | {p} | {t:.2f} | {s:.2f} | {sb:.2f} |" if sb else f"| {cfg} | {lab} | {p} | {t:.2f} | {s:.2f} | - |")
    kg = defaultdict(list)
    for r in rows:
        if r["exp"] == "kagg":
            kg[(label(r), r["k"])].append(r["agg_time"])
    if kg:
        lines += ["", "## Aggregation time at p=8 vs k (many_queries, ms)", "", "| k | gather | tree | reduce |", "|---|---|---|---|"]
        for k in sorted({k for _, k in kg}):
            lines.append(f"| {k} | " + " | ".join(f"{med(kg[(f'shard/{a}', k)]) * 1000:.0f}" for a in ["gather", "tree", "reduce"]) + " |")
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n")


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS / "raw.jsonl"
    rows = load(path)
    summary = []
    fig_strong(rows, summary)
    fig_breakdown(rows)
    fig_aggregation(rows)
    fig_imbalance(rows)
    fig_oversub(rows)
    fig_block(rows)
    fig_weak(rows)
    fig_memory(rows)
    fig_memory_peak(rows)
    fig_comparison(rows)
    write_summary(rows, summary)
    print(f"figures in {FIG}, summary in {RESULTS / 'summary.md'}")


if __name__ == "__main__":
    main()
