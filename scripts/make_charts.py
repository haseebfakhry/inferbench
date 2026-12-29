"""Step 6: turn the CSV results into charts for the README.

    python scripts/make_charts.py

Reads results/offline.csv, results/accuracy.csv and (if present) results/load_test.csv.
Writes PNG charts to results/.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
ORDER = ["torch-cpu", "torch-mps", "onnx-fp32", "onnx-int8"]
NICE = {"torch-cpu": "PyTorch CPU", "torch-mps": "PyTorch GPU (MPS)", "onnx-fp32": "ONNX fp32", "onnx-int8": "ONNX int8"}


def save(fig, name):
    path = os.path.join(RES, name)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)


def latency_chart(off):
    d = off[off.batch_size == 1].pivot(index="seq_len", columns="backend", values="p50_ms")
    d = d[[b for b in ORDER if b in d.columns]].rename(columns=NICE)
    fig, ax = plt.subplots(figsize=(7, 4))
    d.plot(kind="bar", ax=ax, rot=0)
    ax.set_xlabel("Text length (tokens)")
    ax.set_ylabel("Median latency, one text (ms)")
    ax.set_title("Latency for a single request (lower is better)")
    save(fig, "latency_single.png")


def throughput_chart(off):
    lens = sorted(off.seq_len.unique())
    fig, axes = plt.subplots(1, len(lens), figsize=(4.2 * len(lens), 4), sharey=False)
    for ax, L in zip(axes, lens):
        for b in ORDER:
            d = off[(off.backend == b) & (off.seq_len == L)].sort_values("batch_size")
            if len(d):
                ax.errorbar(d.batch_size, d.throughput_mean, yerr=d.throughput_std, marker="o", capsize=3, label=NICE[b])
        ax.set_title(f"{L} tokens")
        ax.set_xlabel("Batch size")
        ax.set_xscale("log", base=2)
        sizes = sorted(off.batch_size.unique())
        ax.set_xticks(sizes, [str(s) for s in sizes])
    axes[0].set_ylabel("Throughput (texts / second)")
    axes[-1].legend(fontsize=8)
    fig.suptitle("Throughput vs batch size (higher is better)")
    save(fig, "throughput.png")


def size_accuracy_table(off, acc):
    mem = off.groupby("backend").memory_mb.first()
    d = acc.pivot(index="backend", columns="test set", values="F1")
    agree = acc.groupby("backend").agreement_with_fp32.min()
    out = pd.DataFrame({"memory_mb": mem, "min_agreement_with_fp32": agree}).join(d)
    out = out.loc[[b for b in ORDER if b in out.index]]
    out.index = [NICE[b] for b in out.index]
    out.round(4).to_csv(os.path.join(RES, "summary_table.csv"))
    print(out.round(4).to_string())


def load_chart(load):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for b in [x for x in ORDER if x in set(load.backend)]:
        d = load[load.backend == b].sort_values("concurrency")
        axes[0].plot(d.concurrency, d.requests_per_s, marker="o", label=NICE[b])
        axes[1].plot(d.concurrency, d.p95_ms, marker="o", label=NICE[b])
    for ax, title, ylabel in [(axes[0], "Requests per second (higher is better)", "requests / s"),
                              (axes[1], "p95 latency each user sees (lower is better)", "ms")]:
        ax.set_xscale("log", base=2)
        levels = sorted(load.concurrency.unique())
        ax.set_xticks(levels, [str(c) for c in levels])
        ax.set_xlabel("Simultaneous users")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
    axes[0].legend()
    save(fig, "load_test.png")


if __name__ == "__main__":
    off = pd.read_csv(os.path.join(RES, "offline.csv"))
    latency_chart(off)
    throughput_chart(off)
    if os.path.exists(os.path.join(RES, "accuracy.csv")):
        size_accuracy_table(off, pd.read_csv(os.path.join(RES, "accuracy.csv")))
    if os.path.exists(os.path.join(RES, "load_test.csv")):
        load_chart(pd.read_csv(os.path.join(RES, "load_test.csv")))
