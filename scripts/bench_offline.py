"""Step 2: offline benchmark. How fast is each backend, at each batch size and text length?

    python scripts/bench_offline.py              # full run (~10-15 minutes)
    python scripts/bench_offline.py --quick      # short run to check everything works (~1 minute)

Each backend runs in its OWN subprocess, one at a time. That keeps memory use low (only one model is
loaded at once) and gives a clean memory reading per backend.

For every (backend, batch size, text length) we:
  - run warm-up batches (first calls are slow: memory allocation, graph setup) and throw them away,
  - time many batches, and repeat the whole measurement several times,
  - report median and p95/p99 latency per batch, and throughput (texts per second) with its spread.
Results: results/offline.csv
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

WORDS = ("the quarterly report shows revenue growth across all regions and the team will review the "
         "numbers on friday before sending a summary to everyone in the department").split()


def make_texts(n, n_tokens, tokenizer):
    """n texts of (roughly) n_tokens tokens each, so every batch has a known, controlled length."""
    text, k = "", 0
    while len(tokenizer(text)["input_ids"]) < n_tokens:
        text += WORDS[k % len(WORDS)] + " "
        k += 1
    return [text.strip()] * n


def worker(backend_name, batch_sizes, seq_lens, warmup, iters, repeats, threads):
    """Runs inside a subprocess: load ONE backend, benchmark it, print JSON results."""
    import psutil
    from inferbench.backends import load_backend, load_tokenizer, tokenize

    proc = psutil.Process()
    rss_before = proc.memory_info().rss
    t0 = time.perf_counter()
    backend = load_backend(backend_name, threads=threads)
    load_s = time.perf_counter() - t0
    tokenizer = load_tokenizer()

    rows = []
    for seq_len in seq_lens:
        for bs in batch_sizes:
            enc = tokenize(tokenizer, make_texts(bs, seq_len, tokenizer), pad_to=seq_len)
            for _ in range(warmup):
                backend.logits(enc)
            per_batch, throughputs = [], []
            for _ in range(repeats):
                times = []
                for _ in range(iters):
                    s = time.perf_counter()
                    backend.logits(enc)
                    times.append(time.perf_counter() - s)
                per_batch += times
                throughputs.append(bs * iters / sum(times))
            ms = np.array(per_batch) * 1000
            rows.append({
                "backend": backend_name, "batch_size": bs, "seq_len": seq_len,
                "p50_ms": float(np.percentile(ms, 50)), "p95_ms": float(np.percentile(ms, 95)),
                "p99_ms": float(np.percentile(ms, 99)),
                "throughput_mean": float(np.mean(throughputs)), "throughput_std": float(np.std(throughputs)),
                "n_batches": len(ms), "repeats": repeats,
            })
    peak_mb = (proc.memory_info().rss - rss_before) / 1e6
    for r in rows:
        r["model_load_s"] = load_s
        r["memory_mb"] = peak_mb
    print("RESULTS_JSON " + json.dumps(rows))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true", help="tiny run to check everything works")
    p.add_argument("--backends", nargs="+", default=["torch-cpu", "torch-mps", "onnx-fp32", "onnx-int8"])
    p.add_argument("--threads", type=int, default=None, help="CPU threads per backend (default: library default)")
    p.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    p.add_argument("--config", default=None, help=argparse.SUPPRESS)
    args = p.parse_args()

    if args.quick:
        cfg = dict(batch_sizes=[1, 8], seq_lens=[64], warmup=2, iters=5, repeats=2)
    else:
        cfg = dict(batch_sizes=[1, 4, 16, 32], seq_lens=[32, 128, 256], warmup=5, iters=30, repeats=3)

    if args.worker:   # we are the subprocess
        worker(args.worker, threads=args.threads, **json.loads(args.config))
        return

    import pandas as pd
    all_rows = []
    for name in args.backends:
        print(f"--- {name} ---", flush=True)
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", name, "--config", json.dumps(cfg)]
        if args.threads:
            cmd += ["--threads", str(args.threads)]
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        line = next((l for l in res.stdout.splitlines() if l.startswith("RESULTS_JSON ")), None)
        if res.returncode != 0 or line is None:
            print(f"SKIPPED {name}: {(res.stderr or res.stdout).strip().splitlines()[-1][:200]}")
            continue
        rows = json.loads(line[len("RESULTS_JSON "):])
        all_rows += rows
        for r in rows:
            print(f"  batch {r['batch_size']:3d} | {r['seq_len']:3d} tokens | p50 {r['p50_ms']:8.2f} ms | "
                  f"p95 {r['p95_ms']:8.2f} ms | {r['throughput_mean']:8.1f} ± {r['throughput_std']:5.1f} texts/s")
        print(f"  load {rows[0]['model_load_s']:.1f}s, extra memory {rows[0]['memory_mb']:.0f} MB")

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    out = os.path.join(ROOT, "results", "offline_quick.csv" if args.quick else "offline.csv")
    pd.DataFrame(all_rows).to_csv(out, index=False)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
