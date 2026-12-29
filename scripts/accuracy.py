"""Step 3: does going faster change the answers?

    python scripts/accuracy.py

For each backend, scores the same test sets and reports:
  - F1 / precision / recall for the injection class,
  - agreement: how often it gives the SAME prediction as PyTorch fp32 (the reference),
  - the largest change in P(injection) compared with the reference.
Each backend runs in its own subprocess (one model in memory at a time). Results: results/accuracy.csv
"""
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
BATCH = 16


def load_test_sets():
    from datasets import load_dataset
    deepset = load_dataset("deepset/prompt-injections")["test"].to_pandas()
    jb = load_dataset("jackhhao/jailbreak-classification")["test"].to_pandas()
    return {
        "deepset test": (deepset["text"].tolist(), deepset["label"].tolist()),
        "jailbreak test": (jb["prompt"].tolist(), (jb["type"] == "jailbreak").astype(int).tolist()),
    }


def worker(backend_name):
    from inferbench.backends import Predictor
    pred = Predictor(backend_name)
    out = {}
    for name, (texts, _) in load_test_sets().items():
        probs = np.concatenate([pred.predict_proba(texts[i:i + BATCH]) for i in range(0, len(texts), BATCH)])
        out[name] = probs.tolist()
    print("RESULTS_JSON " + json.dumps(out))


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        worker(sys.argv[2])
        return

    import pandas as pd
    from sklearn.metrics import f1_score, precision_score, recall_score

    sets = load_test_sets()
    probs = {}
    for name in ["torch-cpu", "torch-mps", "onnx-fp32", "onnx-int8"]:
        res = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", name],
                             cwd=ROOT, capture_output=True, text=True)
        line = next((l for l in res.stdout.splitlines() if l.startswith("RESULTS_JSON ")), None)
        if res.returncode != 0 or line is None:
            print(f"SKIPPED {name}: {(res.stderr or res.stdout).strip().splitlines()[-1][:200]}")
            continue
        probs[name] = {k: np.array(v) for k, v in json.loads(line[len("RESULTS_JSON "):]).items()}
        print("done:", name)

    if "torch-cpu" not in probs:
        sys.exit("The PyTorch CPU reference failed, so there is nothing to compare against.")
    rows = []
    for name, by_set in probs.items():
        for set_name, (_, labels) in sets.items():
            p, ref, y = by_set[set_name], probs["torch-cpu"][set_name], np.array(labels)
            pred = (p >= 0.5).astype(int)
            rows.append({"backend": name, "test set": set_name, "n": len(y),
                         "F1": f1_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
                         "recall": recall_score(y, pred),
                         "agreement_with_fp32": float((pred == (ref >= 0.5)).mean()),
                         "max_prob_change": float(np.abs(p - ref).max()),
                         "mean_prob_change": float(np.abs(p - ref).mean())})
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(df.round(4).to_string(index=False))
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    df.to_csv(os.path.join(ROOT, "results", "accuracy.csv"), index=False)
    print("\nSaved results/accuracy.csv")


if __name__ == "__main__":
    main()
