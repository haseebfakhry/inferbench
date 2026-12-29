"""One shared inference path for every backend.

Every backend uses the SAME tokenizer settings and returns the SAME thing (logits as a NumPy array),
so speed and accuracy comparisons differ only in the runtime, never in preprocessing.
(Fixes a reviewer note on AgentShield: the demo and the scanner had different inference code.)

Backends:
    torch-cpu   PyTorch on the CPU
    torch-mps   PyTorch on the Apple GPU (Metal), if available
    onnx-fp32   ONNX Runtime, 32-bit floats
    onnx-int8   ONNX Runtime, 8-bit integer weights (dynamic quantization)
"""
import os

import numpy as np

MAX_LEN = 256
MODELS_DIR = "models"
HF_DIR = os.path.join(MODELS_DIR, "hf")
ONNX_FP32 = os.path.join(MODELS_DIR, "model_fp32.onnx")
ONNX_INT8 = os.path.join(MODELS_DIR, "model_int8.onnx")
BACKENDS = ["torch-cpu", "torch-mps", "onnx-fp32", "onnx-int8"]


def load_tokenizer(model_dir=HF_DIR):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_dir)


def tokenize(tokenizer, texts, max_len=MAX_LEN, pad_to=None):
    """Shared preprocessing. pad_to=None pads to the longest text in the batch."""
    padding = "max_length" if pad_to else True
    enc = tokenizer(list(texts), truncation=True, max_length=pad_to or max_len, padding=padding,
                    return_tensors="np")
    return {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)}


def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class TorchBackend:
    def __init__(self, device="cpu", model_dir=HF_DIR, threads=None):
        import torch
        from transformers import AutoModelForSequenceClassification
        if threads:
            torch.set_num_threads(threads)
        if device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS (Apple GPU) is not available on this machine")
        self.torch, self.device = torch, device
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()

    def logits(self, enc):
        torch = self.torch
        with torch.inference_mode():
            out = self.model(input_ids=torch.from_numpy(enc["input_ids"]).to(self.device),
                             attention_mask=torch.from_numpy(enc["attention_mask"]).to(self.device)).logits
            if self.device == "mps":
                torch.mps.synchronize()          # GPU work is asynchronous: wait, or timings would be wrong
            return out.float().cpu().numpy()


class OnnxBackend:
    def __init__(self, path, threads=None):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads:
            opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}
        self.output_name = self.session.get_outputs()[0].name

    def logits(self, enc):
        feed = {k: v for k, v in enc.items() if k in self.input_names}
        return self.session.run([self.output_name], feed)[0]


def load_backend(name, threads=None):
    if name == "torch-cpu":
        return TorchBackend("cpu", threads=threads)
    if name == "torch-mps":
        return TorchBackend("mps", threads=threads)
    if name == "onnx-fp32":
        return OnnxBackend(ONNX_FP32, threads=threads)
    if name == "onnx-int8":
        return OnnxBackend(ONNX_INT8, threads=threads)
    raise ValueError(f"unknown backend {name!r}; choose from {BACKENDS}")


class Predictor:
    """Tokenizer + backend. This is the single inference path the API and benchmarks use."""

    def __init__(self, backend_name, threads=None):
        self.backend_name = backend_name
        self.tokenizer = load_tokenizer()
        self.backend = load_backend(backend_name, threads=threads)

    def predict_proba(self, texts):
        """P(injection) for each text."""
        return softmax(self.backend.logits(tokenize(self.tokenizer, texts)))[:, 1]
