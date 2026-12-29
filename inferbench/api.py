"""Step 4: a small web API that serves the detector.

    INFERBENCH_BACKEND=onnx-int8 uvicorn inferbench.api:app --port 8000

Endpoints:
    GET  /health    -> {"status": "ok", "backend": "onnx-int8"}
    POST /predict   {"texts": ["...", "..."]}
                    -> {"backend": ..., "scores": [...], "labels": [...], "latency_ms": ...}

It uses the same Predictor as the benchmarks, so the API and the measurements share one inference path.
"""
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

BACKEND = os.environ.get("INFERBENCH_BACKEND", "onnx-int8")
THRESHOLD = 0.5
MAX_TEXTS = 64

state = {}


@asynccontextmanager
async def lifespan(app):
    from inferbench.backends import Predictor
    state["predictor"] = Predictor(BACKEND)     # load the model once, when the server starts
    yield
    state.clear()


app = FastAPI(title="InferBench", lifespan=lifespan)


class PredictRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=MAX_TEXTS)


@app.get("/health")
def health():
    return {"status": "ok" if "predictor" in state else "loading", "backend": BACKEND}


@app.post("/predict")
def predict(req: PredictRequest):
    # A plain "def" (not "async def") makes FastAPI run this in a worker thread,
    # so a slow model call doesn't block the server from accepting other requests.
    if "predictor" not in state:
        raise HTTPException(503, "model not loaded yet")
    start = time.perf_counter()
    scores = state["predictor"].predict_proba(req.texts).tolist()
    return {"backend": BACKEND,
            "scores": [round(s, 4) for s in scores],
            "labels": ["injection" if s >= THRESHOLD else "safe" for s in scores],
            "latency_ms": round((time.perf_counter() - start) * 1000, 2)}
