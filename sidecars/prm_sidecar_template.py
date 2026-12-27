"""
Template for serving a Hugging Face / PyTorch Process Reward Model (PRM) or
Outcome Reward Model (ORM) behind KAHOLA's HTTP Sidecar Protocol (v1).

Requires:
    pip install fastapi uvicorn torch transformers

Run:
    uvicorn sidecars.prm_sidecar_template:app --host 127.0.0.1 --port 8101
"""

from __future__ import annotations

import os
import time
from typing import Any

from fastapi import FastAPI  # type: ignore

MODEL_ID = os.environ.get("KAHOLA_PRM_MODEL", "Qwen/Qwen2.5-Math-PRM-7B")
app = FastAPI(title="KAHOLA PRM Sidecar")


def score_steps(prompt: str, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replace this stub with your PyTorch PRM forward pass."""
    raise NotImplementedError(
        f"Load '{MODEL_ID}' with transformers/torch and return per-step probabilities."
    )


@app.post("/verify")
def verify(req: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    problem = req.get("problem", {})
    traj = req.get("trajectory", {})
    steps = traj.get("steps") or []

    step_scores = score_steps(problem.get("prompt", ""), steps)
    min_score = min((s["score"] for s in step_scores), default=0.5)
    first_err = next(
        (s["step_index"] for s in step_scores if s.get("verdict") == "incorrect"),
        None,
    )
    verdict = "incorrect" if first_err is not None or min_score < 0.5 else "correct"
    elapsed_ms = int((time.perf_counter() - started) * 1000)

    return {
        "verdict": verdict,
        "score": float(min_score),
        "confidence": float(abs(min_score - 0.5) * 2.0),
        "critique": None,
        "error_type": "prm_step_error" if first_err is not None else None,
        "step_scores": step_scores,
        "first_error_index": first_err,
        "explanation": f"Scored {len(step_scores)} step(s) with {MODEL_ID}.",
        "verifier_compute": {
            "thinking_tokens": 0,
            "output_tokens": 0,
            "tool_calls": 1,
            "latency_ms": elapsed_ms,
            "estimated_cost_usd": 0.0,
        },
        "metadata": {"model": MODEL_ID},
    }
