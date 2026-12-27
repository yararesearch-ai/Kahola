# KAHOLA HTTP Sidecar Protocol (v1)

KAHOLA keeps its core harness **Rust-first** and connects to Python-only ML/symbolic tools (PyTorch PRMs/ORMs, SymPy, Lean/formal provers) over a minimal JSON-over-HTTP contract.

## Endpoint

`POST {base_url}/verify` (path configurable via `path` in `VerifierConfig::HttpSidecar`)

Optional auth header: `Authorization: Bearer <token>` (read from `api_key_env`).

## Request Body (`SidecarVerifyRequest`)

> **Anti-leak invariant:** KAHOLA intentionally omits `ground_truth`, `step_labels`, and `first_error_index` from `problem` so external verifiers cannot cheat.

```json
{
  "protocol_version": "1",
  "problem": {
    "id": "math_001",
    "prompt": "Compute 14 + 28.",
    "domain": "math",
    "difficulty": "easy",
    "metadata": {}
  },
  "trajectory": {
    "id": "traj_...",
    "generator_id": "vllm-qwen3-8b",
    "reasoning_text": "1. 14 + 28 = 42",
    "answer_text": "\\boxed{42}",
    "extracted_answer": "42",
    "steps": [
      { "step_index": 0, "text": "1. 14 + 28 = 42", "token_count": null, "reward": null, "metadata": null }
    ]
  },
  "options": {}
}
```

## Response Body (`SidecarVerifyResponse`)

```json
{
  "verdict": "correct",
  "score": 0.96,
  "confidence": 0.92,
  "critique": "Step 0 correctly computes 14 + 28 = 42.",
  "error_type": null,
  "step_scores": [
    {
      "step_index": 0,
      "score": 0.96,
      "verdict": "correct",
      "error_type": null,
      "rationale": null
    }
  ],
  "first_error_index": null,
  "explanation": "Verified by PRM sidecar.",
  "verifier_compute": {
    "thinking_tokens": 0,
    "output_tokens": 0,
    "tool_calls": 1,
    "latency_ms": 14,
    "estimated_cost_usd": 0.0
  },
  "metadata": {}
}
```

`verdict` accepts `"correct"`, `"incorrect"`, `"uncertain"`, or `{"error": "<message>"}`.

## Minimal Python Sidecar Example (FastAPI)

```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

@app.post("/verify")
def verify(req: dict):
    # Plug in a PyTorch PRM, ORM, SymPy equivalence check, or Lean tactic runner here.
    return {
        "verdict": "correct",
        "score": 0.90,
        "confidence": 0.85,
        "step_scores": [],
        "first_error_index": None,
        "verifier_compute": {"tool_calls": 1, "latency_ms": 5},
    }
```

Run with: `uvicorn sidecar:app --host 127.0.0.1 --port 8100`.
