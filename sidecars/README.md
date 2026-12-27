# KAHOLA Python Sidecars

KAHOLA keeps its core harness lightweight in Rust and connects to Python-only ML or symbolic tools over the versioned JSON-over-HTTP contract documented in [docs/sidecar_protocol.md](../docs/sidecar_protocol.md).

## Included Sidecars

### 1. `sympy_sidecar.py` (Ready to Run)
- Uses Python's standard library only (`ast` safe arithmetic evaluator); automatically upgrades to **`sympy`** when installed.
- Start it:
  ```bash
  python3 sidecars/sympy_sidecar.py --host 127.0.0.1 --port 8100
  ```
- Point a KAHOLA config at it:
  ```toml
  [[verifiers]]
  kind = "http_sidecar"
  id = "sympy_sidecar"
  base_url = "http://127.0.0.1:8100"
  path = "/verify"
  ```

### 2. `prm_sidecar_template.py` (Hugging Face / PyTorch PRM & ORM Template)
- Wire up any PyTorch PRM/ORM checkpoint (e.g., `Qwen2.5-Math-PRM-7B`, Granite Math PRM, custom trained checkpoints) by implementing `score_steps()`.
- Run with:
  ```bash
  uvicorn sidecars.prm_sidecar_template:app --host 127.0.0.1 --port 8101
  ```
