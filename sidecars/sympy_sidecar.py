#!/usr/bin/env python3
"""
KAHOLA Reference Symbolic/Math HTTP Sidecar (protocol_version = "1").

Uses Python's standard library only (no FastAPI/uvicorn required) and
automatically upgrades to `sympy` if installed for richer symbolic checks.

Run:
    python3 sidecars/sympy_sidecar.py --host 127.0.0.1 --port 8100

Then point KAHOLA's HttpSidecarVerifier at `http://127.0.0.1:8100/verify`.
"""

from __future__ import annotations

import argparse
import ast
import json
import operator
import re
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

try:
    import sympy as sp  # type: ignore

    HAS_SYMPY = True
except ImportError:
    sp = None
    HAS_SYMPY = False

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_EQ_RE = re.compile(r"([\-0-9\.\(\)\s\+\-\*/\^]+?)\s*=\s*([\-0-9\.\s]+)")


def safe_eval_expr(expr: str) -> float | None:
    """Safely evaluate basic arithmetic without Python eval()."""
    cleaned = expr.replace("^", "**").strip()
    if not cleaned:
        return None
    if HAS_SYMPY:
        try:
            val = sp.sympify(cleaned)
            return float(val.evalf())
        except Exception:
            return None

    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError:
        return None

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
            if isinstance(node.op, ast.Pow):
                right = _eval(node.right)
                if abs(right) > 100:
                    raise ValueError("exponent too large")
                return float(_SAFE_OPS[type(node.op)](_eval(node.left), right))
            return float(_SAFE_OPS[type(node.op)](_eval(node.left), _eval(node.right)))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
            return float(_SAFE_OPS[type(node.op)](_eval(node.operand)))
        raise ValueError("unsupported AST node")

    try:
        return _eval(tree)
    except Exception:
        return None


def verify_payload(req: dict[str, Any]) -> dict[str, Any]:
    """Core protocol v1 verification function (pure, testable without HTTP)."""
    started = time.perf_counter()
    traj = req.get("trajectory", {})
    steps = traj.get("steps") or []
    step_scores = []
    first_error_index = None
    checked = 0
    last_rhs: float | None = None

    for step in steps:
        idx = int(step.get("step_index", len(step_scores)))
        text = str(step.get("text", ""))
        step_bad = False
        step_checked = False
        rationale = None

        for lhs_s, rhs_s in _EQ_RE.findall(text):
            lhs = safe_eval_expr(lhs_s)
            rhs = safe_eval_expr(rhs_s)
            if lhs is None or rhs is None:
                continue
            step_checked = True
            checked += 1
            last_rhs = rhs
            if abs(lhs - rhs) > 1e-6:
                step_bad = True
                rationale = f"Symbolic mismatch: {lhs_s.strip()} = {lhs}, claimed {rhs}"
                if first_error_index is None:
                    first_error_index = idx

        if step_bad:
            step_scores.append(
                {
                    "step_index": idx,
                    "score": 0.05,
                    "verdict": "incorrect",
                    "error_type": "symbolic_mismatch",
                    "rationale": rationale,
                }
            )
        elif step_checked:
            step_scores.append(
                {
                    "step_index": idx,
                    "score": 0.97,
                    "verdict": "correct",
                    "error_type": None,
                    "rationale": None,
                }
            )
        else:
            step_scores.append(
                {
                    "step_index": idx,
                    "score": 0.70,
                    "verdict": "uncertain",
                    "error_type": None,
                    "rationale": None,
                }
            )

    extracted = traj.get("extracted_answer")
    extracted_num = safe_eval_expr(str(extracted)) if extracted is not None else None
    answer_mismatch = (
        extracted_num is not None
        and last_rhs is not None
        and abs(extracted_num - last_rhs) > 1e-6
    )

    if first_error_index is not None:
        verdict, score, conf, err_type = "incorrect", 0.05, 0.96, "symbolic_mismatch"
        explanation = f"Symbolic/arithmetic mismatch detected at step {first_error_index}."
    elif answer_mismatch:
        verdict, score, conf, err_type = "incorrect", 0.12, 0.90, "answer_trace_mismatch"
        explanation = "Final extracted answer disagrees with last equation value."
    elif checked > 0:
        verdict, score, conf, err_type = "correct", 0.96, 0.92, None
        explanation = f"All {checked} checked equation(s) hold."
    else:
        verdict, score, conf, err_type = "uncertain", 0.50, 0.40, "no_verifiable_equations"
        explanation = "No verifiable symbolic equations found."

    elapsed_ms = int((time.perf_counter() - started) * 1000)
    return {
        "verdict": verdict,
        "score": score,
        "confidence": conf,
        "critique": explanation if verdict == "incorrect" else None,
        "error_type": err_type,
        "step_scores": step_scores,
        "first_error_index": first_error_index,
        "explanation": explanation,
        "verifier_compute": {
            "thinking_tokens": 0,
            "output_tokens": 0,
            "tool_calls": checked,
            "latency_ms": elapsed_ms,
            "estimated_cost_usd": 0.0,
        },
        "metadata": {"backend": "sympy" if HAS_SYMPY else "stdlib_ast"},
    }


class SidecarHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/verify":
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
            resp = verify_payload(payload)
            body = json.dumps(resp).encode("utf-8")
            self.send_response(200)
        except Exception as exc:
            body = json.dumps({"error": str(exc)}).encode("utf-8")
            self.send_response(400)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        return


def main() -> None:
    parser = argparse.ArgumentParser(description="KAHOLA symbolic/math HTTP sidecar")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8100)
    args = parser.parse_args()
    server = HTTPServer((args.host, args.port), SidecarHandler)
    backend = "sympy" if HAS_SYMPY else "stdlib_ast"
    print(f"KAHOLA sidecar ({backend}) listening on http://{args.host}:{args.port}/verify")
    server.serve_forever()


if __name__ == "__main__":
    main()
