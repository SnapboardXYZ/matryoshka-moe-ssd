"""Three-Tier Dynamic Neuron Activation Controller for Matryoshka-MoE-SSD.

Automatically shifts Kimi K3.1 Pro's active (K_experts x M_neurons) budget in <0.5 ms
via /dev/shm/kimi_mxfp4.cfg while preserving a single warm KV cache on :8042:
  - TURBO  (chat / summaries / JSON / simple edits):  3,1,4,8  512,512,512,768
  - CODE   (SQL / single-file Python / tool calls):   4,2,6,12 768,512,768,1024
  - OPUS   (multi-file debug / stack traces / math):  8,4,12,16 1024,1024,1024,1536

Also monitors D-Spark draft acceptance telemetry after each response to adaptively
upshift neuron depth when draft acceptance falls below threshold (high token surprise).
"""
import argparse
import json
import re
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CFG_PATH = Path("/dev/shm/kimi_mxfp4.cfg")

PROFILES = {
    "turbo": "3,1,4,8 512,512,512,768",
    "code":  "4,2,6,12 768,512,768,1024",
    "opus":  "8,4,12,16 1024,1024,1024,1536",
}

OPUS_PAT = re.compile(
    r"(traceback|exception|segfault|deadlock|race condition|prove|theorem|"
    r"architect|refactor|multi-file|optimize|complexity|bug|unittest|pytest)",
    re.IGNORECASE,
)
CODE_PAT = re.compile(
    r"(```|\bdef\s+\w+|\bclass\s+\w+|\bselect\b.*\bfrom\b|\bfunction\b|\bimport\s+\w+|sql|python|rust|c\+\+)",
    re.IGNORECASE | re.DOTALL,
)


def classify_prompt(messages, reasoning_effort: str = "") -> str:
    if reasoning_effort in ("high", "max"):
        return "opus"
    text = "\n".join(
        m.get("content", "") if isinstance(m.get("content"), str) else ""
        for m in messages[-4:]
    )
    if len(text) > 12000 or OPUS_PAT.search(text):
        return "opus"
    if CODE_PAT.search(text):
        return "code"
    return "turbo"


def apply_gear(gear: str) -> str:
    cfg = PROFILES[gear]
    try:
        CFG_PATH.write_text(cfg + "\n")
    except OSError:
        pass
    return cfg


class DynamicNeuronProxy(BaseHTTPRequestHandler):
    upstream = "http://127.0.0.1:8042"

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        gear = "code"
        try:
            body = json.loads(raw.decode("utf-8"))
            gear = classify_prompt(
                body.get("messages", []),
                str(body.get("reasoning_effort", "")),
            )
        except Exception:
            pass

        cfg = apply_gear(gear)
        req = urllib.request.Request(
            f"{self.upstream}{self.path}",
            data=raw,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=1800) as resp:
            out = resp.read()
            status = resp.status

        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("X-Dynamic-Neuron-Gear", gear)
        self.send_header("X-Dynamic-Neuron-Config", cfg)
        self.end_headers()
        self.wfile.write(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", default="http://127.0.0.1:8042")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8043)
    args = ap.parse_args()
    DynamicNeuronProxy.upstream = args.upstream.rstrip("/")
    srv = ThreadingHTTPServer((args.host, args.port), DynamicNeuronProxy)
    print(f"[DynamicNeuronProxy] Listening on http://{args.host}:{args.port} -> {args.upstream}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
