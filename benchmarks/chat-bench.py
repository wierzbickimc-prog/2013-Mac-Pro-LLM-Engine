#!/usr/bin/env python3
"""Time a chat prompt against a fresh llama-server.

Usage: chat-bench.py --server BIN --model GGUF --messages JSON --out DIR --private DIR
                     [--max-tokens N] [--repetitions N] -- SERVER_FLAGS...

Greedy sampling. Writes timings, draft statistics and reply hashes to OUT/trials.jsonl.
Reply text goes only to PRIVATE (prompts and replies may be confidential).
"""
import argparse
import hashlib
import json
import os
import pathlib
import socket
import subprocess
import threading
import time
import urllib.request


def post(port, path, body, timeout):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--messages", required=True)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--private", required=True, type=pathlib.Path)
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--repetitions", type=int, default=2)
    ap.add_argument("--context", type=int, default=16384)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("flags", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    flags = a.flags[1:] if a.flags[:1] == ["--"] else a.flags

    messages = json.load(open(a.messages))
    if isinstance(messages, dict):
        messages = messages["messages"]
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    a.out.mkdir(parents=True, exist_ok=False)
    a.private.mkdir(parents=True, exist_ok=True)
    os.chmod(a.private, 0o700)
    cmd = [a.server, "-m", a.model, "--host", "127.0.0.1", "--port", str(port), "--parallel", "1",
           "--ctx-size", str(a.context), "--no-webui", "--fit", "off", *flags]
    (a.out / "command.json").write_text(json.dumps(cmd, indent=1) + "\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_ARG_")}
    cards = sorted(pathlib.Path("/sys/class/drm").glob("card[0-9]*/device/mem_info_vram_used"))
    peak = {str(c.parent.resolve().name): 0 for c in cards}
    stop = threading.Event()

    def sample_vram():
        while not stop.is_set():
            for c in cards:
                try:
                    v = int(c.read_text())
                except OSError:
                    continue
                k = str(c.parent.resolve().name)
                peak[k] = max(peak[k], v)
            time.sleep(0.2)

    threading.Thread(target=sample_vram, daemon=True).start()
    with (a.out / "server.log").open("w") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.time() + a.timeout
            while time.time() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited {proc.returncode}")
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
                    break
                except Exception:
                    time.sleep(1)
            body = {"messages": [{"role": "user", "content": "Say hello in one sentence."}], "max_tokens": 32,
                    "temperature": 0, "cache_prompt": False}
            post(port, "/v1/chat/completions", body, a.timeout)  # warmup
            with (a.out / "trials.jsonl").open("w") as trials:
                for i in range(a.repetitions):
                    body = {"messages": messages, "max_tokens": a.max_tokens, "temperature": 0, "top_k": 1,
                            "cache_prompt": False}
                    t0 = time.time()
                    r = post(port, "/v1/chat/completions", body, a.timeout)
                    wall = time.time() - t0
                    msg = r["choices"][0]["message"]
                    text = (msg.get("reasoning_content") or "") + "\n<<answer>>\n" + (msg.get("content") or "")
                    (a.private / f"{a.out.name}-rep{i + 1}.txt").write_text(text)
                    trials.write(json.dumps({
                        "repetition": i + 1, "wall_seconds": wall, "finish_reason": r["choices"][0].get("finish_reason"),
                        "usage": r.get("usage"), "timings": r.get("timings"),
                        "reply_sha256": hashlib.sha256(text.encode()).hexdigest(),
                    }) + "\n")
        finally:
            stop.set()
            (a.out / "vram.json").write_text(json.dumps({k: round(v / 2**30, 3) for k, v in peak.items()}) + "\n")
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    main()
