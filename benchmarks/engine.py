#!/usr/bin/env python3
"""Run fixed-token prefill and decode trials against an isolated llama-server."""

import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import socket
import subprocess
import threading
import time
import urllib.request


def request(port, path, body=None, timeout=10):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=timeout)


def wait_for_server(port, process, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"llama-server exited with status {process.returncode}")
        try:
            with request(port, "/health", timeout=2):
                return
        except OSError:
            time.sleep(0.25)
    raise TimeoutError("llama-server did not become ready")


def fixture(port, length, seed):
    rng = random.Random(seed)
    verbs = ("compare", "measure", "summarize", "record", "check", "estimate", "explain")
    subjects = ("latency", "memory", "bandwidth", "temperature", "spacing", "time", "capacity")
    templates = (
        "Trial {index}: {verb} the {subject} and explain what changed.",
        "Observation {index}: {subject} changed from {start} to {end} between samples.",
        "For sample {index}, {verb} the observed {subject} before comparing conditions.",
        "The projected {subject} was {start}; the measured result was {end}.",
    )
    lines = [
        rng.choice(templates).format(
            index=i, verb=rng.choice(verbs), subject=rng.choice(subjects),
            start=rng.randint(1, 100), end=rng.randint(1, 100),
        )
        for i in range(length)
    ]
    with request(port, "/tokenize", {"content": "\n".join(lines), "add_special": True}) as response:
        tokens = json.load(response)["tokens"]
    if len(tokens) < length:
        raise RuntimeError("Fixture did not tokenize to the requested length")
    return tokens[:length]


def complete(port, tokens, count, timeout):
    first_token = None
    output = []
    output_tokens = []
    final = None
    payload = {
        "prompt": tokens,
        "n_predict": count,
        "temperature": 0,
        "seed": 42,
        "stream": True,
        "ignore_eos": True,
        "cache_prompt": False,
        "return_tokens": True,
    }
    start = time.monotonic()
    with request(port, "/completion", payload, timeout=timeout) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(str(event["error"]))
            content = event.get("content", "")
            if event.get("tokens") or content:
                if first_token is None:
                    first_token = time.monotonic() - start
                output.append(content)
                output_tokens.extend(event.get("tokens") or [])
            if event.get("stop"):
                final = event
    if final is None or first_token is None or "timings" not in final:
        raise RuntimeError("Incomplete completion stream")
    timings = final["timings"]
    if timings["prompt_n"] != len(tokens) or timings["predicted_n"] != count:
        raise RuntimeError(f"Unexpected prompt/decode lengths: {timings}")
    return {
        "timings": timings,
        "first_token_seconds": first_token,
        "wall_seconds": time.monotonic() - start,
        "prompt_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
        "output_sha256": hashlib.sha256("".join(output).encode()).hexdigest(),
        "generated_token_ids": output_tokens,
        "stop_type": final.get("stop_type"),
    }


@contextlib.contextmanager
def sample_vram():
    paths = sorted(Path("/sys/bus/pci/devices").glob("*/mem_info_vram_used"))
    stop = threading.Event()
    report = {"initial_bytes": {}, "peak_bytes": {}}

    def sample(initial=False):
        for path in paths:
            try:
                value = int(path.read_text())
            except OSError:
                continue
            adapter = path.parent.name
            if initial:
                report["initial_bytes"][adapter] = value
            report["peak_bytes"][adapter] = max(value, report["peak_bytes"].get(adapter, 0))

    def monitor():
        while not stop.wait(0.1):
            sample()

    sample(initial=True)
    thread = threading.Thread(target=monitor)
    thread.start()
    try:
        yield report
    finally:
        stop.set()
        thread.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-sha256")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompts", type=int, nargs="+", default=[512, 2048])
    parser.add_argument("--decode", type=int, default=128)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--warmup-decode", type=int, default=32)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("server_flags", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if min(*args.prompts, args.decode, args.repetitions, args.warmup_decode, args.context, args.timeout) <= 0:
        parser.error("Prompt, decode, repetition, context and timeout values must be positive")
    if max(max(args.prompts) + args.decode, 256 + args.warmup_decode) >= args.context:
        parser.error("Prompt plus decode must fit in the allocated context")
    model = args.model.resolve(strict=True)
    server = args.server.resolve(strict=True)
    flags = args.server_flags
    if flags and flags[0] == "--":
        flags = flags[1:]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [
        str(server), "--model", str(model), "--host", "127.0.0.1", "--port", str(port),
        "--parallel", "1", "--ctx-size", str(args.context), "--no-webui", "--fit", "off",
        *flags,
    ]
    env = {key: value for key, value in os.environ.items() if not key.startswith("LLAMA_ARG_")}
    version = subprocess.run([server, "--version"], env=env, capture_output=True, text=True, check=True)
    metadata = {
        "command": command,
        "version": (version.stdout + version.stderr).strip(),
        "kernel": platform.release(),
        "model_bytes": model.stat().st_size,
        "model_sha256": args.model_sha256,
        "prompts": args.prompts,
        "decode": args.decode,
        "repetitions": args.repetitions,
        "warmup_decode": args.warmup_decode,
        "backend_environment": {
            key: value for key, value in env.items()
            if key.startswith(("GGML_VK_", "RADV_")) or key in {"VK_DRIVER_FILES", "VK_ICD_FILENAMES"}
        },
    }
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "server.log").open("w") as server_log, \
            (args.out / "trials.jsonl").open("w", buffering=1) as trials, sample_vram() as vram:
        process = subprocess.Popen(command, env=env, stdout=server_log, stderr=subprocess.STDOUT)
        try:
            wait_for_server(port, process, args.timeout)
            warmup = complete(port, fixture(port, 256, 0), args.warmup_decode, args.timeout)
            print(json.dumps({"kind": "warmup", **warmup}), file=trials)
            for i in range(args.repetitions):
                for length in args.prompts:
                    result = complete(port, fixture(port, length, i + 1), args.decode, args.timeout)
                    row = {"kind": "measurement", "repetition": i + 1, **result}
                    print(json.dumps(row), file=trials)
                    print(json.dumps(row), flush=True)
            metadata["status"] = "complete"
        except BaseException as error:
            metadata.update(status="failed", error=str(error))
            raise
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            metadata["vram"] = vram
            (args.out / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
