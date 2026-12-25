"""Measure Korean roleplay on the local Ollama server from docs/ollama-4b.md."""

import json
import os
import subprocess
from http.client import HTTPConnection
from pathlib import Path
from statistics import median
from time import perf_counter_ns


HOST = "127.0.0.1:11435"
MODEL = "qwen3.5:4b"
FIXTURE = Path(__file__).parent / "fixtures" / "roleplay_ko.json"


def chat(messages, context, seed):
    body = json.dumps({
        "model": MODEL,
        "messages": messages,
        "stream": True,
        "think": False,
        "options": {
            "num_ctx": context,
            "num_predict": 256,
            "temperature": 0.7,
            "seed": seed,
        },
    }).encode("utf-8")
    connection = HTTPConnection(HOST, timeout=120)
    first_ms = None
    parts = []
    try:
        start = perf_counter_ns()
        connection.request("POST", "/api/chat", body, {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Ollama HTTP {response.status}: {response.read().decode()}")
        for line in response:
            chunk = json.loads(line)
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            text = chunk["message"]["content"]
            if first_ms is None and text.strip():
                first_ms = (perf_counter_ns() - start) / 1e6
            parts.append(text)
            if chunk["done"]:
                break
        else:
            raise RuntimeError("Ollama stream ended before done")
    finally:
        connection.close()

    if first_ms is None or chunk.get("done_reason") != "stop":
        raise RuntimeError(f"Empty or incomplete response: {chunk.get('done_reason')}")
    duration = chunk["eval_duration"]
    return {
        "first_ms": round(first_ms, 2),
        "tokens_s": round(chunk["eval_count"] * 1e9 / duration, 2) if duration else None,
        "load_ms": round(chunk["load_duration"] / 1e6, 2),
        "prompt_tokens": chunk["prompt_eval_count"],
        "output_tokens": chunk["eval_count"],
        "text": "".join(parts),
    }


def main():
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    system = {"role": "system", "content": fixture["system"]}
    for context in (4096, 8192):
        warmup = chat([{"role": "user", "content": "안녕이라고만 답해."}], context, 0)
        print(context, "warmup", warmup, flush=True)
        subprocess.run(["ollama", "ps"], env={**os.environ, "OLLAMA_HOST": HOST}, check=True)

        samples = []
        for seed in range(1, 6):
            for scene in fixture["scenes"]:
                result = chat([system, *scene["messages"]], context, seed)
                sample = {"context": context, "scene": scene["id"], "seed": seed, **result}
                samples.append(sample)
                print(json.dumps(sample, ensure_ascii=False), flush=True)

        for name in [scene["id"] for scene in fixture["scenes"]] + ["all"]:
            group = [s for s in samples if name == "all" or s["scene"] == name]
            first = median(s["first_ms"] for s in group)
            speeds = [s["tokens_s"] for s in group if s["tokens_s"] is not None]
            speed = median(speeds) if speeds else "N/A"
            print(f"{context} {name} median: {first} ms, {speed} tokens/s")


if __name__ == "__main__":
    main()
