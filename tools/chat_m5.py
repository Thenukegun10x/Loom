#!/usr/bin/env python3
"""Thin wrapper around the pure-C++ loom_run.exe (tokenizer + sampler in C++!)."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("MiniCPM5-Raw"))
    parser.add_argument("--exe", type=Path, default=Path("build/windows-release/loom_run.exe"))
    parser.add_argument("--prompt", type=str, default="The capital of France is")
    parser.add_argument("--max-new", type=int, default=48)
    parser.add_argument("--max-seq", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--min-p", type=float, default=None)
    parser.add_argument("--repeat-penalty", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cmd = [
        str(args.exe), "--model", str(args.model),
        "--prompt", args.prompt,
        "--max-new", str(args.max_new), "--max-seq", str(args.max_seq),
    ]
    for flag, value in (
        ("--temperature", args.temperature),
        ("--top-k", args.top_k),
        ("--top-p", args.top_p),
        ("--min-p", args.min_p),
        ("--repeat-penalty", args.repeat_penalty),
        ("--seed", args.seed),
    ):
        if value is not None:
            cmd += [flag, str(value)]

    proc = subprocess.run(cmd, text=True, capture_output=True, check=True)
    sys.stderr.write(proc.stderr)

    gen_ids: list[int] = []
    for line in proc.stdout.splitlines():
        if line.startswith("GENERATED_IDS:"):
            raw = line.split(":", 1)[1].strip()
            if raw:
                gen_ids = [int(x) for x in raw.split(",")]

    gen_text = ""
    marker = "GENERATED_TEXT:"
    idx = proc.stdout.find(marker)
    if idx >= 0:
        gen_text = proc.stdout[idx + len(marker):]
        if gen_text.endswith("\n"):
            gen_text = gen_text[:-1]
    prompt_tok = re.search(r"tokenized --prompt: (\d+) ids", proc.stderr)
    prompt_desc = f"{prompt_tok.group(1)} tokens" if prompt_tok else f"{len(args.prompt)} chars"
    print(f"Prompt ({prompt_desc})\nOutput ({len(gen_ids)} tokens):\n{args.prompt}{gen_text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
