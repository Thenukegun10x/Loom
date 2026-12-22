#!/usr/bin/env python3
"""Thin tokenizer wrapper around the pure-C++ loom_run.exe (zero Python inside Loom!)."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def _load_tokenizer(model_dir: Path):
    tok_json = model_dir / "tokenizer.json"
    try:
        from tokenizers import Tokenizer
        return ("tokenizers", Tokenizer.from_file(str(tok_json)))
    except ImportError:
        from transformers import AutoTokenizer
        return ("transformers", AutoTokenizer.from_pretrained(str(model_dir)))


def _encode(kind: str, tok, text: str) -> list[int]:
    if kind == "tokenizers":
        return list(tok.encode(text).ids)
    return list(tok.encode(text, add_special_tokens=True))


def _decode(kind: str, tok, ids: list[int]) -> str:
    if kind == "tokenizers":
        return tok.decode(ids, skip_special_tokens=False)
    return tok.decode(ids, skip_special_tokens=False)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("MiniCPM5-Raw"))
    parser.add_argument("--exe", type=Path, default=Path("build/windows-release/loom_run.exe"))
    parser.add_argument("--prompt", type=str, default="The capital of France is")
    parser.add_argument("--max-new", type=int, default=48)
    parser.add_argument("--max-seq", type=int, default=2048)
    args = parser.parse_args()

    kind, tok = _load_tokenizer(args.model)
    ids = _encode(kind, tok, args.prompt)
    # Prepend BOS=0 if not already present (MiniCPM5-Raw config bos_token_id=0).
    if not ids or ids[0] != 0:
        ids = [0] + ids
    ids_csv = ",".join(str(x) for x in ids)
    print(f"Prompt ({len(ids)} tokens): {args.prompt!r}")

    proc = subprocess.run(
        [str(args.exe), "--model", str(args.model), "--prompt-ids", ids_csv,
         "--max-new", str(args.max_new), "--max-seq", str(args.max_seq)],
        check=True,
        text=True,
        capture_output=True,
    )
    sys.stderr.write(proc.stderr)
    gen_ids: list[int] = []
    for line in proc.stdout.splitlines():
        if line.startswith("GENERATED_IDS:"):
            raw = line.split(":", 1)[1].strip()
            if raw:
                gen_ids = [int(x) for x in raw.split(",")]
    print(f"Output ({len(gen_ids)} tokens):\n{args.prompt}{_decode(kind, tok, gen_ids)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
