#!/usr/bin/env python3
"""Download the browse_comp dataset from HuggingFace and export it to JSONL.

The source `problem` and `answer` fields are base64 + XOR encrypted with the
per-row `canary` field as the key; this script decrypts them and writes plain
text. Set REPO_ID before running.

Output fields per row: problem, answer, problem_topic.
"""
import os
import glob
import json
import base64
import hashlib

import pandas as pd
from huggingface_hub import snapshot_download

REPO_ID = "<HF_BROWSE_COMP_REPO_ID>"
LOCAL_DIR = "./browse_comp"
DATA_DIR = os.path.join(LOCAL_DIR, "data")
OUT = os.path.join(LOCAL_DIR, "browse_comp.jsonl")


def derive_key(password: str, length: int) -> bytes:
    """Derive a fixed-length key from the password using SHA256."""
    hasher = hashlib.sha256()
    hasher.update(password.encode())
    key = hasher.digest()
    return key * (length // len(key)) + key[: length % len(key)]


def decrypt(ciphertext_b64: str, password: str) -> str:
    """Decrypt base64-encoded XOR ciphertext."""
    encrypted = base64.b64decode(ciphertext_b64)
    key = derive_key(password, len(encrypted))
    decrypted = bytes(a ^ b for a, b in zip(encrypted, key))
    return decrypted.decode()


def download() -> None:
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=LOCAL_DIR,
        allow_patterns=["data/*.parquet"],
    )
    print(f"downloaded parquet to {DATA_DIR}")


def convert() -> None:
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*.parquet")))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

    n = 0
    with open(OUT, "w", encoding="utf-8") as fout:
        for row in df.to_dict(orient="records"):
            canary = row["canary"]
            record = {
                "problem": decrypt(row["problem"], canary),
                "answer": decrypt(row["answer"], canary),
                "problem_topic": row["problem_topic"],
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            n += 1
    print(f"converted {n} rows -> {OUT}")


def main() -> None:
    download()
    convert()


if __name__ == "__main__":
    main()
