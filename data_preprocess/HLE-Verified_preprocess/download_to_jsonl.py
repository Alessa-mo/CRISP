#!/usr/bin/env python3
"""Download the HLE-Verified dataset from HuggingFace and export it to JSONL.

The dataset is stored as parquet shards named `<subset>.partNN.parquet`. This
script downloads all shards, merges the parts of each subset into one JSONL, and
also writes a single JSONL merging every subset. Set REPO_ID before running.
"""
import os
import re
import glob
from collections import defaultdict

import pandas as pd
from huggingface_hub import snapshot_download

REPO_ID = "<HF_HLE_VERIFIED_REPO_ID>"
LOCAL_DIR = "./HLE-Verified"
DATA_DIR = os.path.join(LOCAL_DIR, "data")
JSONL_DIR = os.path.join(LOCAL_DIR, "jsonl")


def download() -> None:
    """Download all parquet data shards."""
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=LOCAL_DIR,
        allow_patterns=["data/*.parquet"],
    )
    print(f"downloaded parquet files to {DATA_DIR}")


def convert() -> None:
    """Merge parquet shards per subset to JSONL, plus a merged-all JSONL."""
    os.makedirs(JSONL_DIR, exist_ok=True)

    files = sorted(glob.glob(os.path.join(DATA_DIR, "*.parquet")))
    # Group by subset name (strip the .partNN.parquet suffix).
    groups = defaultdict(list)
    for f in files:
        subset = re.sub(r"\.part\d+\.parquet$", "", os.path.basename(f))
        groups[subset].append(f)

    all_frames = []
    for subset, parts in sorted(groups.items()):
        df = pd.concat([pd.read_parquet(p) for p in sorted(parts)], ignore_index=True)
        all_frames.append(df)
        out = os.path.join(JSONL_DIR, f"{subset}.jsonl")
        df.to_json(out, orient="records", lines=True, force_ascii=False)
        print(f"{subset}: {len(df)} rows -> {out}")

    full = pd.concat(all_frames, ignore_index=True)
    out_all = os.path.join(JSONL_DIR, "HLE-Verified-all.jsonl")
    full.to_json(out_all, orient="records", lines=True, force_ascii=False)
    print(f"ALL: {len(full)} rows -> {out_all}")


def main() -> None:
    download()
    convert()


if __name__ == "__main__":
    main()
