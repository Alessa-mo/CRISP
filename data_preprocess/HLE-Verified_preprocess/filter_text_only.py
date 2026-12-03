#!/usr/bin/env python3
"""Keep only text-only records from HLE-Verified-all.jsonl.

A record is treated as image-bearing when its inner `json` field parses to an
object with a non-empty `image` key. Such records are dropped; the rest are
written out in the original order.
"""
import argparse
import json


def has_image(record: dict) -> bool:
    """Return True if the record contains an image (i.e. a non-text question)."""
    try:
        inner = json.loads(record["json"])
    except (KeyError, json.JSONDecodeError):
        return False
    img = inner.get("image")
    return bool(img) and img not in (None, "", "None")


def parse_args():
    p = argparse.ArgumentParser(description="Keep only text-only HLE questions.")
    p.add_argument("--input", required=True, help="Merged HLE JSONL (HLE-Verified-all.jsonl).")
    p.add_argument("--output", required=True, help="Output text-only JSONL.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    kept = removed = 0
    with open(args.input, encoding="utf-8") as fin, open(args.output, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if has_image(record):
                removed += 1
                continue
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            kept += 1
    print(f"kept={kept} removed={removed} total={kept + removed}")


if __name__ == "__main__":
    main()
