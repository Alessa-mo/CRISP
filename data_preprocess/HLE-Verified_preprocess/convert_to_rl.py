#!/usr/bin/env python3
"""Convert hle_verified.jsonl -> hle_verified_rl.jsonl.

Each output record has 4 fields:
    query        = record["question"]
    src          = [system_prompt + user_prefix + query + user_suffix]
    ground_truth = record["answer"]
    data_id      = "hle_" + record["id"]

The src template is loaded from hle_rl_template.json in this directory.
"""
import os
import json
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(HERE, "hle_rl_template.json")


def load_template() -> dict:
    with open(TEMPLATE, encoding="utf-8") as f:
        return json.load(f)


def build_src(tpl: dict, question: str) -> str:
    return (
        tpl["system_prompt"]
        + tpl["user_prefix"]
        + question
        + tpl["user_suffix"]
    )


def to_rl(record: dict, tpl: dict) -> dict:
    question = record["question"]
    return {
        "query": question,
        "src": [build_src(tpl, question)],
        "ground_truth": record["answer"],
        "data_id": "hle_" + record["id"],
    }


def parse_args():
    p = argparse.ArgumentParser(description="Convert HLE text-only JSONL to RL samples.")
    p.add_argument("--input", required=True, help="Text-only HLE JSONL (hle_verified.jsonl).")
    p.add_argument("--output", required=True, help="Output RL-format JSONL.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    tpl = load_template()
    n = 0
    with open(args.input, encoding="utf-8") as fin, open(args.output, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            rl = to_rl(record, tpl)
            fout.write(json.dumps(rl, ensure_ascii=False) + "\n")
            n += 1
    print(f"converted {n} records -> {args.output}")


if __name__ == "__main__":
    main()
