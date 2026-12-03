#!/usr/bin/env python3
"""Convert browse_comp.jsonl -> browse_comp RL samples.

Each output record has 4 fields:
    query        = record["problem"]
    src          = [system_prompt + user_prefix + query + user_suffix]
    ground_truth = record["answer"]
    data_id      = "bc_" + sha1(query)[:16]

The src template is loaded from browse_comp_rl_template.json in this directory.
"""
import os
import json
import random
import hashlib
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(HERE, "browse_comp_rl_template.json")


def load_template() -> dict:
    with open(TEMPLATE, encoding="utf-8") as f:
        return json.load(f)


def build_src(tpl: dict, question: str) -> str:
    return tpl["system_prompt"] + tpl["user_prefix"] + question + tpl["user_suffix"]


def make_data_id(question: str) -> str:
    digest = hashlib.sha1(question.encode("utf-8")).hexdigest()[:16]
    return "bc_" + digest


def to_rl(record: dict, tpl: dict) -> dict:
    question = record["problem"]
    return {
        "query": question,
        "src": [build_src(tpl, question)],
        "ground_truth": record["answer"],
        "data_id": make_data_id(question),
    }


def parse_args():
    ap = argparse.ArgumentParser(description="Convert browse_comp JSONL to RL samples.")
    ap.add_argument("--input", required=True, help="Decrypted source JSONL (browse_comp.jsonl).")
    ap.add_argument("--output", required=True, help="Output JSONL.")
    ap.add_argument("--seed", type=int, default=42, help="Shuffle random seed.")
    ap.add_argument("--no-shuffle", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    tpl = load_template()

    rows = [json.loads(l) for l in open(args.input, encoding="utf-8") if l.strip()]
    out = [to_rl(r, tpl) for r in rows]

    if not args.no_shuffle:
        random.seed(args.seed)
        random.shuffle(out)

    with open(args.output, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"converted {len(out)} rows -> {args.output}")


if __name__ == "__main__":
    main()
