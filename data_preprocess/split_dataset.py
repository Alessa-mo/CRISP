#!/usr/bin/env python3
"""Shuffle a JSONL file and split it into a train file and a test file."""
import json
import random
import argparse


def parse_args():
    p = argparse.ArgumentParser(description="Split a JSONL dataset into 80/20 train/test.")
    p.add_argument("--input", required=True, help="Input JSONL.")
    p.add_argument("--train", required=True, help="Output train JSONL (80%).")
    p.add_argument("--test", required=True, help="Output test JSONL (20%).")
    p.add_argument("--seed", type=int, default=42, help="Shuffle random seed.")
    p.add_argument("--ratio", type=float, default=0.8, help="Train split ratio.")
    return p.parse_args()


def main():
    args = parse_args()

    print(f"reading {args.input} ...")
    data_lines = []
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data_lines.append(line)
    print(f"total records: {len(data_lines)}")

    random.seed(args.seed)
    random.shuffle(data_lines)

    split_idx = int(len(data_lines) * args.ratio)
    train_data = data_lines[:split_idx]
    test_data = data_lines[split_idx:]
    print(f"train: {len(train_data)}  test: {len(test_data)}")

    with open(args.train, "w", encoding="utf-8") as f:
        for line in train_data:
            f.write(line + "\n")
    with open(args.test, "w", encoding="utf-8") as f:
        for line in test_data:
            f.write(line + "\n")
    print("done")


if __name__ == "__main__":
    main()
