# Data Preprocessing

Scripts for building the 4-field RL JSONL splits under [`../data/`](../data/) from BrowseComp and the pure-text subset of HLE-Verified. Pre-built 80/20 splits are already included in `../data/`.

## Directory Layout

```text
data_preprocess/
├── HLE-Verified_preprocess/
│   ├── download_to_jsonl.py     # download & merge parquet shards
│   ├── filter_text_only.py      # keep text-only records
│   ├── convert_to_rl.py         # convert to RL format
│   └── hle_rl_template.json     # prompt template
├── browse_comp_preprocess/
│   ├── download_to_jsonl.py     # download & decrypt parquet
│   ├── convert_to_rl.py         # convert to RL format
│   └── browse_comp_rl_template.json
└── split_dataset.py             # train/test splitter
```

## Dependencies

```bash
pip install pandas pyarrow huggingface_hub
```

## Output Record Schema

```json
{"query": "...", "src": ["..."], "ground_truth": "...", "data_id": "..."}
```

## HLE-Verified

Set `REPO_ID` at the top of `HLE-Verified_preprocess/download_to_jsonl.py` before running:

```bash
python HLE-Verified_preprocess/download_to_jsonl.py

python HLE-Verified_preprocess/filter_text_only.py \
  --input  ./HLE-Verified/jsonl/HLE-Verified-all.jsonl \
  --output ./hle_verified.jsonl

python HLE-Verified_preprocess/convert_to_rl.py \
  --input  ./hle_verified.jsonl \
  --output ./hle_verified_rl.jsonl

python split_dataset.py \
  --input  ./hle_verified_rl.jsonl \
  --train  ../data/train/hle_verified_train.jsonl \
  --test   ../data/test/hle_verified_test.jsonl \
  --seed   42 --ratio 0.8
```


- `filter_text_only.py` drops records whose inner `json` field has a non-empty `image` value.

## BrowseComp

Set `REPO_ID` at the top of `browse_comp_preprocess/download_to_jsonl.py` before running. The source `problem` and `answer` fields are base64 + XOR encrypted with each row's `canary` key; `download_to_jsonl.py` decrypts them into plain text.

```bash
python browse_comp_preprocess/download_to_jsonl.py

python browse_comp_preprocess/convert_to_rl.py \
  --input  ./browse_comp/browse_comp.jsonl \
  --output ./browse_comp_rl.jsonl \
  --seed   42

python split_dataset.py \
  --input  ./browse_comp_rl.jsonl \
  --train  ../data/train/browse_comp_train.jsonl \
  --test   ../data/test/browse_comp_test.jsonl \
  --seed   42 --ratio 0.8
```

- `data_id` = `"bc_" + sha1(query)[:16]`.
- Pass `--no-shuffle` to `convert_to_rl.py` to preserve input order.
