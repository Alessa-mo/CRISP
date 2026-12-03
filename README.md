# CRISP: Critical Step Perception for Training Efficient Deep Search Agents

[![arXiv](https://img.shields.io/badge/arXiv-2608.01867-b31b1b.svg)](https://arxiv.org/abs/2608.01867)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-crisp--recognizer-yellow)](https://huggingface.co/caccccc/crisp-recognizer)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)

Official code and resources for **CRISP: Critical Step Perception for Training Efficient Deep Search Agents**.

![CRISP](framework.png)

## Pre-trained Recognizer

The trained critical-step recognizer is available on Hugging Face:

- **Model:** [`https://huggingface.co/caccccc/crisp-recognizer`](https://huggingface.co/caccccc/crisp-recognizer)

For inference, format candidate trajectories using `System_prompt` and `Input_prompt` in [`train/BEI/prompt.py`](train/BEI/prompt.py) (see `format_full_trajectory` in [`train/BEI/build_sft_data.py`](train/BEI/build_sft_data.py)), and parse the predicted step indices from the `[Step Summary]\nCritical Steps: [...]` section of the output.

## Repository Layout

```text
.
├── data/                     # RL train/test splits (JSONL)
│   ├── train/
│   │   ├── browse_comp_train.jsonl
│   │   └── hle_verified_train.jsonl
│   └── test/
│       ├── browse_comp_test.jsonl
│       └── hle_verified_test.jsonl
├── data_preprocess/          # Dataset preprocessing scripts
│   ├── HLE-Verified_preprocess/
│   ├── browse_comp_preprocess/
│   └── split_dataset.py
└── train/                    # BEI annotation & recognizer SFT
    ├── BEI/
    └── sft/
```

- [`data_preprocess/README.md`](data_preprocess/README.md) — Preprocessing scripts and usage for building `data/`.
- [`train/README.md`](train/README.md) — BEI annotation, SFT data construction, and SFT training usage.

## Data Format

Each line in `data/` has four fields:

```json
{"query": "...", "src": ["..."], "ground_truth": "...", "data_id": "..."}
```

## Pipeline

```text
# Data preprocessing (optional; pre-built splits are already in data/)
data_preprocess/*/download_to_jsonl.py   ->  raw JSONL
data_preprocess/*/convert_to_rl.py       ->  4-field RL JSONL
data_preprocess/split_dataset.py         ->  data/train, data/test

# Recognizer annotation & SFT distillation
train/BEI/annotate_critical_steps.py     ->  annotated JSONL
train/BEI/build_sft_data.py              ->  SFT JSONL
train/sft/train.sh                       ->  SFT run
```

## Requirements

- Python 3.10+
- `pandas`, `pyarrow`, `huggingface_hub` (data preprocessing)
- `requests` (BEI annotation)
- `ms-swift==4.1.3` (recognizer SFT training)

## Usage Notes

- All Python scripts accept input/output paths via CLI arguments.
- Set `REPO_ID` at the top of each `download_to_jsonl.py` before running.
- Replace the placeholders (`<MASTER_NODE_IP>`, `<CACHE_DIR>`, `<MODEL_PATH>`, `<DATA_DIR>`, `<OUTPUT_DIR>`) in `train/sft/train.sh` before launching SFT.

## Citation

```bibtex
@article{mo2026crisp,
  title   = {CRISP: Critical Step Perception for Training Efficient Deep Search Agents},
  author  = {Mo, Haosi and Yan, Zihao and Zhang, Ruiqing and Li, Zhongli and Deng, Hexuan and Liu, Xuebo and Zhang, Min},
  journal = {arXiv preprint arXiv:2608.01867},
  year    = {2026}
}
```
