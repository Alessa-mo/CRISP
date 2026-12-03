# Training (BEI Annotation & Recognizer SFT)

Scripts for annotating critical steps in agent trajectories, building SFT training data, and launching full-parameter SFT for the critical-step recognizer.

If you want to use the pre-trained recognizer directly without training, download it from Hugging Face: [`caccccc/crisp-recognizer`](https://huggingface.co/caccccc/crisp-recognizer).

## Directory Layout

```text
train/
├── BEI/
│   ├── annotate_critical_steps.py   # backward step annotation
│   ├── build_sft_data.py            # build SFT records
│   ├── prompt.py                    # recognizer prompt templates
│   └── example_input.jsonl          # sample input
└── sft/
    └── train.sh                     # ms-swift Megatron SFT script
```

## 1. `BEI/annotate_critical_steps.py`

Reads agent trajectories in chat `messages` format and walks each trajectory backward from the last tool-interaction step to the first, querying a judge model to decide whether each step is critical.

### Input Format

One JSON object per line (see [`BEI/example_input.jsonl`](BEI/example_input.jsonl)):

```json
{
  "data_id": "example_001",
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "the question"},
    {
      "role": "assistant",
      "content": "reasoning / thought",
      "tool_calls": [
        {
          "type": "function",
          "function": {"name": "search", "arguments": "{\"query\": \"...\"}"}
        }
      ]
    },
    {"role": "tool", "content": "tool output text"},
    {"role": "assistant", "content": "the final answer"}
  ]
}
```

### Output Format

Appended line by line to `--output`:

```json
{
  "data_id": "example_001",
  "query": "...",
  "ground_truth": "...",
  "messages": [...],
  "step_labels": [
    {"step_id": 2, "is_critical": true,  "reason": "..."},
    {"step_id": 1, "is_critical": false, "reason": "..."}
  ],
  "valid_steps": [2]
}
```

- `step_labels`: Per-step judgments ordered backward (from the last tool-interaction step to step 1). If JSON parsing fails after `--json-max-retry`, the trajectory halts with `"is_critical": null` and `valid_steps: []`.
- `valid_steps`: Ascending list of step IDs judged critical (excluding the final-answer turn).
- Supports resume: `data_id`s already present in `--output` are skipped on restart.

### Usage

Requires `requests` and an OpenAI-compatible `/chat/completions` endpoint:

```bash
python BEI/annotate_critical_steps.py \
  --input    BEI/example_input.jsonl \
  --output   annotated.jsonl \
  --model    <JUDGE_MODEL> \
  --base-url <OPENAI_COMPATIBLE_BASE_URL> \
  --api-key  "$OPENAI_API_KEY" \
  --workers  8
```

## 2. `BEI/build_sft_data.py`

Reads the output of `annotate_critical_steps.py` and writes one SFT record per trajectory. Uses `System_prompt` and `Input_prompt` from [`BEI/prompt.py`](BEI/prompt.py), and serializes `step_labels` backward followed by `[Step Summary]`.

Records are dropped if any step has `"is_critical": null`, if `valid_steps` is empty, if any `reason` is empty, or if `messages` cannot be parsed.

```bash
python BEI/build_sft_data.py \
  --input  annotated.jsonl \
  --output sft.jsonl
```

Output format:

```json
{
  "data_id": "example_001",
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "Let's reason backward through the trajectory, analyzing each step one by one from the last step to the first.\n\n[Step 2]\nThought: ...\nCritical: True\n\n[Step 1]\nThought: ...\nCritical: False\n\n[Step Summary]\nCritical Steps: [2]"}
  ]
}
```

## 3. `sft/train.sh`

Multi-node full-parameter SFT launch template using `ms-swift==4.1.3` (`megatron sft` backend).

```bash
pip install ms-swift==4.1.3
```

Before running, replace the placeholders in `sft/train.sh`:
- `<MASTER_NODE_IP>` — IP of the rank-0 node.
- `<CACHE_DIR>` — Cache directory reachable by all nodes.
- `<MODEL_PATH>` — Base model path.
- `<DATA_DIR>` — Directory containing `train.jsonl` and `test.jsonl`.
- `<OUTPUT_DIR>` — Output directory for checkpoints, TensorBoard logs, and `train.log`.

Configure `NNODES`, `NODE_RANK` (`0` on master, `1, ...` on workers), and `NPROC_PER_NODE` on each node, then launch:

```bash
bash sft/train.sh
```
