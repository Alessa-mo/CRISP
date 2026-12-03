"""Annotate agent trajectories: for each trajectory, walk its steps backward
(from the last tool-interaction step to the first) and ask a judge model whether
each step is a critical, non-redundant part of the evidence chain for the final
answer. A step's judgement is conditioned on the question, the final answer, the
step itself, the next step's thought, and the steps already confirmed critical.

See README.md for the input/output data format and usage.
"""

import argparse
import json
import os
import random
import re
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Tuple

import requests

write_lock = threading.Lock()

# ============ Prompt ============

SINGLE_STEP_PROMPT = """You are an expert in AI trajectory analysis and reward modeling. Your task is to evaluate whether the "Current Step" is a critical and non-redundant part of the minimal evidence chain that preserves the necessary evidence for the final answer.

[Input Information]
1. Target Question: {Question}
2. Final Answer (Step {Last_Step_Num}): {Final_Answer}
3. Current Step to Evaluate (Step {Current_Step_Num}):
   Thought: {Current_Thought}
   Action: {Current_Action}
   Observation: {Current_Observation}
4. Thought From Next Step (Step {Next_Step_Num}):
   {Next_Thought}
5. Confirmed Valid Future Steps (already extracted critical steps, back to front):
{Valid_Future_Steps_String}

[Evaluation Criteria]
To be marked as critical (`true`), the Current Step MUST satisfy BOTH [Condition A] AND [Condition B].

[Condition A]: Evidence Value
The step must satisfy at least ONE of the following:

1. Direct Evidence Contribution:
Its `Observation` directly contains facts, data, document content, or document IDs that are necessary for supporting the Final Answer.

2. Evidence-Enabling Contribution:
Its `Observation` provides a document identifier, URL, entity anchor, or other specific pointer that directly enables later steps to access, open, or identify necessary evidence.
Mere help for search planning, query writing, or reasoning is NOT sufficient.

When judging whether the Current Step provides useful information, you may use the Thought From Next Step as an auxiliary hint for what information from the Current Step was actually noticed and used downstream.
However, the Thought From Next Step is only supporting evidence and does NOT by itself make the Current Step critical.

[Condition B]: Non-Redundant Marginal Evidence Gain
Because we are evaluating backward, the Current Step is redundant if its necessary evidence, or its evidence-enabling contribution, is already contained more directly or more completely in the [Confirmed Valid Future Steps].

Use the following redundancy rules:
- If a later confirmed valid step already contains the same necessary evidence more directly or more completely, prefer the later step.
- If the Current Step only provides a weaker clue, but a later step provides the actual necessary evidence, mark the Current Step as false.
- If the later steps only partially overlap, or do not clearly replace the Current Step's evidence value, keep the Current Step.

[Tool-Specific Guidance]
- Content-access steps are stronger evidence carriers than broad search-result steps.
- If a content-access step contains necessary evidence, prefer keeping it unless later valid steps clearly contain the same evidence.
- A search-result step should be kept only if:
  (a) it already contains necessary evidence that is not clearly recovered later, OR
  (b) it uniquely and directly points to necessary evidence later valid steps rely on.
- Do NOT keep a search step merely because it suggested a direction, keyword, or candidate.

[Strict Exclusions] (Must be `false`)
- Mine-sweeping or negative results: steps that only rule out an incorrect option or confirm what is NOT the answer.
- Trial-and-error, API errors, 404 pages, or hallucinations.
- Steps that only help later Thought formulation, but do not carry or directly enable necessary evidence.

[Output Format]
Output your analysis strictly in the following JSON format:

{{
  "brief_reasoning": "Briefly explain: 1) whether this step provides direct evidence or evidence-enabling value; 2) what necessary evidence it supports; 3) whether later valid steps clearly replace it.",
  "is_critical": true/false
}}"""


# ============ JSON extraction ============

def extract_json_from_text(text: str) -> Optional[dict]:
    """Extract and parse the JSON object from the judge's output.

    Falls back to a regex that only recovers the `is_critical` boolean if the
    full object cannot be parsed.
    """
    if not text:
        return None

    json_match = re.search(r"\{.*\}", text, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group(0))
        except Exception:
            pass

    critical_match = re.search(
        r"[\"']?is_critical[\"']?\s*:\s*(true|false)", text, re.IGNORECASE
    )
    if critical_match:
        return {"is_critical": critical_match.group(1).lower() == "true"}
    return None


# ============ Trajectory parsing (standard messages format) ============

def _format_action(tool_calls) -> str:
    """Serialize an assistant message's tool_calls into a compact readable string."""
    if not tool_calls:
        return "None"
    actions = []
    for tc in tool_calls:
        fn = tc.get("function", tc) if isinstance(tc, dict) else {}
        name = fn.get("name", "")
        args = fn.get("arguments", "")
        if isinstance(args, (dict, list)):
            args = json.dumps(args, ensure_ascii=False)
        actions.append({"name": name, "arguments": args})
    return json.dumps(actions, ensure_ascii=False)


def parse_messages_trajectory(messages: List[dict]) -> Tuple[List[dict], str, str]:
    """Parse standard chat messages into ordered turns plus query and final answer.

    A turn is a dict: {turn, thought, action, observation}.
    - An assistant message WITH tool_calls is an intermediate step; the immediately
      following consecutive `tool` messages provide its observation.
    - The last assistant message (no tool_calls) is the final answer turn, with
      action / observation set to "None" so it serves as the anchor.
    """
    query = ""
    for m in messages:
        if m.get("role") == "user":
            query = (m.get("content") or "").strip()
            break

    final_answer = ""
    for m in reversed(messages):
        if m.get("role") == "assistant":
            final_answer = (m.get("content") or "").strip()
            break

    parsed_turns: List[dict] = []
    turn = 1
    n = len(messages)
    i = 0
    while i < n:
        m = messages[i]
        if m.get("role") == "assistant":
            thought = (m.get("content") or "").strip()
            tool_calls = m.get("tool_calls")
            if tool_calls:
                action = _format_action(tool_calls)
                observation_parts = []
                j = i + 1
                while j < n and messages[j].get("role") == "tool":
                    obs = (messages[j].get("content") or "").strip()
                    if obs:
                        observation_parts.append(obs)
                    j += 1
                parsed_turns.append({
                    "turn": turn,
                    "thought": thought,
                    "action": action,
                    "observation": "\n".join(observation_parts),
                })
                turn += 1
                i = j
                continue
            # assistant with no tool_calls -> final answer turn (anchor)
            parsed_turns.append({
                "turn": turn,
                "thought": thought,
                "action": "None",
                "observation": "None",
            })
            turn += 1
        i += 1

    return parsed_turns, query, final_answer


def format_valid_future_steps(valid_steps_list: List[dict]) -> str:
    """Format the confirmed-valid future steps as plain text for the prompt."""
    res = ""
    for step in valid_steps_list:
        res += f"[Step {step['turn']}]\n"
        res += f"Thought: {step['thought']}\n"
        res += f"Action: {step['action']}\n"
        res += f"Observation: {step['observation']}\n\n"
    return res.strip()


# ============ Judge model API (OpenAI-compatible) ============

def call_judge(prompt: str, cfg: "Config") -> Optional[str]:
    """Call an OpenAI-compatible /chat/completions endpoint and return the text."""
    headers = {"Content-Type": "application/json"}
    if cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"

    payload = {
        "model": cfg.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": cfg.temperature,
        "top_p": cfg.top_p,
        "max_tokens": cfg.max_tokens,
    }

    for _ in range(cfg.api_max_retry):
        base_url = random.choice(cfg.base_urls).rstrip("/")
        api_url = f"{base_url}/chat/completions"
        try:
            raw = requests.post(api_url, json=payload, headers=headers, timeout=cfg.timeout)
            content = raw.json()["choices"][0]["message"]["content"]
            if content:
                return content
        except Exception:
            print(traceback.format_exc(), flush=True)
            time.sleep(1)
            continue
    return None


# ============ Backward annotation ============

def annotate_record(record: dict, cfg: "Config") -> Optional[dict]:
    try:
        messages = record.get("messages")
        if not messages:
            print(f"data_id {record.get('data_id')}: no 'messages' field")
            return None

        parsed_turns, query, final_answer = parse_messages_trajectory(messages)
        if len(parsed_turns) < 2:
            print(f"data_id {record.get('data_id')}: fewer than 2 turns, skip")
            return None

        # The final answer turn is always kept as the anchor.
        valid_steps_list = [parsed_turns[-1]]
        step_labels: List[dict] = []
        overall_success = True

        # Walk steps from the second-to-last down to the first.
        for current_idx in range(len(parsed_turns) - 2, -1, -1):
            current_step = parsed_turns[current_idx]
            future_steps_str = format_valid_future_steps(valid_steps_list)

            if current_idx == len(parsed_turns) - 2:
                next_thought = "The same as the thought in Confirmed Valid Future Steps."
            else:
                next_thought = parsed_turns[current_idx + 1]["thought"]

            prompt = SINGLE_STEP_PROMPT.format(
                Question=query,
                Final_Answer=final_answer,
                Last_Step_Num=len(parsed_turns),
                Current_Step_Num=current_step["turn"],
                Current_Thought=current_step["thought"],
                Current_Action=current_step["action"],
                Current_Observation=current_step["observation"],
                Next_Step_Num=current_step["turn"] + 1,
                Next_Thought=next_thought,
                Valid_Future_Steps_String=future_steps_str,
            )

            step_extracted = False
            for _ in range(cfg.json_max_retry):
                raw = call_judge(prompt, cfg)
                obj = extract_json_from_text(raw)
                if obj is not None and "is_critical" in obj:
                    is_critical = obj["is_critical"]
                    step_labels.append({
                        "step_id": current_step["turn"],
                        "is_critical": is_critical,
                        "reason": obj.get("brief_reasoning", ""),
                    })
                    if is_critical:
                        # Keep this step for the remaining (earlier) judgements.
                        valid_steps_list.insert(0, current_step)
                    step_extracted = True
                    break

            if not step_extracted:
                print(
                    f"Parse circuit-break: data_id {record.get('data_id')} "
                    f"at Step {current_step['turn']} hit max retries."
                )
                step_labels.append({
                    "step_id": current_step["turn"],
                    "is_critical": None,
                    "reason": "Failed to parse JSON after max_retry. Halting trajectory extraction.",
                })
                overall_success = False
                break

        if overall_success:
            valid_steps = [s["turn"] for s in valid_steps_list][:-1]  # drop the final anchor turn
        else:
            valid_steps = []

        return {
            "data_id": record.get("data_id", ""),
            "query": query,
            "ground_truth": final_answer,
            "messages": messages,
            "step_labels": step_labels,
            "valid_steps": valid_steps,
        }

    except Exception:
        print(f"Processing failed: {traceback.format_exc()}")
        return None


# ============ Config ============

class Config:
    def __init__(self, args):
        self.model = args.model
        self.base_urls = args.base_url
        self.api_key = args.api_key or os.environ.get("OPENAI_API_KEY", "")
        self.temperature = args.temperature
        self.top_p = args.top_p
        self.max_tokens = args.max_tokens
        self.timeout = args.timeout
        self.api_max_retry = args.api_max_retry
        self.json_max_retry = args.json_max_retry


def parse_args():
    p = argparse.ArgumentParser(description="Annotate critical steps in agent trajectories.")
    p.add_argument("--input", required=True, help="Input JSONL (standard messages format).")
    p.add_argument("--output", required=True, help="Output JSONL (appended; supports resume).")
    p.add_argument("--model", default="<JUDGE_MODEL>", help="Judge model name.")
    p.add_argument(
        "--base-url", nargs="+", required=True,
        help="One or more OpenAI-compatible base URLs (randomly load-balanced).",
    )
    p.add_argument("--api-key", default=None, help="API key (or set OPENAI_API_KEY).")
    p.add_argument("--workers", type=int, default=8, help="Concurrent worker threads.")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--timeout", type=int, default=600, help="Per-request timeout (seconds).")
    p.add_argument("--api-max-retry", type=int, default=10, help="Network retries per API call.")
    p.add_argument("--json-max-retry", type=int, default=5, help="JSON parse retries per step.")
    p.add_argument("--limit", type=int, default=0, help="Process only the first N records (0 = all).")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = Config(args)

    # Resume: skip already-processed data_ids.
    processed_ids = set()
    if os.path.exists(args.output):
        with open(args.output, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    if "data_id" in obj:
                        processed_ids.add(obj["data_id"])
                except Exception:
                    continue

    records = []
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if args.limit > 0:
        records = records[: args.limit]

    total_before = len(records)
    records = [r for r in records if r.get("data_id") not in processed_ids]
    print(
        f"Already processed {len(processed_ids)}; "
        f"remaining {len(records)}/{total_before} to process."
    )

    def worker(record):
        result = annotate_record(record, cfg)
        if result is not None:
            with write_lock:
                with open(args.output, "a", encoding="utf-8") as fout:
                    fout.write(json.dumps(result, ensure_ascii=False) + "\n")
            print(f"Done data_id: {result['data_id']}, valid_steps: {result['valid_steps']}")
        return result

    print(f"Starting concurrent annotation of {len(records)} records...")
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        list(executor.map(worker, records))


if __name__ == "__main__":
    main()
