"""Build SFT records from annotated trajectories.

Reads the output of `annotate_critical_steps.py` and writes one SFT record per
trajectory. The assistant target is the per-step judgements serialized from the
last step to the first, followed by a summary listing the critical steps.
`System_prompt` and `Input_prompt` come from `prompt.py`.

See README.md for the data formats.
"""

import argparse
import json

from annotate_critical_steps import parse_messages_trajectory
from prompt import System_prompt, Input_prompt


def format_full_trajectory(parsed_turns):
    """Format every turn except the final-answer turn as [Step N] blocks."""
    parts = []
    for step in parsed_turns[:-1]:
        parts.append(
            f"[Step {step['turn']}]\n"
            f"Thought: {step['thought']}\n"
            f"Action: {step['action']}\n"
            f"Observation: {step['observation']}"
        )
    return "\n".join(parts)


def build_assistant_content(step_labels, valid_steps):
    """Serialize the per-step judgments (last step to first) followed by a summary
    of the critical steps."""
    parts = [
        "Let's reason backward through the trajectory, "
        "analyzing each step one by one from the last step to the first."
    ]
    for label in step_labels:
        parts.append(
            f"[Step {label['step_id']}]\n"
            f"Thought: {label.get('reason', '')}\n"
            f"Critical: {label['is_critical']}"
        )
    parts.append(f"[Step Summary]\nCritical Steps: {valid_steps}")
    return "\n\n".join(parts)


def parse_args():
    p = argparse.ArgumentParser(description="Build SFT data from annotated trajectories.")
    p.add_argument("--input", required=True, help="Annotated JSONL (output of annotate_critical_steps.py).")
    p.add_argument("--output", required=True, help="Output SFT JSONL.")
    return p.parse_args()


def main():
    args = parse_args()

    total = 0
    skipped_none = 0
    skipped_empty = 0
    skipped_empty_reason = 0
    skipped_no_trajectory = 0
    kept = 0

    with open(args.input, "r", encoding="utf-8") as fin, \
         open(args.output, "w", encoding="utf-8") as fout:

        for line in fin:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            total += 1

            # Drop records where any step failed to parse (is_critical is null).
            if any(label["is_critical"] is None for label in rec.get("step_labels", [])):
                skipped_none += 1
                continue

            # Drop records with no critical steps.
            if not rec.get("valid_steps"):
                skipped_empty += 1
                continue

            # Drop records with any empty reason.
            if any(
                not isinstance(l.get("reason", ""), str) or not l.get("reason", "").strip()
                for l in rec.get("step_labels", [])
            ):
                skipped_empty_reason += 1
                continue

            parsed_turns, _, _ = parse_messages_trajectory(rec["messages"])
            if not parsed_turns:
                skipped_no_trajectory += 1
                continue

            full_trajectory = format_full_trajectory(parsed_turns)
            user_content = Input_prompt.format(
                Question=rec["query"],
                Final_Answer=rec["ground_truth"],
                Last_Step_Num=str(len(parsed_turns)),
                Full_Trajectory=full_trajectory,
            )
            assistant_content = build_assistant_content(rec["step_labels"], rec["valid_steps"])

            sft_record = {
                "data_id": rec.get("data_id", ""),
                "messages": [
                    {"role": "system", "content": System_prompt},
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": assistant_content},
                ],
            }
            fout.write(json.dumps(sft_record, ensure_ascii=False) + "\n")
            kept += 1

    print(f"Total records: {total}")
    print(f"Skipped (is_critical=None): {skipped_none}")
    print(f"Skipped (empty valid_steps): {skipped_empty}")
    print(f"Skipped (empty reason): {skipped_empty_reason}")
    print(f"Skipped (empty trajectory): {skipped_no_trajectory}")
    print(f"Kept: {kept}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
