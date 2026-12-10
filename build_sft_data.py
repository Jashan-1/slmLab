"""Step 1: chat-format SFT data for the Qwen3.5-4B tool picker.

Input: conversation (recent messages) + production's plan. Answer: one line per tool, `tool: yes|no`, in fixed order,
so every tool decision is its own trained token. (A first try answered with a JSON list of tools: the whole decision
sat in the first token, the averaged loss looked fine, and the model collapsed to always answering `[]`.)

No business instructions in the input: keeps examples ~10x shorter. Optional --block-rules drops tools a business
never allows ({"<location_id>": ["mark_opportunity_lost"]}), so the model learns the rule-following answer.

    python build_sft_data.py examples/turns.sample.jsonl [--train-rows 3000] [--block-rules rules.json]
"""

import argparse
import json
import random

from common import HERE, TOOLS, context_text, history_text, turns

OUT = HERE / "data" / "sft"
MAX_MESSAGES = 6  # recent history only
MAX_TOKENS = 600  # longer examples are dropped, never truncated (a cut end is a cut answer)
SYSTEM = ("You decide which tools a car dealership's texting assistant calls on this turn. For every tool, in the order "
          "given, reply with one line: `tool_name: yes` or `tool_name: no`.")


def user_text(history: list, record: dict) -> str:
    return (f"Conversation (latest message last):\n{history_text(history[-MAX_MESSAGES:])}\n\n{context_text(record)}\n\n"
            f"Tools: {', '.join(TOOLS)}\n\nWhich tools do you call on this turn?")


def answer(tools: list) -> str:
    return "\n".join(f"{t}: {'yes' if t in tools else 'no'}" for t in TOOLS)


def parse_answer(text: str) -> list:
    """By name, so a reordered answer still parses; a missing line counts as no."""
    yes = {line.split(":")[0].strip() for line in text.splitlines() if line.strip().endswith(": yes")}
    return [t for t in TOOLS if t in yes]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("turns")
    parser.add_argument("--train-rows", type=int, default=3000, help="sample: half turns that called a tool, half reply-only")
    parser.add_argument("--block-rules", help='JSON {"<location_id>": [tools that business never allows]}')
    parser.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B")
    args = parser.parse_args()
    assert parse_answer(answer(["snooze_contact", "dnd_opt_out"])) == ["snooze_contact", "dnd_opt_out"]
    blocked = json.load(open(args.block_rules)) if args.block_rules else {}
    random.seed(0)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    fits = lambda x: len(tok(tok.apply_chat_template(x["messages"], tokenize=False))["input_ids"]) <= MAX_TOKENS

    splits, changed = {"train": [], "valid": [], "test": []}, 0
    for r, split in turns(args.turns):
        tools = sorted({t for t in r["tools_prod"] if t in TOOLS})
        fixed = [t for t in tools if t not in blocked.get(r["location_id"], [])]
        changed += fixed != tools
        splits["valid" if split == "val" else split].append({"log_id": r["log_id"], "location_id": r["location_id"], "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_text(r["history"], r)},
            {"role": "assistant", "content": answer(fixed)}]})

    dropped = {k: len(splits[k]) for k in ("train", "valid")}
    splits["train"], splits["valid"] = [x for x in splits["train"] if fits(x)], [x for x in splits["valid"] if fits(x)]
    dropped = {k: dropped[k] - len(splits[k]) for k in dropped}
    acting = [x for x in splits["train"] if parse_answer(x["messages"][2]["content"])]
    quiet = [x for x in splits["train"] if not parse_answer(x["messages"][2]["content"])]
    random.shuffle(acting), random.shuffle(quiet)
    half = args.train_rows // 2  # half reply-only: all-tool training would teach it to always act
    splits["train"] = acting[:args.train_rows - min(half, len(quiet))] + quiet[:half]
    random.shuffle(splits["train"])
    splits["valid"] = splits["valid"][:400]  # scored at every eval step: keep it quick

    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        with (OUT / f"{name}.jsonl").open("w") as f:
            for x in rows:  # test keeps ids so scoring can split held-out vs the rest; train/valid go to Colab as-is
                f.write(json.dumps(x if name == "test" else {"messages": x["messages"]}) + "\n")
    print({k: len(v) for k, v in splits.items()}, f"| labels changed by block rules: {changed} | too long, dropped: {dropped}")


if __name__ == "__main__":
    main()
