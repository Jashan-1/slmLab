"""PLAN_RULE_READING.md steps 2-3: dealership prompts -> short rules blocks, a hosted model labels turns given those rules,
and the labels are scored against production's choices (the labeller ceiling, criterion 5).

Runs through Amazon Bedrock with your AWS credentials (the same account production uses). Everything it reads and
writes is private and lives in data/ (gitignored).

    python rules.py condense data/prompts.json                      # -> data/rules/<location_id>.txt, review by hand
    python rules.py label turns.jsonl --split test --out data/labels/ceiling_block.jsonl
    python rules.py label turns.jsonl --split test --full-prompts data/prompts.json --out data/labels/ceiling_full.jsonl
    python rules.py agree data/labels/ceiling_block.jsonl

label keeps a running cost estimate at list price in --spend-file, shared by every run that uses the same file, and
stops starting new calls once the total reaches --budget.

prompts.json: {"<location_id>": "<the dealership's full prompt>"}. data/tool_notes.json (optional, same shape per
tool) replaces the generic tool descriptions below; production's own descriptions should agree better.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from anthropic import AnthropicBedrock

from common import HERE, TOOL_NOTES, TOOLS, earlier_text, history_text, report, turns
from gen_synthetic import cost  # Haiku list price per token

MARGIN = 0.01  # $ left for calls already in flight when the cap is reached (8 workers x ~$0.0005)

MODEL = "global.anthropic.claude-haiku-5-5"  # the Bedrock id production logs for Haiku
RULES_DIR = HERE / "data" / "rules"
TOOL_LIST = "\n".join(f"- {t}: {TOOL_NOTES[t]}" for t in TOOLS)

CONDENSE = f"""Below are a car dealership's instructions for its AI texting assistant. The assistant can call these tools:
{TOOL_LIST}

Write the dealership's rules for WHEN to call each tool, one line per tool, in exactly this form:
<tool>: allowed | never | when <condition>; when <condition> ...
Keep only what changes whether a tool is called. Leave out persona, tone and greetings. Do not invent rules: if the
instructions say nothing about a tool, write "allowed". All 13 tools, in the order above, about 300 tokens in total.
Output only the 13 lines."""

LABEL = f"""You decide which tools an AI texting assistant for a car dealership should call in response to the
customer's latest message. The tools:
{TOOL_LIST}

The dealership's rules say when each tool may or must be used. Follow them exactly, including "never". Judge only
this turn. Most turns need no tool at all: the assistant just replies. Answer true for each tool that should be
called now, false otherwise."""

SCHEMA = {"type": "object", "properties": {t: {"type": "boolean"} for t in TOOLS}, "required": TOOLS,
          "additionalProperties": False}


def missing_tools(block: str) -> list:
    named = {line.split(":", 1)[0].strip("-* ") for line in block.splitlines() if ":" in line}
    return [t for t in TOOLS if t not in named]


def text_of(response) -> str:
    if response.stop_reason != "end_turn":  # refusal or max_tokens: no usable answer
        raise RuntimeError(f"stop_reason={response.stop_reason}")
    return next(b.text for b in response.content if b.type == "text")


def condense(client, args):
    RULES_DIR.mkdir(parents=True, exist_ok=True)
    for location, prompt in json.loads(Path(args.prompts).read_text()).items():
        block = text_of(client.messages.create(model=args.model, max_tokens=8000, messages=[
            {"role": "user", "content": f"{CONDENSE}\n\n<instructions>\n{prompt}\n</instructions>"}])).strip()
        (RULES_DIR / f"{location}.txt").write_text(block + "\n")
        print(location, "missing:", missing_tools(block) or "none")


def can_start(spent: list, budget: float) -> bool:
    return cost(spent) + MARGIN < budget


def label(client, args):
    full = json.loads(Path(args.full_prompts).read_text()) if args.full_prompts else None
    out, ledger = Path(args.out), Path(args.spend_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["log_id"] for line in open(out)} if out.exists() else set()  # resume after a crash
    rows = [r for r, split in turns(args.turns) if split == args.split and r["log_id"] not in done
            and (full is None or r["location_id"] in full)][:args.limit]
    spent = json.loads(ledger.read_text()) if ledger.exists() else [0, 0]  # input, output tokens, all runs so far

    def one(r):
        if not can_start(spent, args.budget):
            return None
        rules = full[r["location_id"]] if full else (RULES_DIR / f"{r['location_id']}.txt").read_text()
        conversation = history_text(r["history"]) + "\n" + earlier_text(r)
        response = client.messages.create(
            model=args.model, max_tokens=8000, system=LABEL,
            output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": f"<rules>\n{rules}\n</rules>\n\n<conversation>\n{conversation}\n</conversation>"}])
        spent[0] += response.usage.input_tokens
        spent[1] += response.usage.output_tokens
        answer = json.loads(text_of(response))
        return {"log_id": r["log_id"], "location_id": r["location_id"], "rules": "full" if full else "block",
                "yes": [t for t in TOOLS if answer[t]], "tools_prod": r["tools_prod"]}

    with open(out, "a") as f, ThreadPoolExecutor(args.workers) as pool:
        for n, row in enumerate(pool.map(one, rows), 1):
            ledger.write_text(json.dumps(spent))
            if row is None:
                print(f"budget ${args.budget:.2f} reached after {n - 1} rows; rerun with the same --out to continue")
                break
            f.write(json.dumps(row) + "\n")
            f.flush()
            if n % 100 == 0:
                print(f"{n}/{len(rows)} about ${cost(spent):.3f} so far, all runs", flush=True)
    ledger.write_text(json.dumps(spent))
    print(f"tokens in {spent[0]:,} out {spent[1]:,}: about ${cost(spent):.3f} at list price, all runs on {ledger}")


def agree(args):
    rows = [json.loads(line) for line in open(args.labels)]
    print(f"labeller vs production, rules: {rows[0]['rules']}")
    report([{"want": set(r["tools_prod"]), "location_id": r["location_id"], "yes": set(r["yes"])} for r in rows],
           lambda r, t: t in r["yes"])


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("condense")
    c.add_argument("prompts")
    lab = sub.add_parser("label")
    lab.add_argument("turns")
    lab.add_argument("--split", choices=["train", "val", "test"], default="test")
    lab.add_argument("--out", required=True)
    lab.add_argument("--full-prompts", help="label from the full prompts instead of the rules blocks")
    lab.add_argument("--limit", type=int)
    lab.add_argument("--workers", type=int, default=8)
    lab.add_argument("--budget", type=float, default=1.0, help="$ at list price, all runs sharing --spend-file")
    lab.add_argument("--spend-file", default=str(HERE / "data" / "labels" / "spend.json"))
    a = sub.add_parser("agree")
    a.add_argument("labels")
    for p in (c, lab):
        p.add_argument("--model", default=MODEL)
    args = parser.parse_args()
    if args.cmd == "agree":
        return agree(args)
    client = AnthropicBedrock()  # region and credentials from your AWS config, like the AWS CLI
    (condense if args.cmd == "condense" else label)(client, args)


if __name__ == "__main__":
    assert missing_tools("\n".join(f"{t}: allowed" for t in TOOLS)) == []
    assert missing_tools("escalate_to_manager: never") == TOOLS[1:]
    assert can_start([0, 0], 1.0) and not can_start([9_900_000, 0], 1.0)  # $0.99 spent: within the margin, stop
    main()
