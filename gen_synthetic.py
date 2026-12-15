"""PLAN.md steps 8-11: made-up conversations for the rare tools, for training only.

    python gen_synthetic.py --check                                        # no API: rows land in train on every split
    python gen_synthetic.py --per-tool 10 --out data/synthetic/trial.jsonl # trial: 10 per tool, read the .txt beside it
    python gen_synthetic.py --top-up --out data/synthetic/synthetic.jsonl  # each tool to ~300 training examples

Generated from scratch: nothing from a real conversation is sent. Runs through Amazon Bedrock with your AWS
credentials, like rules.py, and stops starting new calls once the estimated spend reaches --budget (default $1).
Rows have turns.jsonl's shape, location "synthetic", contacts that never move to val, so
`cat data/turns.jsonl data/synthetic/synthetic.jsonl > data/turns_syn.jsonl` trains with them; val and test stay real.
"""

import argparse
import glob
import json
import random
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import HERE, SPLITS, TOOL_NOTES, TOOLS, history_text, split_of, turns

PRICE = (0.10, 0.50)  # $ per million input / output tokens, Anthropic list price (prompts under 100K)
BUDGET = 1.0  # $ at list price: half of the $2 hard limit, as margin in case Bedrock bills more than list
TARGETS = ["get_available_slots", "dnd_opt_out", "get_booked_slots", "update_appointment", "delete_appointment"]
TOP_UP_TO = 300
BATCH = 10
FLUSH_AT = "2026-11-25T00:00:00+00:00"  # before every split's test_since (2026-11-30), after note_for_staff existed
TOOL_LIST = "\n".join(f"- {t}: {TOOL_NOTES[t]}" for t in TOOLS)
STYLES = ["very short texts", "lots of typos, no punctuation, all lowercase", "the customer sends 2-3 texts in a row at the end",
          "a long back-and-forth about price or a trade-in first", "a service appointment, not a sale", "the customer is annoyed",
          "an older customer who writes formally", "the customer asks two things at once", "the customer replies weeks after the last text",
          "the customer is vague and the intent is only implied"]

PROMPT = """You write realistic, made-up text-message conversations between car-dealership customers and the dealership's
AI texting assistant. They train a small model that decides which tools the assistant calls on the customer's latest
message. The assistant's tools:
{tools}

Write {n} different conversations where, on the customer's LAST message, the assistant should call {tool}
({note}). In "tools", list {tool} plus any other tool that should also be called on that same message (usually none).

Make them read like real SMS, not textbook examples:
- customers write short and casual, with typos, slang and missing punctuation;
- the assistant's texts are brief and friendly;
- vary the length (mostly 3 to 12 messages), vehicles, names, reasons and how directly the customer asks;
- every name, number, car, date and business is invented.
Give each conversation its own style, in this order:
{style}
"earlier_tools": tools the assistant called on earlier turns of this conversation, with how many hours ago (for example,
an appointment has to have been booked before it can be looked up, moved or cancelled). Stop at the customer's last
message: do not write the assistant's reply to it."""

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["conversations"], "properties": {"conversations": {
    "type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["messages", "earlier_tools", "tools"],
                               "properties": {
        "messages": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["from", "text"],
                                                "properties": {"from": {"type": "string", "enum": ["customer", "assistant"]},
                                                               "text": {"type": "string"}}}},
        "earlier_tools": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["tool", "hours_ago"],
                                                     "properties": {"tool": {"type": "string", "enum": TOOLS},
                                                                    "hours_ago": {"type": "integer"}}}},
        "tools": {"type": "array", "items": {"type": "string", "enum": TOOLS}}}}}}}


def to_row(conv: dict, target: int, n: int) -> dict | str:
    """One generated conversation -> a turns.jsonl row, or why it breaks the brief."""
    msgs = conv["messages"]
    while msgs and msgs[-1]["from"] != "customer":  # the assistant's reply to the last message would give the answer away
        msgs = msgs[:-1]
    if not msgs:
        return "no customer message"
    if TARGETS[target] not in conv["tools"]:
        return "target tool missing: " + ",".join(conv["tools"] or ["none"])
    while zlib.crc32(f"syn-{n}".encode()) % 10 == 0:  # common.turns moves these contacts to val; synthetic stays train
        n += 100_000
    counts, hours = {}, {}
    for e in conv["earlier_tools"]:
        counts[e["tool"]] = counts.get(e["tool"], 0) + 1
        hours[e["tool"]] = min(hours.get(e["tool"], e["hours_ago"]), e["hours_ago"])
    return {"turn_id": -n, "log_id": -n, "location_id": "synthetic", "contact_id": f"syn-{n}", "first_received_at": FLUSH_AT,
            "flush_at": FLUSH_AT, "memory_sync": False, "history_source": "synthetic", "n_memory_msgs": 0,
            "history": [{"Inbound" if m["from"] == "customer" else "Outbound": m["text"]} for m in msgs],
            "tools_prod": sorted(set(conv["tools"])), "agent_ran": True, "plan_prod": None,
            "prior_tools": {"turns": sum(m["from"] == "assistant" for m in msgs), "counts": counts, "hours_ago": hours},
            "synthetic": True, "target": TARGETS[target]}


def cost(spent: list) -> float:
    return spent[0] / 1e6 * PRICE[0] + spent[1] / 1e6 * PRICE[1]


def generate(client, tool: str, n: int, rng: random.Random) -> tuple:
    from rules import MODEL, text_of  # the Bedrock Haiku id, and the stop_reason check
    response = client.messages.create(model=MODEL, max_tokens=16000, output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
                                      messages=[{"role": "user", "content": PROMPT.format(tools=TOOL_LIST, n=n, tool=tool, note=TOOL_NOTES[tool],
                                                                                         style="\n".join(f"{i}. {s}" for i, s in enumerate(rng.sample(STYLES, n), 1)))}])
    return json.loads(text_of(response))["conversations"], response.usage


def wanted(args) -> dict:
    if args.per_tool:
        return {t: args.per_tool for t in TARGETS}
    real = {t: 0 for t in TARGETS}
    for r, split in turns(str(HERE / "data" / "turns.jsonl")):
        for t in TARGETS:
            real[t] += split == "train" and t in r["tools_prod"]
    return {t: max(0, TOP_UP_TO - real[t]) for t in TARGETS}


def main(args):
    from anthropic import AnthropicBedrock
    client, out = AnthropicBedrock(), Path(args.out)  # region and credentials from your AWS config
    out.parent.mkdir(parents=True, exist_ok=True)
    have = [json.loads(line) for line in open(out)] if out.exists() else []  # resume after a crash
    jobs = []
    for t, need in wanted(args).items():
        left = need - sum(r["target"] == t for r in have)
        jobs += [(t, min(BATCH, left - i)) for i in range(0, max(left, 0), BATCH)]
    print(f"{len(jobs)} calls:", {t: sum(n for j, n in jobs if j == t) for t in TARGETS}, f"budget ${args.budget:.2f}")
    spent, dropped, n = [0, 0], Counter(), len(have) + 1

    def run(i: int):
        if cost(spent) >= args.budget:  # at most 4 calls in flight past the cap, about $0.01 each
            return None
        convs, usage = generate(client, *jobs[i], random.Random(i + len(have)))
        spent[0] += usage.input_tokens
        spent[1] += usage.output_tokens
        return convs

    with ThreadPoolExecutor(4) as pool, open(out, "a") as f:
        for job, convs in zip(jobs, pool.map(run, range(len(jobs)))):
            if convs is None:
                print("budget reached, stopped; rerun with the same --out to continue")
                break
            for c in convs[:job[1]]:
                row = to_row(c, TARGETS.index(job[0]), n)
                if isinstance(row, str):
                    dropped[f"{job[0]}: {row}"] += 1
                    continue
                f.write(json.dumps(row) + "\n")
                n += 1
    print(f"wrote {n - 1 - len(have)} rows, dropped {sum(dropped.values())} {dict(dropped)}; tokens in {spent[0]:,} out {spent[1]:,}; about ${cost(spent):.2f} at list price")
    rows = [json.loads(line) for line in open(out)]
    view = out.with_suffix(".txt")  # for the hand check (PLAN.md step 10)
    view.write_text("\n\n".join(f"#{i} target={r['target']} tools={r['tools_prod']}\n[Earlier] {r['prior_tools']['counts']}\n"
                                f"{history_text(r['history'])}" for i, r in enumerate(rows, 1)) + "\n")
    print("read:", view)


def check():
    """Synthetic rows must be train on every split, and render like real ones."""
    conv = {"messages": [{"from": "assistant", "text": "hi"}, {"from": "customer", "text": "can i move my appt to fri"}],
            "earlier_tools": [{"tool": "book_appointment", "hours_ago": 30}], "tools": ["update_appointment"]}
    for k in range(1, 300):
        row = to_row(conv, TARGETS.index("update_appointment"), k)
        assert zlib.crc32(row["contact_id"].encode()) % 10 != 0
        for path in sorted(glob.glob(str(HERE / "data" / "splits" / "D*.json"))) + [None]:
            splits = json.loads(Path(path).read_text()) if path else SPLITS
            assert row["location_id"] not in splits["test_locations"] + splits["val_locations"] and row["flush_at"] < splits["test_since"]
        assert split_of(row) == "train"
    assert isinstance(to_row({**conv, "tools": []}, 3, 1), str)
    assert to_row({**conv, "messages": conv["messages"] + [{"from": "assistant", "text": "done"}]}, 3, 1)["history"] == row["history"]
    assert history_text(row["history"]).endswith("Customer: can i move my appt to fri")
    print("ok")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(HERE / "data" / "synthetic" / "trial.jsonl"))
    parser.add_argument("--per-tool", type=int, help="this many per tool (the trial); otherwise top up to 300")
    parser.add_argument("--top-up", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--budget", type=float, default=BUDGET, help="$ at list price; stop starting calls past it")
    args = parser.parse_args()
    check() if args.check else main(args)
