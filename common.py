"""Shared pieces: the tool list, how a turn becomes text, the train/val/test split, and the per-tool report.

A "turn" is one customer message the production agent answered (format: examples/turns.sample.jsonl, README).
Split by business and by time, never at random: one whole business is held out for test, plus the last week for everyone.
"""

import json
import os
import zlib
from pathlib import Path

HERE = Path(__file__).parent
# The agent's own tool choices (pipeline steps such as image analysis are not the model's choice).
TOOLS = ["escalate_to_manager", "record_customer_detail", "get_specific_date_slots", "mark_opportunity_lost",
         "snooze_contact", "book_appointment", "get_available_slots", "get_booked_slots", "dnd_opt_out",
         "note_for_staff", "update_appointment", "delete_appointment", "search_history"]
# One line per tool, for prompts and questions; data/tool_notes.json (private, same shape) overrides it.
TOOL_NOTES = {
    "escalate_to_manager": "hand the conversation to a human manager",
    "record_customer_detail": "save a fact the customer shared (vehicle, budget, timing, ...)",
    "get_specific_date_slots": "look up open appointment times on a date the customer named",
    "mark_opportunity_lost": "close the lead as lost (bought elsewhere, sold the car, not interested)",
    "snooze_contact": "pause follow-ups until a later date the customer gave",
    "book_appointment": "book an appointment at a time the customer confirmed",
    "get_available_slots": "look up open appointment times in general",
    "get_booked_slots": "look up the customer's existing appointments",
    "dnd_opt_out": "stop all messages to the customer",
    "note_for_staff": "leave an internal note for dealership staff",
    "update_appointment": "move an existing appointment",
    "delete_appointment": "cancel an existing appointment",
    "search_history": "search older conversation history for something the customer referred to",
}
if (HERE / "data" / "tool_notes.json").exists():
    TOOL_NOTES = json.loads((HERE / "data" / "tool_notes.json").read_text())
# Your real split lives in splits.json (gitignored: it names real businesses); the example runs on the sample data.
# SPLITS=data/splits/D3.json picks a rotated split instead (evaluate.py splits).
SPLITS = json.loads(Path(os.environ.get("SPLITS") or next(
    p for p in (HERE / "splits.json", HERE / "splits.example.json") if p.exists())).read_text())
# Production changed during the data window (PLAN.md): these tools are reported before/after the date separately,
# and note_for_staff and record_customer_detail didn't exist before their dates, so their labels there are masked
# (no loss, no metric). record_customer_detail masked from Dec 16, for runs after step 18; earlier results used its wrong negatives.
CHANGED = {"record_customer_detail": "2026-09-21", "note_for_staff": "2026-11-09", "snooze_contact": "2026-11-16", "get_specific_date_slots": "2026-11-23"}
MASKED_BEFORE = {"note_for_staff", "record_customer_detail"}
# PLAN.md step 3: cost of one mistake in staff-minutes, written-down guesses fixed before any run (2026-12-13)
COSTS = {("escalate_to_manager", "fp"): 3,     # unneeded escalation
         ("escalate_to_manager", "fn"): 20,    # missed escalation
         ("mark_opportunity_lost", "fp"): 60,  # wrong "lost": a live lead dropped
         ("mark_opportunity_lost", "fn"): 2}   # missed "lost": follow-ups to someone who already sold


def labelled(tool: str, flush_at: str) -> bool:
    return tool not in MASKED_BEFORE or flush_at >= CHANGED[tool]


def split_of(row: dict) -> str:
    if row["location_id"] in SPLITS["test_locations"] or row["flush_at"] >= SPLITS["test_since"]:
        return "test"
    return "val" if row["location_id"] in SPLITS["val_locations"] else "train"


def turns(path: str):
    """(row, split) for every turn where the agent actually chose tools."""
    for line in open(path):
        r = json.loads(line)
        if r.get("tools_prod") is None or not r["history"] or not r.get("agent_ran", True):
            continue  # agent never ran (e.g. conversation already closed): no tool choice was made
        split = split_of(r)
        if split == "train" and SPLITS.get("contacts_to_val", True) and zlib.crc32(r["contact_id"].encode()) % 10 == 0:
            split = "val"  # val businesses alone have too few positives per tool; whole contacts move, test is untouched
        yield r, split


def history_text(history: list) -> str:
    return "\n".join(f"{'Customer' if role == 'Inbound' else 'Us'}: {text}" for entry in history for role, text in entry.items())


def context_text(r: dict) -> str:
    """What production knows before the agent runs: the router/reasoning plan and the contact's earlier tool calls.
    Goes AFTER the history: inputs are left-truncated, so the end always survives."""
    plan = r.get("plan_prod") or {}
    plan_line = ", ".join(f"{k}={v}" for k, v in plan.items() if v not in (None, "", "none")) or "no plan logged"
    return f"[Plan] {plan_line}\n" + earlier_text(r)


def earlier_text(r: dict) -> str:
    """The contact's earlier tool calls (made under the dealership's real rules: see PLAN_RULE_READING.md)."""
    prior = r.get("prior_tools") or {}
    done = ", ".join(f"{t} x{n} ({prior['hours_ago'][t]}h ago)" for t, n in sorted(prior.get("counts", {}).items()))
    return f"[Earlier] {prior.get('turns', 0)} agent turns; tools: {done or 'none'}"


def report(rows: list, said_yes) -> None:
    """Per-tool precision/recall against PRODUCTION's choices (not ground truth): held-out business on its own line,
    escalation first. rows need "want" (tools production called) and "location_id"; said_yes(row, tool) -> bool."""
    for name, part in (("held-out business", [r for r in rows if r["location_id"] in SPLITS["test_locations"]]),
                       ("last week, training businesses", [r for r in rows if r["location_id"] not in SPLITS["test_locations"]])):
        print(f"  {name} ({len(part)} turns)")
        for t in ["escalate_to_manager"] + [t for t in TOOLS if t != "escalate_to_manager"]:
            pos = sum(t in r["want"] for r in part)
            tp = sum(t in r["want"] and said_yes(r, t) for r in part)
            fp = sum(t not in r["want"] and said_yes(r, t) for r in part)
            if pos or fp:
                print(f"    {t:24} pos {pos:>4}  precision {tp / (tp + fp) if tp + fp else 0:>4.0%}  recall {tp / pos if pos else 0:>4.0%}")
