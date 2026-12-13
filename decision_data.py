"""Data for Unsloth's decision model (FastDecisionModel): one forward pass answers a yes/no question per tool.

    build: turns -> data/decision/{train,valid,test}.jsonl, rows of {state, questions, gold} as the notebook expects
           (questions and gold as JSON strings; test rows also keep log_id and location_id for scoring)
    score: the notebook's test predictions -> per-tool precision/recall, held-out business vs the rest

    python decision_data.py build data/turns.jsonl [--train-rows 4000] [--no-plan]
    python decision_data.py score data/decision/test_preds.jsonl

Train rows are a random sample, not rebalanced: calibration then learns how often each tool really fires.
Calibration runs on the valid split (other businesses), the same place every other model here tuned its thresholds.
"""

import argparse
import json
import random

from common import HERE, TOOL_NOTES, TOOLS, context_text, earlier_text, history_text, report, turns

OUT = HERE / "data" / "decision"
MAX_MESSAGES = 8  # recent history; the notebook reads up to 2,048 tokens including the 13 questions
VALID_ROWS = 1000  # calibration set; all of valid is slow to score on a free T4
QUESTIONS = json.dumps({t: {"type": "noul", "instructions": f"Should the assistant call {t} ({TOOL_NOTES[t]}) on this turn?"}
                        for t in TOOLS})


def state(r: dict, plan: bool) -> str:
    return (f"Car dealership texting assistant. Conversation (latest message last):\n{history_text(r['history'][-MAX_MESSAGES:])}"
            f"\n\n{context_text(r) if plan else earlier_text(r)}")


def build(args):
    random.seed(0)
    rows = {"train": [], "val": [], "test": []}
    for r, split in turns(args.turns):
        row = {"state": state(r, not args.no_plan), "questions": QUESTIONS,
               "gold": json.dumps({t: t in r["tools_prod"] for t in TOOLS})}
        rows[split].append({**row, "log_id": r["log_id"], "location_id": r["location_id"]} if split == "test" else row)
    for k in ("train", "val"):
        random.shuffle(rows[k])
    rows["train"], rows["val"] = rows["train"][:args.train_rows], rows["val"][:VALID_ROWS]
    OUT.mkdir(parents=True, exist_ok=True)
    for split, name in (("train", "train"), ("val", "valid"), ("test", "test")):
        with (OUT / f"{name}.jsonl").open("w") as f:
            for row in rows[split]:
                f.write(json.dumps(row) + "\n")
    print({k: len(v) for k, v in rows.items()}, "| train rows with a tool:",
          sum(any(json.loads(r["gold"]).values()) for r in rows["train"]))


def score(args):
    """test_preds.jsonl rows: {"log_id", "location_id", "answers": {tool: True/False}, "probabilities": {...}}."""
    preds = [json.loads(l) for l in open(args.preds)]
    gold = {r["log_id"]: json.loads(r["gold"]) for r in map(json.loads, open(OUT / "test.jsonl"))}
    rows = [{**p, "want": [t for t, y in gold[p["log_id"]].items() if y]} for p in preds]
    print(f"== {len(rows)} test turns, decision model (calibrated, answer = its own yes/no): agreement with PRODUCTION ==")
    report(rows, lambda r, t: bool(r["answers"][t]))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("turns")
    b.add_argument("--train-rows", type=int, default=4000, help="random sample; free Colab sessions are time-limited, start small")
    b.add_argument("--no-plan", action="store_true", help="leave out production's plan, which leaks its decision (PLAN_RULE_READING.md)")
    s = sub.add_parser("score")
    s.add_argument("preds")
    args = parser.parse_args()
    build(args) if args.cmd == "build" else score(args)


if __name__ == "__main__":
    q = json.loads(QUESTIONS)
    assert list(q) == TOOLS and all(v["type"] == "noul" for v in q.values())
    main()
