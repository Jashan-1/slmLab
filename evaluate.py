"""PLAN.md Phase 1: the evaluation every model is judged by. All numbers are agreement with PRODUCTION's choices.

    python evaluate.py splits data/turns.jsonl    # data/splits/D1..D8.json + ranks.json (private: real ids)
    python evaluate.py plan data/turns.jsonl > data/plan_preds.jsonl    # production's own router plan, a free predictor
    python evaluate.py report data/turns.jsonl D1=runs/D1/test_preds.jsonl D2=runs/D2/test_preds.jsonl ...
    python evaluate.py report data/turns.jsonl data/plan_preds.jsonl    # an untrained predictor: one file for every split
    SPLITS=data/splits/D2.json python evaluate.py ap data/turns.jsonl runs/D2_earlier/epoch_1 ... --out runs/ap_post_hoc.json
        # post hoc: threshold-free average precision per tool for saved checkpoints (needs torch, peft, sklearn)

Train a model on a rotated split with SPLITS=data/splits/D3.json. Predictions are one JSON row per test turn,
{"log_id": ..., "yes": [tools]}, decided at thresholds frozen on that split's own validation.
Dealerships are named by size rank (D1 = most turns), never by id. Only the held-out dealership's turns count for its
split; the time cut (the training dealerships' last week) comes from the benchmark split, today's held-out D2.
"""

import argparse
import collections
import json
import statistics
from pathlib import Path

from common import CHANGED, COSTS, HERE, MASKED_BEFORE, SPLITS, TOOLS, labelled, turns

OUT = HERE / "data" / "splits"
MIN_TURNS, MIN_LOST = 450, 20  # big enough to be held out (PLAN.md "The data today")
ORDER = ["escalate_to_manager"] + [t for t in TOOLS if t != "escalate_to_manager"]


def splits(args):
    rows = [r for r, _ in turns(args.turns)]
    n = collections.Counter(r["location_id"] for r in rows)
    lost = collections.Counter(r["location_id"] for r in rows if "mark_opportunity_lost" in r["tools_prod"])
    ranks = {f"D{i}": loc for i, (loc, _) in enumerate(n.most_common(), 1)}
    large = [d for d, loc in ranks.items() if n[loc] >= MIN_TURNS and lost[loc] >= MIN_LOST]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ranks.json").write_text(json.dumps({"ranks": ranks, "large": large}, indent=1))
    for d in large:
        val = [v for v in large if v != d][-2:]  # the two smallest other large dealerships
        (OUT / f"{d}.json").write_text(json.dumps({"test_locations": [ranks[d]], "val_locations": [ranks[v] for v in val],
                                                   "test_since": SPLITS["test_since"],
                                                   "contacts_to_val": False}, indent=1))  # PLAN.md: validation dealerships only
        print(f"{d}: test {d} ({n[ranks[d]]} turns, {lost[ranks[d]]} lost), validation {' + '.join(val)}")
    bench = benchmark(ranks)
    assert sorted(json.loads((OUT / f"{bench}.json").read_text())["val_locations"]) == sorted(SPLITS["val_locations"]), \
        "the rotated split for the benchmark dealership differs from splits.json"
    print(f"benchmark: {bench}, same test and validation dealerships as splits.json")


def benchmark(ranks: dict) -> str:
    return next(d for d, loc in ranks.items() if loc in SPLITS["test_locations"])


def plan(args):
    for r, _ in turns(args.turns):
        # real plans name a tool in closing_action (mark-lost, snooze, opt-out); recommended_action is free text
        print(json.dumps({"log_id": r["log_id"], "yes": [v for v in (r.get("plan_prod") or {}).values() if v in TOOLS]}))


def score(rows: list, yes: dict, tool: str, when: "str | None" = None) -> dict:
    """One tool on rows; when = "before"/"after" its CHANGED date. Masked labels count nowhere."""
    keep = [r for r in rows if labelled(tool, r["flush_at"])
            and (when is None or (r["flush_at"] >= CHANGED[tool]) == (when == "after"))]
    tp = sum(tool in r["tools_prod"] and tool in yes[r["log_id"]] for r in keep)
    fp = sum(tool not in r["tools_prod"] and tool in yes[r["log_id"]] for r in keep)
    fn = sum(tool in r["tools_prod"] and tool not in yes[r["log_id"]] for r in keep)
    return {"turns": len(keep), "pos": tp + fn, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None}


def cost_per_1000(rows: list, yes: dict):
    if any(v is None for v in COSTS.values()):
        return None
    return 1000 * sum(score(rows, yes, t)[kind] * c for (t, kind), c in COSTS.items()) / len(rows)


def pct(x) -> str:
    return "  -" if x is None else f"{x:>4.0%}"


def pr(s) -> str:
    return "-" if s is None else f"{pct(s['precision'])} / {pct(s['recall'])} {s['pos']:>4}"


def report(args):
    ranks = json.loads((OUT / "ranks.json").read_text())
    loc_rank = {loc: d for d, loc in ranks["ranks"].items()}
    chars = json.loads((HERE / "data" / "prompt_chars.json").read_text())
    rows = collections.defaultdict(list)
    for r, _ in turns(args.turns):
        rows[loc_rank[r["location_id"]]].append(r)
    single = len(args.preds) == 1 and "=" not in args.preds[0]
    files = {d: args.preds[0] for d in ranks["large"]} if single else dict(p.split("=", 1) for p in args.preds)
    yes = {d: {p["log_id"]: set(p.get("yes") or [t for t, v in p.get("answers", {}).items() if v]) for p in map(json.loads, open(f))}
           for d, f in files.items()}
    for d in yes:
        missing = [r["log_id"] for r in rows[d] if r["log_id"] not in yes[d]]
        assert not missing, f"{d}: {len(missing)} held-out turns have no prediction"
    bench = benchmark(ranks["ranks"])
    held = {d: rows[d] for d in yes}
    timecut = [r for d, rs in rows.items() if d != bench for r in rs if r["flush_at"] >= SPLITS["test_since"]] if bench in yes else []

    print(f"== {len(held)} of {len(ranks['large'])} rotated splits. Agreement with PRODUCTION, not ground truth. ==")
    print(f"{'tool':37} {'benchmark ' + bench:>17}   {'median P / R':>12}   {'worst P':>11} {'worst R':>11}   {'time cut':>14}")
    for tool in ORDER:
        for when in [None] + (["before", "after"] if tool in CHANGED and tool not in MASKED_BEFORE else []):
            per = {d: score(rs, yes[d], tool, when) for d, rs in held.items()}
            if not any(s["pos"] or s["fp"] for s in per.values()):
                continue
            name = tool + ("" if when is None else f" {'<' if when == 'before' else '>='}{CHANGED[tool]}")
            b = per.get(bench)
            ps = {d: s["precision"] for d, s in per.items() if s["precision"] is not None}
            rs_ = {d: s["recall"] for d, s in per.items() if s["recall"] is not None}
            # the lowest dealership by rank; "+n" = n more tie with it
            worst = lambda m: (f"{pct(min(m.values()))} {min(m, key=m.get):>3}{'+' + str(list(m.values()).count(min(m.values())) - 1) if list(m.values()).count(min(m.values())) > 1 else '':<3}"
                               if m else f"{'-':>11}")
            t = score(timecut, yes[bench], tool, when) if timecut else None
            print(f"{name:37} {pr(b):>17}   "
                  f"{pct(statistics.median(ps.values()) if ps else None)} / {pct(statistics.median(rs_.values()) if rs_ else None)}   "
                  f"{worst(ps)} {worst(rs_)}   "
                  f"{pr(t):>14}")
    print("\nper held-out dealership (prompt length is today's, not necessarily the one in force; 8 points are a hint)")
    print(f"{'':4} {'turns':>6} {'prompt':>7}   {'escalation P / R':>16}   {'mark-lost P / R':>15}   {'staff-min / 1k':>15}")
    for d, rs in held.items():
        e, m, c = score(rs, yes[d], "escalate_to_manager"), score(rs, yes[d], "mark_opportunity_lost"), cost_per_1000(rs, yes[d])
        print(f"{d:4} {len(rs):>6} {chars.get(ranks['ranks'][d], 0):>7,}   {pct(e['precision'])} / {pct(e['recall'])}"
              f"        {pct(m['precision'])} / {pct(m['recall'])}       {'not set' if c is None else f'{c:15.1f}'}")


def ap(args):
    """Average precision per tool on the split's test turns, one entry per checkpoint ("run/epoch_N")."""
    import torch
    from peft import PeftModel
    from sklearn.metrics import average_precision_score
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import train_classifier as tc
    rows = tc.load(args.turns, args.context)["test"]
    tok = AutoTokenizer.from_pretrained(tc.BASE)
    tok.truncation_side = "left"
    out = {}
    for ckpt in map(Path, args.checkpoints):
        base = AutoModelForSequenceClassification.from_pretrained(tc.BASE, num_labels=len(TOOLS), problem_type="multi_label_classification",
                                                                  dtype=torch.bfloat16)  # as trained (--bf16)
        base.config.pad_token_id = tok.pad_token_id
        probs, _ = tc.predict(PeftModel.from_pretrained(base, ckpt).to(tc.DEVICE), tok, rows, torch.nn.BCEWithLogitsLoss(reduction="none"))
        scores = {}
        for k, t in enumerate(TOOLS):
            pairs = [(p[k], r["labels"][k]) for p, r in zip(probs, rows) if r["labels"][k] >= 0]  # masked labels count nowhere
            scores[t] = average_precision_score([y for _, y in pairs], [p for p, _ in pairs]) if any(y for _, y in pairs) else None
        out[f"{ckpt.parent.name}/{ckpt.name}"] = scores
        print(ckpt, {t: round(v, 3) for t, v in scores.items() if v is not None}, flush=True)
    Path(args.out).write_text(json.dumps(out, indent=1))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("splits", "plan", "report", "ap"):
        p = sub.add_parser(name)
        p.add_argument("turns")
    sub.choices["report"].add_argument("preds", nargs="+", help="D1=path ... (one per split), or one path for all")
    sub.choices["ap"].add_argument("checkpoints", nargs="+", help="adapter dirs, e.g. runs/D2_earlier/epoch_1")
    sub.choices["ap"].add_argument("--context", default="earlier", help="must match how the checkpoints were trained")
    sub.choices["ap"].add_argument("--out", required=True)
    args = parser.parse_args()
    {"splits": splits, "plan": plan, "report": report, "ap": ap}[args.cmd](args)


if __name__ == "__main__":
    t = [{"log_id": 1, "flush_at": "2026-11-01", "tools_prod": ["note_for_staff"]},
         {"log_id": 2, "flush_at": "2026-11-20", "tools_prod": ["note_for_staff", "snooze_contact"]},
         {"log_id": 3, "flush_at": "2026-11-01", "tools_prod": []}]
    y = {1: set(), 2: {"note_for_staff", "snooze_contact"}, 3: {"snooze_contact"}}
    assert score(t, y, "note_for_staff") == {"turns": 1, "pos": 1, "fp": 0, "fn": 0, "precision": 1.0, "recall": 1.0}
    assert score(t, y, "snooze_contact", "before")["fp"] == 1 and score(t, y, "snooze_contact", "after")["recall"] == 1.0
    main()
