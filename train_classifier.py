"""The small baselines: Qwen3-0.6B (or LFM3-1.7B) + LoRA + one yes/no output per tool (multi-label classifier),
on a Mac (MPS) or CPU.

Labels: the tools production's agent called on the turn ([] = reply only). Input: history + plan, left-truncated.
Per tool, the threshold is frozen on validation by the rules pre-registered in PLAN.md (see pick_thresholds).
The test split is scored once, at the end. Rotated splits: SPLITS=data/splits/D2.json ... --run-dir runs/D2.

    python train_classifier.py examples/turns.sample.jsonl [--epochs 3] [--limit 40 --epochs 1]
    python train_classifier.py turns.jsonl --base LiquidAI/LFM3-1.7B --bf16
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from common import COSTS, HERE, SPLITS, TOOLS, context_text, earlier_text, history_text, labelled, turns
from gen_synthetic import TARGETS

BASE = "Qwen/Qwen3-0.6B"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
# Micro-batch 2 x accumulation 8 = 16; bigger micro-batches pushed an 18 GB Mac into swap.
MAX_LEN, MICRO_BATCH, ACCUM, LR = 768, 2, 8, 2e-4
MIN_VAL_POSITIVES = 30  # fewer validation positives: no tuned threshold, 0.5
TARGET_PRECISION = 0.95
COST_TUNED = ("escalate_to_manager", "mark_opportunity_lost")  # the two tools with staff-minute costs
POS_WEIGHT = 5.0  # each tool is rare next to "reply only"
# LFM3 is half short-conv blocks: adapt their in/out projections too, not just its attention layers.
LORA_TARGETS = {"qwen": ["q_proj", "k_proj", "v_proj", "o_proj"],
                "lfm3": ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj"]}


CONTEXT = {"plan": context_text, "earlier": earlier_text, "none": lambda r: ""}  # PLAN_RULE_READING.md step 0: baselines without [Plan]


def load(path: str, context: str = "plan") -> dict:
    splits = {"train": [], "val": [], "test": []}
    for r, split in turns(path):
        splits[split].append({"log_id": r["log_id"], "location_id": r["location_id"], "text": (history_text(r["history"]) + "\n" + CONTEXT[context](r)).rstrip(),
                              "labels": labels(r)})
    return splits


def labels(r: dict) -> list:
    """-1 = masked, no loss and no metric: the tool didn't exist yet, or the row is synthetic and the tool isn't one it
    was generated for (its yes and no labels there are made up; PLAN.md step 8)."""
    return [float(t in r["tools_prod"]) if labelled(t, r["flush_at"]) and (t in TARGETS or not r.get("synthetic")) else -1.0 for t in TOOLS]


def wilson(k: int, n: int) -> list:
    if not n:
        return [0.0, 1.0]
    p, z = k / n, 1.96
    centre, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((centre - half) / (1 + z * z / n), 3), round((centre + half) / (1 + z * z / n), 3)]


def masked_bce(loss_fn, logits, labels):
    """BCE over the labels that exist; masked (-1) entries add nothing."""
    keep = (labels >= 0).float()
    return (loss_fn(logits, labels.clamp(min=0)) * keep).sum() / keep.sum().clamp(min=1)


def at_threshold(probs: list, labels: list, t: float) -> dict:
    pairs = [(p, y) for p, y in zip(probs, labels) if y >= 0]  # masked labels (-1) count nowhere
    tp = sum(p >= t and y for p, y in pairs)
    fp = sum(p >= t and not y for p, y in pairs)
    fn = sum(p < t and y for p, y in pairs)
    return {"threshold": t, "tp": tp, "false_yes": fp, "missed_yes": fn, "precision": tp / (tp + fp) if tp + fp else 1.0,
            "precision_ci95": wilson(tp, tp + fp), "recall": tp / (tp + fn) if tp + fn else 0.0}


def batches(rows: list, tokenizer, shuffle: bool):
    """Length-grouped batches: less padding, much faster on MPS."""
    order = list(range(len(rows)))
    if shuffle:
        random.shuffle(order)
    for start in range(0, len(order), MICRO_BATCH * 50):
        chunk = sorted(order[start:start + MICRO_BATCH * 50], key=lambda i: len(rows[i]["text"]))
        groups = [chunk[i:i + MICRO_BATCH] for i in range(0, len(chunk), MICRO_BATCH)]
        if shuffle:
            random.shuffle(groups)
        for g in groups:
            enc = tokenizer([rows[i]["text"] for i in g], return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN)
            yield g, enc.to(DEVICE), torch.tensor([rows[i]["labels"] for i in g], device=DEVICE)


@torch.no_grad()
def predict(model, tokenizer, rows: list, loss_fn) -> tuple:
    model.eval()
    probs, loss_sum = [None] * len(rows), 0.0
    for idx, enc, labels in batches(rows, tokenizer, shuffle=False):
        logits = model(**enc).logits.float()
        loss_sum += masked_bce(loss_fn, logits, labels).item() * len(idx)
        for i, p in zip(idx, torch.sigmoid(logits).tolist()):
            probs[i] = p
    return probs, loss_sum / len(rows)


def at_recall(probs: list, rows: list, k: int, target: float = 0.7) -> dict:
    """Tool k at the highest threshold that still reaches the target recall (PLAN_RULE_READING.md criterion 2)."""
    p, y = [x[k] for x in probs], [r["labels"][k] for r in rows]
    return next((c for c in (at_threshold(p, y, t / 100) for t in range(99, 0, -1)) if c["recall"] >= target), None)


def f1(c: dict) -> float:
    return 2 * c["tp"] / (2 * c["tp"] + c["false_yes"] + c["missed_yes"]) if c["tp"] else 0.0


def pick_thresholds(probs: list, rows: list) -> dict:
    """PLAN.md pre-registration, per tool on validation: under 30 positives -> 0.5; escalation and mark-lost -> lowest
    staff-minute cost; the rest -> highest recall at >= TARGET_PRECISION, else best F1 (pos_weight makes 0.5 over-claim)."""
    out = {}
    for k, tool in enumerate(TOOLS):
        p, y = [x[k] for x in probs], [r["labels"][k] for r in rows]
        grid = [at_threshold(p, y, t / 100) for t in range(1, 100)]
        if sum(v > 0 for v in y) < MIN_VAL_POSITIVES:
            c, rule = at_threshold(p, y, 0.5), "under 30 positives: 0.5"
        elif tool in COST_TUNED:
            cost = lambda c: c["false_yes"] * COSTS[(tool, "fp")] + c["missed_yes"] * COSTS[(tool, "fn")]
            c, rule = min(grid, key=lambda c: (cost(c), -c["threshold"])), "lowest staff-minutes"
        else:
            ok = [c for c in grid if c["precision"] >= TARGET_PRECISION and c["tp"]]
            c, rule = ((max(ok, key=lambda c: (c["recall"], -c["threshold"])), f"recall at {TARGET_PRECISION:.0%} precision")
                       if ok else (max(grid, key=lambda c: (f1(c), c["threshold"])), "best F1"))
        out[tool] = {**c, "rule": rule}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("turns")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--limit", type=int, help="dry run: keep N rows per split")
    parser.add_argument("--run-dir", default=str(HERE / "runs" / "classifier"))
    parser.add_argument("--base", default=BASE, help="e.g. LiquidAI/LFM3-1.7B")
    parser.add_argument("--bf16", action="store_true", help="base weights in bf16 (LoRA stays fp32): ~half the memory")
    parser.add_argument("--context", choices=CONTEXT, default="plan", help="what follows the history: [Plan]+[Earlier], [Earlier] only, or nothing")
    args = parser.parse_args()
    random.seed(0)
    torch.manual_seed(0)
    run_dir = Path(args.run_dir)

    data = load(args.turns, args.context)
    if args.limit:
        data = {k: v[:args.limit] for k, v in data.items()}
    positives = {t: sum(r["labels"][k] > 0 for r in data["train"]) for k, t in enumerate(TOOLS)}
    print({k: len(v) for k, v in data.items()}, "train positives", positives, flush=True)

    lfm3 = "lfm3" in args.base.lower()
    if lfm3:
        import lfm3_seqcls  # noqa: F401  registers the classifier class transformers lacks
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    tokenizer.truncation_side = "left"
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base, num_labels=len(TOOLS), problem_type="multi_label_classification",
        dtype=torch.bfloat16 if args.bf16 else torch.float32)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(task_type="SEQ_CLS", r=16, lora_alpha=32, lora_dropout=0.05,
                                             target_modules=LORA_TARGETS["lfm3" if lfm3 else "qwen"])).to(DEVICE)

    steps = args.epochs * math.ceil(len(data["train"]) / MICRO_BATCH / ACCUM)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.05 * steps), steps)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.full((len(TOOLS),), POS_WEIGHT, device=DEVICE), reduction="none")
    run_dir.mkdir(parents=True, exist_ok=True)
    history, started = [], time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        for n, (_, enc, labels) in enumerate(batches(data["train"], tokenizer, shuffle=True), 1):
            loss = masked_bce(loss_fn, model(**enc).logits.float(), labels)
            (loss / ACCUM).backward()
            if n % ACCUM == 0:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            if n % 100 == 0:
                print(f"epoch {epoch} batch {n} loss {loss.item():.4f} {(time.time() - started) / 60:.1f} min", flush=True)
        probs, val_loss = predict(model, tokenizer, data["val"], loss_fn)
        thresholds = pick_thresholds(probs, data["val"])
        model.save_pretrained(run_dir / f"epoch_{epoch}")
        escalation = at_recall(probs, data["val"], TOOLS.index("escalate_to_manager"))
        history.append({"epoch": epoch, "val_loss": val_loss, "thresholds": thresholds, "escalation_at_70_recall": escalation})
        print(f"epoch {epoch}: escalation at 70% recall {escalation}", flush=True)
        print(f"epoch {epoch}: val loss {val_loss:.4f}, val precision/recall "
              f"{ {t: (round(c['precision'], 2), round(c['recall'], 2), c['rule']) for t, c in thresholds.items()} }", flush=True)

    chosen = min(history, key=lambda h: h["val_loss"])
    model.load_adapter(str(run_dir / f"epoch_{chosen['epoch']}"), adapter_name="chosen")
    model.set_adapter("chosen")
    probs, _ = predict(model, tokenizer, data["test"], loss_fn)
    test = {}
    for k, tool in enumerate(TOOLS):
        y, t = [r["labels"][k] for r in data["test"]], chosen["thresholds"][tool]
        test[tool] = {"positives": sum(v > 0 for v in y), **(at_threshold([x[k] for x in probs], y, t["threshold"]) if t else {"claimed": "never"})}
        print(f"{tool:26} {test[tool]}")
    # PLAN_RULE_READING.md criterion 2: held-out business only, at the threshold that reached 70% recall on validation
    k, esc = TOOLS.index("escalate_to_manager"), chosen["escalation_at_70_recall"]
    held = [i for i, r in enumerate(data["test"]) if r["location_id"] in SPLITS["test_locations"]]
    if esc and held:
        test["escalation_held_out_at_val_70_recall"] = at_threshold(
            [probs[i][k] for i in held], [data["test"][i]["labels"][k] for i in held], esc["threshold"])
        print("escalation, held-out business, frozen 70%-recall threshold:", test["escalation_held_out_at_val_70_recall"])
    with open(run_dir / "test_preds.jsonl", "w") as f:  # input to evaluate.py report: decisions at frozen thresholds
        for r, p in zip(data["test"], probs):
            f.write(json.dumps({"log_id": r["log_id"], "probs": [round(x, 4) for x in p],
                                "yes": [t for k, t in enumerate(TOOLS) if chosen["thresholds"][t] and p[k] >= chosen["thresholds"][t]["threshold"]]}) + "\n")
    (run_dir / "metrics.json").write_text(json.dumps({"base": args.base, "bf16": args.bf16, "context": args.context, "tools": TOOLS, "history": history,
                                                      "chosen_epoch": chosen["epoch"], "test": test}, indent=2))


if __name__ == "__main__":
    assert at_threshold([0.9, 0.2], [1, 0], 0.5)["precision"] == 1.0
    assert [labels({"synthetic": True, "tools_prod": ["update_appointment"], "flush_at": "2026-11-25"})[TOOLS.index(t)] for t in ("escalate_to_manager", "update_appointment")] == [-1, 1]  # synthetic: only the 5 targets train
    assert at_threshold([0.9, 0.9, 0.2], [1, -1, 0], 0.5)["false_yes"] == 0  # masked label: not a false yes
    assert at_threshold([0.9], [-1], 0.5)["tp"] == 0  # all masked
    rows = [{"labels": [0.0 if t == "search_history" else float(i < 40) for t in TOOLS]} for i in range(100)]
    th = pick_thresholds([[0.9 if i < 40 else 0.1] * len(TOOLS) for i in range(100)], rows)
    assert th["escalate_to_manager"]["rule"] == "lowest staff-minutes" and th["escalate_to_manager"]["false_yes"] == 0
    assert th["book_appointment"]["rule"] == "recall at 95% precision" and th["book_appointment"]["recall"] == 1.0
    assert th["search_history"]["rule"] == "under 30 positives: 0.5"
    noisy = pick_thresholds([[0.9 if i < 60 else 0.1] * len(TOOLS) for i in range(100)], rows)  # 40 right, 20 false yes
    assert noisy["book_appointment"]["rule"] == "best F1"
    bce = torch.nn.BCEWithLogitsLoss(reduction="none")
    assert torch.isclose(masked_bce(bce, torch.tensor([[2.0, -9.0]]), torch.tensor([[1.0, -1.0]])), bce(torch.tensor([2.0]), torch.tensor([1.0]))[0])
    assert at_recall([[0.9], [0.6], [0.2]], [{"labels": [1]}, {"labels": [0]}, {"labels": [1]}], 0, 0.5)["threshold"] == 0.9
    main()
