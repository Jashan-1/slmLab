"""Step 4: forced scoring of the fine-tuned Qwen3.5-4B (MLX), $0, local, resumable.

Instead of parsing free text, read P(yes) for every tool: after each `tool:` compare the ' yes' and ' no' logits,
then feed the model's own greedy choice before the next line. Free-text answers drifted (61% reordered or cut the
yes/no lines); forced scoring cannot.

    valid: score valid, pick a per-tool threshold there (best F1), freeze it in results/sft_thresholds.json
    test:  score the test turns with the FROZEN thresholds, held-out business vs last week of the others
           --instructions FILE adds a business's own instructions to the system prompt (the "with instructions" run)

    python score_sft.py valid
    python score_sft.py test [--instructions held_out_instructions.txt] [--model models/Qwen3.5-4B-tools-sft-mlx-8bit]
"""

import argparse
import json
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from build_sft_data import OUT, SYSTEM, parse_answer
from common import HERE, SPLITS, TOOLS, report

THRESHOLDS = HERE / "results" / "sft_thresholds.json"
MIN_POSITIVES_TO_TUNE = 5  # what produced results/sft_thresholds.json. Lesson: use ~30, or 0.5 below that.


def yes_probs(model, tok, messages: list) -> dict:
    yes_id, no_id = tok.encode(" yes")[0], tok.encode(" no")[0]
    prompt = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    cache = make_prompt_cache(model)
    model(mx.array([tok.encode(prompt)]), cache=cache)
    out = {}
    for i, t in enumerate(TOOLS):
        logits = model(mx.array([tok.encode(("\n" if i else "") + f"{t}:")]), cache=cache)[0, -1]
        p = mx.softmax(logits[mx.array([yes_id, no_id])].astype(mx.float32)).tolist()[0]
        out[t] = p
        model(mx.array([[yes_id if p >= 0.5 else no_id]]), cache=cache)
    return out


def run(model, tok, name: str, rows: list) -> list:
    """rows: (id, messages, extra). Cached in data/scores_<name>.jsonl, so a stop loses nothing."""
    path = HERE / "data" / f"scores_{name}.jsonl"
    done = {json.loads(l)["id"]: json.loads(l) for l in open(path)} if path.exists() else {}
    started, ran = time.time(), 0
    with path.open("a") as f:
        for rid, messages, extra in rows:
            if rid in done:
                continue
            done[rid] = {"id": rid, "p": yes_probs(model, tok, messages), **extra}
            f.write(json.dumps(done[rid]) + "\n")
            f.flush()
            ran += 1
            if ran % 25 == 0:
                print(f"  {name}: {len(done)}/{len(rows)}, {(time.time() - started) / ran:.1f}s each", flush=True)
    return [done[rid] for rid, _, _ in rows]


def tune(valid: list) -> dict:
    """Per tool, the threshold with the best F1 on valid; 0.5 where valid has too few positives to tune."""
    out = {}
    for t in TOOLS:
        pos = sum(t in r["want"] for r in valid)
        best = (0.0, 0.5)
        for th in [x / 100 for x in range(5, 96, 5)]:
            tp = sum(t in r["want"] and r["p"][t] >= th for r in valid)
            fp = sum(t not in r["want"] and r["p"][t] >= th for r in valid)
            best = max(best, (2 * tp / (2 * tp + fp + (pos - tp)) if pos else 0, th))
        out[t] = best[1] if pos >= MIN_POSITIVES_TO_TUNE else 0.5
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["valid", "test"])
    parser.add_argument("--model", default="models/Qwen3.5-4B-tools-sft-mlx-8bit")
    parser.add_argument("--instructions", help="text file: the business's own instructions, appended to the system prompt")
    args = parser.parse_args()
    model, tok = load(args.model)

    if args.mode == "valid":
        valid = [json.loads(l)["messages"] for l in open(OUT / "valid.jsonl")]
        valid = run(model, tok, "valid", [(i, m[:2], {"want": parse_answer(m[2]["content"])}) for i, m in enumerate(valid)])
        th = tune(valid)
        THRESHOLDS.write_text(json.dumps(th, indent=2))
        print("frozen thresholds:", {t: v for t, v in th.items() if v != 0.5} or "all 0.5")
        return

    th = json.loads(THRESHOLDS.read_text())  # chosen on valid BEFORE looking at test
    system, name = SYSTEM, "test"
    if args.instructions:
        system += f"\n\nThis dealership's instructions (follow them when deciding):\n{open(args.instructions).read().strip()}"
        name = "test_instructions"
    rows = [json.loads(l) for l in open(OUT / "test.jsonl")]
    if args.instructions:  # instructions belong to the held-out business only
        rows = [r for r in rows if r["location_id"] in SPLITS["test_locations"]]
    done = run(model, tok, name, [(r["log_id"], [{"role": "system", "content": system}, r["messages"][1]],
                                   {"want": parse_answer(r["messages"][2]["content"]), "location_id": r["location_id"]})
                                  for r in rows])
    print(f"\n== {len(done)} test turns, forced scoring + frozen thresholds: agreement with PRODUCTION's choices ==")
    report(done, lambda r, t: r["p"][t] >= th[t])


if __name__ == "__main__":
    main()
