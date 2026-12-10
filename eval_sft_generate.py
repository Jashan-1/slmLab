"""Optional: score the fine-tuned model the plain way (generate text, parse it), $0, local, resumable.
Kept because it shows the format drift: count how many answers keep the trained tool order.
The main metric is score_sft.py (forced scoring + frozen thresholds).

    python eval_sft_generate.py [--model models/Qwen3.5-4B-tools-sft-mlx-8bit] [--limit 200]
"""

import argparse
import json
import time

from mlx_lm import generate, load

from build_sft_data import OUT, parse_answer
from common import HERE, TOOLS, report


def in_trained_order(raw: str) -> bool:
    names = [line.split(":")[0].strip() for line in raw.strip().splitlines() if ":" in line]
    return names == TOOLS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/Qwen3.5-4B-tools-sft-mlx-8bit")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    model, tok = load(args.model)
    rows = [json.loads(l) for l in open(OUT / "test.jsonl")][:args.limit]
    out = HERE / "data" / "generate_test.jsonl"
    done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set()
    started, ran = time.time(), 0
    with out.open("a") as f:
        for r in rows:
            if r["log_id"] in done:
                continue
            prompt = tok.apply_chat_template(r["messages"][:2], add_generation_prompt=True, tokenize=False, enable_thinking=False)
            raw = generate(model, tok, prompt, max_tokens=160)
            f.write(json.dumps({"id": r["log_id"], "location_id": r["location_id"], "want": parse_answer(r["messages"][2]["content"]),
                                "got": parse_answer(raw), "raw": raw}) + "\n")
            f.flush()
            ran += 1
            if ran % 25 == 0:
                print(f"{ran + len(done)}/{len(rows)}, {(time.time() - started) / ran:.1f}s each", flush=True)
    res = [json.loads(l) for l in open(out)]
    print(f"{len(res)} test turns; answers in the trained tool order: {sum(in_trained_order(r['raw']) for r in res)}")
    report(res, lambda r, t: t in r["got"])


if __name__ == "__main__":
    assert in_trained_order("\n".join(f"{t}: no" for t in TOOLS)) and not in_trained_order("book_appointment: yes")
    main()
