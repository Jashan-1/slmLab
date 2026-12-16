# slmLab

Can a small local model decide which tools an AI texting agent should call?

This repo fine-tunes **Qwen3.5-4B**, **Qwen3-0.6B** and **LFM3-1.7B** and evaluates them honestly:
- per-tool metrics;
- a held-out customer;
- pre-registered thresholds;
- a write-up of what broke.

The agent is a production AI texting assistant for car dealerships. On every customer message, it picks from 13 tools:
- book an appointment;
- escalate to a manager;
- mark the lead lost;
- snooze;
- opt the customer out;
- and others.

A large hosted model makes that choice today. This is a learning experiment, built in public, and it is not deployed.

**→ Full results and lessons: [RESULTS.md](RESULTS.md)**

## Headline
| | Result on a dealership never seen in training |
|---|---|
| **Qwen3-0.6B classifier**, one narrow job (mark lead lost) | **98% precision, 93% recall**. Works. |
| **Same 0.6B, 5 dealerships held out in turn** (thresholds frozen on other dealerships) | Mark-lost: median **96% precision, 91% recall**, worst 94% precision. Passes the pre-registered bar. Recall depends on production's plan in the input: 34% without it. |
| **LFM3-1.7B classifier**, same setup as the 0.6B | Same mark-lost and snooze scores; finds more bookings (34% vs 8% recall, test split). Training took 12 h vs 7 h. |
| **Qwen3.5-4B, fine-tuned** to pick all 13 tools | Ranks well, but adding the dealership's instructions broke its calibration: it escalated 99% of turns. It also ignores "never" rules. |
| **Synthetic data for 5 rare tools** (902 made-up conversations) | Failed the pre-set rules on D2; Phase 3 closed. |
| **Haiku 5.5 labelling with D2's instructions**: full, trimmed to the relevant paragraphs, or none (550 turns) | Trimming didn't hurt. With the rules, escalation recall is only 28–33% against production. That ceiling is too low, so the rule-reading 0.6B is not pursued. |
| **119-scenario test suite** | The 4B tied the big models on paper while escalating in 116 of 119 scenarios. The suite never penalized extra escalations. |

All numbers measure agreement with production's choices, not ground truth.

## How it works
```
turns.jsonl ──► build_sft_data.py ──► data/sft/{train,valid,test}.jsonl
                                          │
                     notebooks/train_sft_colab.ipynb   (Colab free T4, Unsloth LoRA, ~1 h)
                                          │  qwen35_tools_lora/
                                  merge_adapter.py ──► mlx_lm convert (8-bit)
                                          │
              score_sft.py valid  → per-tool thresholds, frozen
              score_sft.py test   → per-tool precision/recall, held-out business vs the rest
              eval_sft_generate.py → plain generation (shows the format drift)

turns.jsonl ──► train_classifier.py   (the 0.6B / LFM3-1.7B baselines, on a Mac)
```

**Answer format.** The model writes one line per tool, `tool_name: yes|no`, in a fixed order. Every decision is its own trained token. A first try with a JSON list collapsed to always answering `[]`.

**Forced scoring.** After each `tool_name:`, compare P(" yes") with P(" no"), then feed the model's own choice before the next line. You get a probability for every tool, regardless of how the free text would have drifted.

**Split.** By business and by time, never at random:
- **Test:** one whole business, plus the last week for everyone.
- **Validation:** two other businesses, before the test window.
- **Thresholds** are tuned only on validation.

## Run it
```sh
uv venv --python 3.12 && uv pip install -r requirements.txt

# 1. data (runs on the synthetic sample; your real split goes in splits.json, see splits.example.json)
python build_sft_data.py examples/turns.sample.jsonl

# 2. train: open notebooks/train_sft_colab.ipynb in Colab (T4), upload data/sft/train.jsonl + valid.jsonl, download the adapter

# 3. merge + convert for MLX (Apple Silicon)
hf download Qwen/Qwen3.5-4B --local-dir models/Qwen3.5-4B
python merge_adapter.py qwen35_tools_lora models/Qwen3.5-4B-tools-sft
mlx_lm convert --hf-path models/Qwen3.5-4B-tools-sft --mlx-path models/Qwen3.5-4B-tools-sft-mlx-8bit -q --q-bits 8

# 4. evaluate
python score_sft.py valid                     # freeze thresholds BEFORE looking at test
python score_sft.py test                      # main metric
python score_sft.py test --instructions held_out_instructions.txt   # same, with the business's own instructions

# next experiment: Unsloth decision model (not yet run)
python decision_data.py build data/turns.jsonl            # then notebooks/train_decision_colab.ipynb on Colab
python decision_data.py score data/decision/test_preds.jsonl

# baselines: the classifiers
python train_classifier.py examples/turns.sample.jsonl --limit 8 --epochs 1   # dry run, Qwen3-0.6B
python train_classifier.py turns.jsonl --base LiquidAI/LFM3-1.7B --bf16       # LFM3-1.7B
```

## Data format
One JSON object per line. The sample in [examples/turns.sample.jsonl](examples/turns.sample.jsonl) is synthetic.

| Field | Meaning |
|---|---|
| `log_id`, `contact_id` | turn and customer ids |
| `location_id` | the business (dealership); drives the split |
| `flush_at` | date of the turn (`YYYY-MM-DD`); drives the time split |
| `history` | `[{"Outbound": "..."}, {"Inbound": "..."}]`, latest last |
| `tools_prod` | tools production called on this turn (`[]` = reply only); these are the labels |
| `plan_prod` | production's router/reasoning plan before the agent ran (optional) |
| `prior_tools` | `{"turns": n, "counts": {tool: n}, "hours_ago": {tool: h}}` (optional) |
| `agent_ran` | false when no tool choice was made |

## What's not here
The real data was real customer conversations. Neither the data nor anything trained on it is published:
- **No conversations.** The only data in the repo is the synthetic sample.
- **No weights or adapters.**
- **No business names or ids.**
- **No product code:** the rule engine, scenario suite and dealership instructions stay private.

`.gitignore` blocks `data/`, `runs/`, `models/`, `splits.json` and adapters.

## Files
| File | What |
|---|---|
| [common.py](common.py) | tool list, turn → text, split, per-tool report |
| [build_sft_data.py](build_sft_data.py) | step 1: chat-format SFT data |
| [notebooks/train_sft_colab.ipynb](notebooks/train_sft_colab.ipynb) | step 2: LoRA SFT on Colab free |
| [merge_adapter.py](merge_adapter.py) | step 3: merge the adapter into the base |
| [score_sft.py](score_sft.py) | step 4: forced scoring, frozen thresholds, held-out report |
| [eval_sft_generate.py](eval_sft_generate.py) | optional: plain-generation eval and the format-drift count |
| [decision_data.py](decision_data.py) | data for Unsloth's decision model (one yes/no question per tool) and scoring its test predictions |
| [notebooks/train_decision_colab.ipynb](notebooks/train_decision_colab.ipynb) | Unsloth `FastDecisionModel` on Qwen3.5: one forward pass for all 13 tools, calibrated on valid |
| [train_classifier.py](train_classifier.py) | the multi-label classifier baselines (Qwen3-0.6B, LFM3-1.7B) |
| [lfm3_seqcls.py](lfm3_seqcls.py) | adds the sequence-classification class transformers lacks for LFM3 |
| [evaluate.py](evaluate.py) | PLAN.md Phase 1: rotated held-out splits and the report (benchmark, median, worst dealership, cost); `ap`: threshold-free average precision for saved checkpoints |
| [gen_synthetic.py](gen_synthetic.py) | PLAN.md Phase 3: made-up conversations for the 5 rare tools (Bedrock Haiku), training only |
| [rules.py](rules.py) | PLAN_RULE_READING.md steps 2–3: prompts → rules blocks, hosted-model labels, agreement with production |
| [PLAN.md](PLAN.md) | evaluation across rotated held-out dealers (done), cost-weighted mistakes, synthetic data for rare tools (closed) |
| [PLAN_RULE_READING.md](PLAN_RULE_READING.md) | a 0.6B classifier that reads dealership rules: not pursued (PLAN.md step 18) |
| [results/](results/) | frozen thresholds and both classifiers' metrics (numbers only) |
