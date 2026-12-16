# Results: can a small model pick an AI agent's tools?

**Setup.** A production AI texting assistant for car dealerships decides, on every customer message, which of 13 tools to call: book an appointment, escalate to a manager, mark the lead lost, snooze, opt out, and so on. Today a large hosted model makes that choice.

**The question.** Can a small local model make the same choice?

**What "correct" means.** Every number below is **agreement with production's tool choices**. Those choices are the labels, and they are not ground truth.

**Main test.** One whole dealership (2,705 turns) was **held out** of training entirely. The other dealerships' last week of traffic was held out as well.

## What worked: a narrow 0.6B classifier
A Qwen3-0.6B classifier with one yes/no output per tool, trained on a Mac. On the held-out dealership it scored:

| Tool | Positives | Precision | Recall |
|---|---|---|---|
| mark_opportunity_lost | 120 | **98%** | **93%** |
| snooze_contact | 75 | 94% | 65% |
| book_appointment | 118 | 100% | 8% |
| escalate_to_manager | 433 | 60% | 1% |

- It is very good at one narrow, frequent decision (marking a lead lost).
- Elsewhere it is cautious to the point of uselessness: it rarely says yes at all.
- That makes it a candidate "second opinion" for a single action, not a tool picker.

### Hand-checking its disagreements: the second opinion is dropped
On the held-out dealership the 0.6B disagreed with production on mark-lost 10 times. I labelled each by hand ("should this lead be marked lost?") against a rule fixed before labelling: count production's mistakes among the 8 leads production marked lost and the 0.6B didn't. 5 or more: pursue the second opinion; 2 or fewer: drop it; in between: label 20 more.

| Disagreement | Production right | Production wrong |
|---|---|---|
| Production said lost, 0.6B said no (8) | 6 | 2 |
| 0.6B said lost, production said no (2) | 1 | 1 |

- **2 production mistakes out of 8: dropped.** Where the two disagree, production is usually the one that's right.
- Ten hand labels are a small sample; the rule was set in advance so that a small sample still gives a decision.

### A bigger classifier: LFM3-1.7B
Same classifier and data, with LiquidAI's LFM3-1.7B as the base instead of Qwen3-0.6B.
- LFM3 is a hybrid: half its blocks are short convolutions, so the LoRA also covers their in/out projections.
- transformers has no classification class for LFM3; [lfm3_seqcls.py](lfm3_seqcls.py) adds one.

Whole test split (held-out business plus last week), precision / recall:

| Tool | Positives | Qwen3-0.6B | LFM3-1.7B |
|---|---|---|---|
| mark_opportunity_lost | 166 | 98 / 95 | 95 / 95 |
| snooze_contact | 143 | 96 / 71 | 97 / 71 |
| book_appointment | 147 | 100 / 8 | 96 / **34** |
| get_specific_date_slots | 290 | 86 / 2 | 96 / **9** |
| escalate_to_manager | 541 | 71 / 1 | 70 / 6 |
| Training time (Mac, MPS) | | ~7 h | ~12 h (bf16) |

- **Same on the frequent, easy decisions.** Mark-lost and snooze barely move.
- **Better on bookings.** Booking recall goes from 8% to 34% at the same ~95%+ precision.
- **Still not a tool picker.** Escalation, the most frequent tool, stays near zero recall.
- The bigger base buys recall on medium-difficulty tools, not on the hard judgment calls.

### Rotated held-out dealerships: does calibration hold? (PLAN.md step 5)
The same 0.6B classifier was retrained five times. Each run held out a different large dealership (D1–D5, ranked by size; D2 is the main test above). Thresholds were frozen on two other dealerships' turns before any test result was seen, using the rules pre-registered in PLAN.md (mark-lost and escalation: lowest staff-minute cost). Settings: 2 epochs, bf16 base weights, about 34.5 h in total on the Mac. Held-out dealership turns only; the last-week split is reported separately by `evaluate.py`.

| Held out | mark-lost P / R | escalation P / R | staff-min / 1k turns | router alone, mark-lost P / R |
|---|---|---|---|---|
| D2 (main test) | 98 / 88 | 33 / 83 | 1,412 | 100 / 45 |
| D1 | 94 / 91 | 28 / 72 | 2,072 | |
| D3 | 96 / 96 | 56 / 81 | 1,727 | |
| D4 | 96 / 69 | 22 / 89 | 1,376 | 100 / 42 |
| D5 | 97 / 92 | 20 / 74 | 1,720 | 100 / 94 |
| **Median** | **96 / 91** | 28 / 81 | | median of all 8: 100 / 49 |

- **Mark-lost passes all three pre-registered success thresholds so far:** median precision ≥95%, median recall ≥88%, worst precision ≥90% (D1, 94%). Provisional: 5 of the 8 splits; D6–D8 have not been run.
- **Precision carries over to unseen dealerships; recall less so.** On D4 the cost rule chose a 0.95 threshold, and recall fell to 69%.
- **Why D4's recall fell (44 missed turns, all on D4's own traffic; none in the last week):**
  - It is the threshold, not the reading. 37 of the 44 are plain "already sold / traded it / kept it" replies, and 28 scored 0.80–0.95, just under the cutoff.
  - *Sensitivity, post hoc (thresholds picked after seeing test results, so not a reported result):* D4 recall would be 87% at 0.85 (D3's threshold) and 89% at 0.80. The reported D4 figure stays 69%.
  - The threshold came from a tie. On validation (49 positives) a whole range of thresholds scored 100% precision and the same cost, and the pre-registered tie-break takes the highest.
  - The model leans on production's plan. The plan named mark-lost for 2 of the 44 misses, against 101 of the 142 hits.
  - 7 of the 44 have no obvious reason in the last message (a bare "No", "??", "Thanks", a number, a photo, a complaint about repeat texts).
- **Escalation cost, staff-minutes per 1,000 turns** (escalation only; production scores 0 by definition, since its choices are the labels):

  | Held out | Escalation rate | Model | Escalate everything | Never escalate |
  |---|---|---|---|---|
  | D2 | 16% | 1,357 | 2,520 | 3,201 |
  | D1 | 17% | 1,888 | 2,494 | 3,375 |
  | D3 | 25% | 1,421 | 2,250 | 5,002 |
  | D4 | 11% | 1,218 | 2,681 | 2,126 |
  | D5 | 12% | 1,620 | 2,654 | 2,305 |

  The model is cheaper than escalate-everything on every split, by 24%–55%, despite its 20%–56% precision.
- **The router alone is sometimes better.** Production's own plan marks lost at 100% precision; on D5 it also reaches 94% recall, ahead of the model.
- **Escalation calibration does not carry over.** A threshold frozen at 70% validation recall gave 58%–81% on the held-out dealerships. With the cost-tuned threshold, escalation costs less than never escalating on every split, at 20%–56% precision. Always escalating costs about 2,600 staff-min per 1k turns on D2.
- **Other tools, median P / R:**
  - snooze after Nov 16: 98 / 71;
  - opt-out: 85 / 89;
  - note_for_staff: 3 / 86 (unusable);
  - date slots, customer details and booked slots stay below 20% recall.
- **Caveat (added Dec 16): record_customer_detail was trained on wrong negatives, here and in step 12.** Production first called it on Sep 21 (step 18's caveat). Every earlier turn was labelled "no", though the tool didn't exist yet: 5,184 of the 14,587 training turns in the D2 split. That likely explains its low recall. Future runs mask those labels, as note_for_staff's are masked before Nov 9 (`common.py`). Other tools are unaffected; the reported numbers stay as they are.

### Without production's plan (D2 held out)
Same run as step 5's D2 (2 epochs, bf16, same thresholds rule, old tie-break), with `[Plan]` removed from the input (`--context earlier`). D2's own turns:

| | With plan | Without plan |
|---|---|---|
| mark-lost P / R | 98 / 88 | **100 / 34** |
| mark-lost threshold (validation recall) | 0.91 (98%) | 0.99 (18%) |
| escalation P / R | 33 / 83 | 30 / 85 |
| staff-min / 1k turns (escalation + mark-lost) | 1,412 | 1,466 |

- **Mark-lost recall rests on the plan.** Without it, validation precision only reaches 100% near 0.99. A wrong "lost" costs 60 minutes and a miss 2, so the cost rule chooses 0.99, and recall collapses.
- *Post hoc, not a reported result:* without the plan, D2 recall would be 71% at 0.80 (7 false yes) and 80% at 0.50 (35 false yes). With the plan: 90% (2 false yes) and 92% (4 false yes).
- **Escalation barely depends on the plan.** It is about the same either way.
- Cost hardly moves, because a missed "lost" is priced at 2 minutes. The loss shows up in recall, not in cost.

### Synthetic data for rare tools (PLAN.md step 12): fails the pre-set rules
The same no-plan D2 run, plus 902 made-up conversations for the 5 rare tools (training only; other tools masked on those rows). Whole D2 test set (D2 plus the last week, 3,469 turns), recall without → with synthetic:

| Tool | Positives | Recall | Precision |
|---|---|---|---|
| update_appointment | 9 | 11% → 56% | 25% → 42% |
| delete_appointment | 4 | 25% → 75% | 50% → 60% |
| dnd_opt_out | 33 | 76% → 67% | 61% → 73% |
| get_available_slots | 67 | 51% → 27% | 50% → 62% |
| get_booked_slots | 49 | 41% → 2% | 41% → 50% |
| escalate_to_manager | 541 | 85% → 92% | 31% → 27% |
| record_customer_detail | 383 | 7% → 8% | 93% → 82% |
| get_specific_date_slots | 290 | 1% → 4% | 100% → 85% |
| mark_opportunity_lost | 166 | 33% → 51% | 100% → 99% |
| snooze_contact (not a target) | 143 | 44% → 10% | 82% → 93% |

Staff-minutes per 1,000 turns: 1,422 → 1,479.

- **Rare-tool recall rises: no.** It rises for update and delete (13 positives between them), and falls for the other three.
- **The four frequent tools don't get worse: mixed.** Recall holds or rises; precision falls on escalation, customer details and date slots.
- **Cost doesn't rise: no.** It rises by 57 staff-minutes per 1,000 turns.
- **Much of the movement is threshold and epoch choice, not reading.** The synthetic run kept epoch 1 (validation loss 0.3461 vs 0.3467); the other kept epoch 2. Booked slots switched from the best-F1 fallback (0.45) to the 95%-precision rule (0.87). Snooze, which got no synthetic data, lost 34 points of recall. One run per arm, so this is not separable from noise.
- **Post hoc, same-epoch check (not the pre-registered verdict, which stays failed):** all four checkpoints scored on the same test set, average precision per tool (no thresholds), without → with synthetic:

  | Tool | Epoch 1 | Epoch 2 |
  |---|---|---|
  | update_appointment (9 positives) | 0.19 → 0.51 | 0.18 → 0.55 |
  | dnd_opt_out | 0.57 → 0.65 | 0.62 → 0.68 |
  | get_available_slots | 0.38 → 0.35 | 0.51 → 0.43 |
  | get_booked_slots | 0.35 → 0.28 | 0.36 → 0.37 |
  | delete_appointment (4 positives) | 0.60 → 0.55 | 0.48 → 0.43 |
  | escalate_to_manager | 0.49 → 0.48 | 0.50 → 0.51 |
  | record_customer_detail | 0.58 → 0.56 | 0.59 → 0.55 |
  | get_specific_date_slots | 0.73 → 0.71 | 0.75 → 0.74 |
  | mark_opportunity_lost | 0.83 → 0.80 | 0.84 → 0.82 |
  | snooze_contact | 0.70 → 0.70 | 0.74 → 0.73 |

  With one run per arm, differences under about 0.05 AP on the frequent tools are within noise: snooze moved 0.04 between the two runs' chosen checkpoints, with no synthetic data. On that reading:
  - The frequent tools are unchanged.
  - update_appointment and dnd_opt_out gain in both epochs.
  - get_available_slots loses in both epochs.
  - get_booked_slots loses at epoch 1 only.

### Trimmed vs full instructions (PLAN.md step 18)
Haiku 5.5 labelled the same 550 D2 test turns (Aug 1 – Oct 27) three times. The arms: D2's full prompt (6.2k characters); the prompt cut to its escalation, mark-lost and appointment paragraphs, word for word (1.7k); no prompt. 550 rather than the planned 1,000 because real token use was higher than estimated and all three arms had to fit the $1 cap. Actual spend: $0.78 at list price. Precision / recall against production:

| Tool | Positives | Full | Trimmed | None |
|---|---|---|---|---|
| escalate_to_manager | 88 | 52 / 28 | 45 / 33 | 72 / 24 |
| get_specific_date_slots | 45 | 57 / 69 | 51 / 71 | 56 / 71 |
| mark_opportunity_lost | 29 | 41 / 93 | 38 / 97 | 38 / 93 |
| book_appointment | 35 | 65 / 31 | 73 / 54 | 77 / 66 |
| get_available_slots | 12 | 44 / 33 | 46 / 50 | 29 / 33 |
| snooze_contact | 9 | 75 / 67 | 86 / 67 | 62 / 56 |
| Escalation yes-rate (production 16.0%) | | 8.7% | 11.8% | 5.3% |

- **The instructions move escalation, but not toward production.** Escalation recall: 28% full, 33% trimmed, 24% none. All three escalate far less often than production does.
- **Trimming did not hurt.** The trimmed prompt matches or beats the full one on every tool with 10+ positives except escalation precision (45 vs 52).
- **Booking recall is best with no prompt (66%) and worst with the full one (31%).** The full prompt seems to make Haiku hold back.
- **Mark-lost is over-called in every arm** (38–41% precision); D2's prompt says nothing about it.
- **Tools production never used on these turns** draw many false yes in every arm: record_customer_detail (172–189 per arm), search_history and delete_appointment. note_for_staff is masked, since all these turns predate it.
- Small counts: one run per arm, 550 turns, only 9–12 positives for snooze and available slots.
- **Caveat: the labeller was offered tools production didn't have yet.** The local DB copy keeps no per-dealership tool settings, so "disabled" can't be confirmed directly. But in production's webhook log, the first call to each tool, at any dealership, came after almost all of these turns:
  - record_customer_detail: Sep 21 (D2: Sep 23);
  - note_for_staff: Nov 9;
  - search_history: Nov 16.

  548 of the 550 turns predate Sep 21; 530 are from August. update_appointment and delete_appointment were never called at D2 in this window. The other way round, production had tools the labeller wasn't offered (image_analysis, adf_llm_fallback). So the false yes on those tools, and record_customer_detail's in particular, say little about rule-reading.

## What didn't: a 4B model as a general tool picker
Qwen3.5-4B, LoRA fine-tuned to answer `tool: yes|no` for all 13 tools.

**1. Ranking survived, calibration broke.**

Held-out dealership, precision/recall at thresholds frozen on validation before the test:

| Tool | Without the dealership's instructions | With them (6k characters, never seen in training) |
|---|---|---|
| escalate_to_manager | 24 / 82 | 16 / **100** (said yes on 99% of turns; production: 16%) |
| mark_opportunity_lost | 79 / 75 | 100 / **3** |
| book_appointment | 69 / 66 | 82 / 19 |
| snooze_contact | 67 / 43 | 93 / 36 |

- With the instructions, the model still sorted cases correctly: mark-lost reaches 76/76 at a 0.2 cut-off.
- But its probabilities meant something different on input it had never seen, so the frozen thresholds stopped working.
- The 0.2 figure is a diagnosis, not a re-tuned result.

**2. It ignores "never" rules.**
- A dealership rule saying "never mark a lead lost" looked obeyed: 0 marks.
- A control prompt *without* that rule also gave 0. The cause was general caution, not the rule.
- Flipping the rule to "do mark it lost" produced 31 marks.
- So it follows "do X", but not "never X". Prohibitions must be enforced in code.

**3. On a 119-scenario test suite** it tied the big hosted models on paper: fine-tuned 4B 105, Haiku 109, untuned 4B 101. Then I looked at *how*:
- The 4B escalated in **116/119** scenarios; Haiku escalated in 32.
- The suite only penalizes a tool when a scenario explicitly forbids it, and only 7 scenarios forbid escalation.
- **So over-escalation went unmeasured**, for production models too. Fix: add "don't escalate" scenarios and report unneeded escalations next to the pass rate.

(The scenario and rule-flip code isn't in this repo: it depends on the private product's rule engine, scenarios and dealership instructions.)

## Lessons
1. **Averaged loss hides first-token decisions.**
   - The first fine-tune answered with a JSON list of tools, so the whole decision sat in the first token.
   - The loss looked fine, but the model collapsed to always answering `[]`.
   - One yes/no line per tool fixed it.
2. **Track per-tool precision/recall, escalation first.** One average number hid every failure above.
3. **Don't tune a cut-off on few positives.** The escalation threshold (0.05) was tuned on too few validation examples. Use about 30 positives minimum, or 0.5.
4. **New input shifts calibration.** Train on the input you will serve.
5. **Prohibitions belong in code**, not prompts.
6. **Test suites need false-alarm checks**, not just "did the expected action happen".
7. **Free text drifts in format.**
   - 61% of generated answers reordered or cut the yes/no lines, even though training data was 100% in order and 16-bit weights did it too.
   - Forced per-tool scoring (`score_sft.py`) removes the problem.
8. **Pre-register the main metric.** Forced scoring with frozen thresholds was chosen before any test result was seen.

## Training notes
- **Unsloth's Qwen3.5 recipe on Colab free (T4):**
  - LoRA r=16, alpha=16, on q/k/v/o and gate/up/down.
  - Learning rate 2e-4, batch 1 × gradient accumulation 4, 1 epoch over 3,000 examples, loss on the answer only. About 1 hour.
- **What actually happened on the T4:**
  - It has no bf16, so training ran in fp32.
  - Packing was on by default; set `packing=False`.
- **The 16 GB Mac couldn't train the 4B:** Metal's ~11 GB GPU limit ran bf16 out of memory, and 8-bit took about 80 seconds per step.
- **Only part of the model was adapted.** Qwen3.5-4B mixes full-attention and Gated DeltaNet (linear-attention) layers, and the adapter covered only the full-attention layers and the MLPs.
  - That *may* have contributed to the calibration shift.
  - Untested: a possibility, not a finding.
- **Inference:** merged into bf16, converted to MLX 8-bit, scored on a Mac at about 6.4 seconds per turn.

## Next experiments
- ~~Hand-label the 0.6B's 10 mark-lost disagreements~~ Done: dropped (see above).
- Run the last three rotated splits (D6–D8) to finish step 5.
- Train the 4B *with* dealership instructions in the input, and check whether calibration holds.
- Run the same rule flip on a large hosted model: does it really read "never" rules?
