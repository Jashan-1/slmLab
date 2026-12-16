# Plan: teach the 0.6B classifier to read dealership rules

**Dec 16: Not pursued.** Step 18: Haiku with D2's full rules reaches only 28–33% escalation recall against production, so the labeller ceiling (criterion 5) is too low for a rule-reading 0.6B to be worth training.

**Status:** planned, not started. Nothing here has been run.

**Why.** The 4B ignored "never" rules, and the dealership's instructions broke its calibration ([RESULTS.md](RESULTS.md)). The 0.6B classifier never saw any rules: it copies production. This experiment asks a narrower question: **can a 0.6B classifier read a short rules block and change its answer when the rules change?**

It is still LoRA fine-tuning of the existing classifier ([train_classifier.py](train_classifier.py)). Two things are new:
- **Rules in the input.** Each dealership's long free-text prompt becomes a ~300-token structured rules block.
- **Model-written labels.** A large hosted model labels each (rules, conversation) pair, so the labels follow the rules and not only production's history.

## What changes in the code
The classification head already exists: 13 outputs, multi-label loss, LoRA r=16 / alpha=32, lr 2e-4, `task_type="SEQ_CLS"`, Qwen's own pad token. Only the following changes.

| Piece | Today | Change |
|---|---|---|
| Input | history + `[Plan]` + `[Earlier]` | `[RULES]` block + history, plus `[Earlier]` only if the baseline shows it's needed. **No `[Plan]`** (see below). |
| Truncation | whole text cut from the left | rules never cut; only the history is trimmed from the left to fit |
| Labels | `tools_prod` | the labelling model's yes/no per tool; `tools_prod` stays the test label |
| Max length | 768 | measure p95 first; budget up to ~1,536. Expect micro-batch 1 × accumulation 16 on an 18 GB Mac |
| Positive weight | 5.0 for every tool | per tool, from train label frequencies |
| Model selection | lowest validation loss, once per epoch | per-tool precision/recall on validation, every ~200 steps |
| Thresholds | highest recall at 95% precision | per tool, with the targets below |

**Why `[Plan]` must go.** The plan is production's router output, including `recommended_action`. It was computed under the dealership's *real* prompt. With a flipped rule ("never mark lost"), the plan can still say `mark_opportunity_lost` while the label says no, so the model learns to copy the plan and ignore the rules.

**`[Earlier]` leaks too, more weakly.** It lists the contact's previous tool calls, which were made under the real rules. Under a flipped rule, "escalated twice before" still pushes toward escalating. The baseline (Step 0) is trained with and without it. If removing it changes little, the rule-reading model drops it.

Before starting, measure how often `recommended_action` equals the production tool on real turns. That tells you how much of today's mark-lost score came from the plan.

## Step 0: pre-register success
Write these down before building anything. Thresholds are frozen on validation before the test set is opened.

1. **Baselines first.**
   - Retrain today's 0.6B **without `[Plan]`**, twice: with and without `[Earlier]`. That is the bar the new model has to beat, not 98/93.
   - From the same runs, record escalation precision at 70% recall on validation. If the rule-blind model already gets there, a gain can't be credited to reading rules.
2. **Escalation, held-out dealership, real rules, against production labels:** recall ≥ 70% **and** precision ≥ 30%, **and** at least **+10 points of precision at 70% recall** over the no-plan baseline, both with frozen thresholds. At ~30% precision, 70% recall flags ~1,000 turns, so each precision is accurate to about ±3 points and the difference to about ±4; +10 is clear of noise, +5 would not be. Production escalates on ~16% of turns, so always saying yes scores 16% precision. For reference, the 4B without instructions scored 24 / 82.
3. **Mark-lost:** recall ≥ 88% at precision ≥ 95%. With ~120 positives the recall interval is about ±5 points, so this is "not worse than the no-plan baseline", within noise.
4. **Rule flip:** a *conditional* rule changes behaviour on the held-out dealership, and the control prompt doesn't. Example: "escalate when the customer asks for a trade-in value", on vs off.
5. **Labeller ceiling:** on the held-out dealership, the labelling model's per-tool agreement with production is the best test 1 can score. Run it twice:
   - **from the rules block:** the student only ever sees the block, so this run is the real ceiling. If its escalation agreement is under ~70% recall, criterion 2 can't be met; stop and rethink the labels before generating anything;
   - **from the full prompt:** the gap between the two runs is what condensing loses. If the block run is clearly lower, fix Step 2 first.

## Steps
**1. Split before generating anything.** Reuse `split_of` and `splits.json`: whole dealerships and the last week go to test, other dealerships to validation. Rule variants are attached *after* the split, so variants of one turn never cross splits.

**2. Real prompts → rules blocks.** Once per dealership prompt version, have the labelling model condense the prompt into one line per tool. Review every block by hand. A synthetic example:
```
escalate_to_manager: when the customer names a competing offer; when they ask for a trade-in value
mark_opportunity_lost: never
book_appointment: allowed; reschedules go to a human
snooze_contact: when the customer gives a later date
```

**3. Run the labeller-ceiling check (criterion 5), both runs.** It needs only real rules on held-out turns, costs very little, and can end the plan on day one.

**4. Generate ~300–500 rules sets** from the **training dealerships' blocks only**, one or two edits each. The test and validation dealerships' blocks are never seeds: lightly edited copies in training would turn test 1 into a memory test.
- flip a tool's rule (allowed ↔ never);
- add a realistic condition;
- remove, reword or reorder rules;
- invent new dealerships in the same style.

Keep ~50 sets for testing only. Check 30 by hand: they should read like real dealership rules, not puzzles.

**5. Pair turns with rules sets, aimed where rules matter.** 3–4 sets per training turn, about **3,000 examples** to start. Mix the pairings:

- **Targeted, about 3 in 4:** mark-lost turns get "never mark lost" variants, escalation turns get different escalation conditions, and so on. The same turn with different rules and different labels is the signal that teaches rule reading.
- **Random, about 1 in 4.** Otherwise "never mark lost" mostly appears next to lost-lead turns, and the model learns "this rule → lost-lead turn".
- **Always included:** each turn's own dealership's unchanged block.

**6. Label.** Input: rules block + transcript. Output: structured JSON with true/false for all 13 tools. Labelling cost is a few dollars even at 15k examples.
- Temperature can't be set (current Haiku rejects it), so labels aren't deterministic. Label 200 examples twice with the same model: where the runs disagree is the labeller's own noise.
- Relabel 200 examples with a stronger model. Where the two disagree, the label is fuzzy; note which tools.

**7. Review by hand.**
- 200 random examples.
- 50 examples where a rule flip *changed* the label. These carry the whole experiment.

If a mistake is systematic, fix the labelling prompt and regenerate. Don't patch single labels.

**8. Build the input.**
```
[RULES]
<rules block>
[CONVERSATION]
<last N messages, oldest first>
[Earlier] <n> agent turns; tools: ...      (only if the baseline shows it's needed)
```
Scrub phone numbers, emails and URLs the same way at training and inference.

**9. Train** with the changes in the table above, 2–3 epochs, `packing=False`. Evaluate on a fixed validation subset that is rich in positives, so the evaluations every ~200 steps don't double the training time.

**10. Thresholds.** Tuned on validation **with real rules only**, the input the test uses (lesson 4 in RESULTS.md). Only tools with ≥ 30 validation positives get a tuned threshold; the rest stay at 0.5. Targets:
- Escalation: the highest threshold that reaches 70% recall.
- Mark-lost and snooze: highest recall at ≥ 95% precision, as today.

**Escalation is tuned on unfamiliar dealerships if possible.** Validation had 398 escalation positives in the last run, but it also holds 10% of the training dealerships' contacts, so most of those likely come from dealerships whose rules blocks seed training. Thresholds tuned on familiar dealerships are what broke the 4B's calibration. Decided now, before counting:
- **≥ 30 escalation positives from the validation dealerships alone:** tune the escalation threshold on those turns only.
- **Fewer:** tune on all of validation, and also report the threshold the validation-dealership turns alone would give. If the two differ a lot, expect calibration problems on the test dealership and say so in the results.

**11. Test, in this order.**
1. Held-out dealership, real rules, against production's labels: **the main number** (criteria 2–3).
2. The 50 unseen rules sets, paired with **test-split turns only**, against the labeller's labels: does it read rules it has never seen, on conversations it has never seen?
3. Conditional rule flip + control on the held-out dealership (criterion 4). Never-mark-lost flip as a second check.
4. Mark-lost next to the no-plan baseline, on the same turns.
5. Scenario suite, with added "don't escalate" scenarios and unneeded escalations counted.

**Then decide.**
- Tests 1–3 pass: scale to 10–15k examples and retrain.
- Test 2 fails: the 0.6B can't read unseen rules. Run the same data on a bigger base (LFM3-1.7B, then the 4B); nothing else changes.
- Test 1 fails but test 2 passes: it reads rules, but the real-rules setup loses information. Either the condensing drops something, or the labeller disagrees with production. Check criterion 5 (both runs) and fix Step 2 before trying a bigger model.

## Pitfalls
- **The labeller is the ceiling.** The model learns its judgment, mistakes included. That is what the hand review is for.
- **Unrealistic rules teach puzzle-solving.** Keep edits close to how dealerships actually write.
- **The transcript carries the real rules.** The agent's own earlier messages were written under the real rules, so a flipped label can contradict what the agent already said. This can't be removed; the labeller judges only the current turn.
- **Fuzzy tools** such as `record_customer_detail`: report them, don't chase them.
- **Prohibitions are still enforced in code.** The model only has to get the "do X when Y" rules right.

## What stays private
Same policy as the README:
- the real turns, rules blocks derived from real prompts, labels, splits and weights stay local;
- labelling runs through the production account, and training runs on the Mac.

Anything published from this experiment uses synthetic conversations and made-up rules blocks, plus numbers only.
