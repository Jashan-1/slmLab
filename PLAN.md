# Plan: a fairer evaluation, then retrain

**Status:** Phase 1 built and pre-registered (splits, report, costs below). No model has been run on it.

**Why.** Readers' feedback on the results ([RESULTS.md](RESULTS.md)) pointed at three gaps:
1. **One held-out dealership is one data point.** It could mislead if its instructions or labels are unusual. Average scores can also hide the one account where things break.
   - Among the 12 dealerships in the data, prompts run 6.1k–31k characters (local copy, nearest the data window); D2's 6.2k is among the shortest. Live prompts have changed since (D2 is 8.5k today).
2. **Unneeded escalations were free.** The 4B escalated in 116 of 119 scenarios, and the suite barely noticed. An escalation isn't a safe default: it moves work onto a person's queue.
3. **Rare tools barely exist in the data.** No model can learn them.

All metrics are still **agreement with production's choices**, not ground truth.

## The data today
- **12 dealerships.** Eight have enough data to be held out one at a time (≥450 turns and ≥20 lost leads each). The other four are too small and always stay in training.
- **Training examples per tool (current split):**

| Tool | Train | Valid | Test |
|---|---|---|---|
| escalate_to_manager | 2,212 | 398 | 541 |
| record_customer_detail | 1,213 | 243 | 386 |
| mark_opportunity_lost | 819 | 136 | 166 |
| get_specific_date_slots | 791 | 191 | 301 |
| snooze_contact | 588 | 102 | 154 |
| book_appointment | 410 | 84 | 148 |
| get_available_slots | 246 | 45 | 79 |
| dnd_opt_out | 172 | 42 | 33 |
| get_booked_slots | 158 | 53 | 49 |
| note_for_staff | 108 | 48 | 69 |
| delete_appointment | 29 | 7 | 5 |
| update_appointment | 27 | 14 | 9 |
| search_history | 1 | 0 | 0 |

## Production changed during the data window
Production's tool use per week (`turns.jsonl`):
- **Stable:**
  - **escalation:** 16.9% before Nov 16 vs 15.3% after, inside its usual weekly 14–20%;
  - **mark-lost:** 5.9% vs 6.0%;
  - **booking:** 3.3% vs 3.7%.
- **Changed:**
  - **note_for_staff is new:** 0% until early November, then 4–8% a week from the week of Nov 9.
  - **snooze_contact steps up exactly at Nov 16:** 4–6% → 7–8%. That fits the memory layer, which started then: the agent now sees a memory block that `turns.jsonl` doesn't record. The cause is not confirmed.
  - **get_specific_date_slots rises from the week of Nov 23:** ~6–7% → ~10%.
  - **record_customer_detail had no November change:** ~15% through October, lower in August–September.

What follows from it:
- **note_for_staff labels before it existed are wrong negatives.** Mask that tool (no loss, no metric) on turns before its first use. It gets no synthetic top-up either (Phase 3): real examples are accumulating.
- **For snooze, date slots and note_for_staff,** report test results before and after the change separately. Treat their post-change numbers as model error mixed with production drift.
- **The main metrics are unaffected:** escalation, mark-lost and booking.

## Phase 1: fix the evaluation (no training, free)
1. **Rotate the held-out dealership.**
   - Build 8 splits. Each holds out one of the 8 large dealerships as test, uses two others as validation, and trains on the rest.
   - Keep today's held-out dealership as the **fixed benchmark**, so new runs compare with old ones.
   - The last-week time cut stays as a separate test.
2. **Report per tool, escalation first:**
   - the fixed benchmark;
   - the **median** across the 8 splits;
   - the **worst dealership**, named by rank, never averaged away;
   - each dealership's instruction length beside its score. With 8 points that's a hint, not proof.
3. **Cost each kind of mistake, not just count it.** Costs are fixed before any run:
   - **unneeded escalation:** staff minutes per ticket (handoff records don't hold them: a written-down guess, see Open questions);
   - **wrong "lost":** a live lead dropped. The most expensive mistake;
   - **missed "lost":** follow-ups sent to someone who has already sold;
   - **missed escalation:** a customer who needed a person didn't get one.

   Report **cost per 1,000 messages** next to precision and recall.
4. **Pre-register** in this file before running:
   - the splits, the metrics, worst-dealer reporting and the costs;
   - thresholds frozen on each split's own validation dealers;
   - success rules for Phases 2 and 3, written down before the runs (see each phase).

## Pre-registration (Phase 1, written 2026-12-13, before any model run)
Built by [evaluate.py](evaluate.py). Dealerships are named by size rank; the rank → id map stays private in `data/splits/ranks.json`.

**Splits** (`python evaluate.py splits data/turns.jsonl`): each large dealership is held out once. Validation is the two smallest *other* large dealerships. The time cut (all turns from 2026-11-30) is test in every split.

| Held out | Turns | Lost | Escalations | Prompt today | Validation |
|---|---|---|---|---|---|
| D1 | 7,590 | 384 | 1,281 | 7.9k | D7 + D8 |
| **D2 (benchmark)** | 2,705 | 120 | 433 | 8.5k | D7 + D8 |
| D3 | 2,419 | 271 | 605 | 31.2k | D7 + D8 |
| D4 | 2,088 | 143 | 222 | 10.6k | D7 + D8 |
| D5 | 1,970 | 97 | 227 | 12.5k | D7 + D8 |
| D6 | 743 | 46 | 118 | 6.5k | D7 + D8 |
| D7 | 552 | 30 | 137 | 6.4k | D6 + D8 |
| D8 | 458 | 22 | 52 | 6.1k | D6 + D7 |

- D2's rotated split has the same test and validation dealerships as `splits.json`, so new benchmark numbers compare with old ones.
- D9–D12 (223 turns and fewer) always train.
- D3's data ends 2026-11-11 (all before the memory layer); D7's starts 2026-11-03.
- "Prompt today" is the current prompt's length. Which version was in force for each turn isn't logged, so treat it as approximate.

**Thresholds:** frozen on the split's **validation dealerships only**, on their turns before the time cut. Today's code also moves 10% of training contacts into validation; rotated splits don't. Per tool, on a 0.01 grid:
- **fewer than 30 validation positives:** 0.5;
- **escalate_to_manager and mark_opportunity_lost:** the threshold with the lowest validation staff-minute cost (costs below);
- **every other tool:** the highest recall at ≥95% precision; if no threshold reaches 95%, the best F1. Not 0.5: with pos_weight 5, 0.5 over-claims.

With D7 + D8 as validation, these tools have ≥30 positives: escalation (152), record_customer_detail (123), date slots (105), mark-lost (49), snooze (44), booking (35), booked slots (30) and note_for_staff (39).

**Step 5 input:** as in the earlier runs, history + `[Plan]` + `[Earlier]` (`--context plan`), so D2 compares with the old 98 / 93. The router's share of mark-lost is the reference line below.

**Step 5 training:** 2 epochs per split (`--epochs 2`; both earlier classifier runs picked epoch 2 of 3). Base weights in bf16 (LoRA stays fp32), for speed (`--bf16`). The epoch with the lower validation loss is kept, as before. Order: D2, D1, D3, D4, D5; D6–D8 later.

**Report** (`python evaluate.py report ...`), per tool, escalation first:
- the benchmark (D2), precision / recall / positives;
- the median precision and median recall across the held-out dealerships;
- the worst precision and worst recall, each named by rank, with ties counted;
- the time cut: the training dealerships' turns from 2026-11-30, from the benchmark split;
- per dealership: turns, prompt length, escalation and mark-lost precision / recall, cost per 1,000 messages;
- snooze (before / from 2026-11-16) and date slots (before / from 2026-11-23) on separate lines; note_for_staff masked before 2026-11-09.

**Reference, no training:** production's own router plan as a predictor (`python evaluate.py plan`). Its `closing_action` names mark-lost with 100% precision at every dealership; median recall is 49% (worst 24%, D6), and 94–100% at D5, D7 and D8. That is what `[Plan]` in the input gives a model for free.

**Costs** (staff-minutes per mistake, written-down guesses, fixed 2026-12-13): unneeded escalation **3**, missed escalation **20**, wrong "lost" **60**, missed "lost" **2**. The report shows them as staff-minutes per 1,000 messages.
- **The cost column covers only escalation and mark-lost.** Other tools' mistakes aren't in it.
- **Escalating on every turn beats never escalating** whenever the escalation rate is above 3 / (3 + 20) ≈ 13%. Production's is ~16%. So cost is read alongside precision, never alone.

**Success rules:** as written in Phase 2 (step 5) and Phase 3 (step 12), unchanged.

## Phase 2: re-run the models on the new evaluation
5. **Qwen3-0.6B classifier on all 8 splits**, starting with the 4 largest dealerships.
   - Answers: does its calibration hold up on dealerships it never saw?
   - This also decides whether it's good enough as a mark-lost second opinion.
   - Success, fixed in advance:
     - **mark-lost** reaches ≥95% precision and ≥88% recall at the median;
     - the worst dealership still reaches ≥90% precision.
   - Cost: about 7 hours per split on the Mac for full data. Train on a sample if that's too slow.
   - **Update Dec 14:** step 15 dropped the second opinion, so step 5 now only answers whether calibration holds on unseen dealerships.
   - **Update Dec 15:** D6–D8 are not run. They are too small to judge: 46, 30 and 22 held-out mark-lost turns, so one or two misses move recall by several points. Step 5 is judged on D1–D5 (results in RESULTS.md).
   - **Rule change, Dec 15, future runs only:** when thresholds tie on validation, take the lowest tied threshold (most recall at the same validation precision and cost). Reason: the highest-tie choice cost D4 22 points of recall. Step 5 results stay as reported under the old rule.
6. **Decision model on Colab** ([notebooks/train_decision_colab.ipynb](notebooks/train_decision_colab.ipynb)): the fixed benchmark first, then 2 rotated dealerships if it looks promising.
7. **The fine-tuned 4B stays closed.** Retraining it isn't worth the compute.

## Phase 3: synthetic data for rare tools
**Dec 16: Closed.** Synthetic top-up failed the pre-set rules on D2 (one run per arm). Post hoc, same-epoch AP: update_appointment and dnd_opt_out improved in both epochs, get_available_slots got worse in both, get_booked_slots mixed, frequent tools unchanged. update has only 9 test positives, so the gain is weak evidence. Possible follow-up, not run: synthetic data for update and dnd only, pre-registered and tested on a different held-out dealership. Picking tools from the D2 result and re-testing on D2 would be circular. (Reproduce the AP numbers with `evaluate.py ap`; RESULTS.md has them.)

8. **Top up rare tools only**, to about 300 training examples each:
   - get_available_slots, dnd_opt_out, get_booked_slots, update_appointment, delete_appointment.
   - note_for_staff is excluded: it's a new tool, not a rare one (see "Production changed during the data window").
   - The frequent tools stay real-only.
   - **Not equal amounts per tool:** that would teach false base rates, and the model would call rare tools far too often.
   - search_history is left out: it has 1 real example and none in valid or test, so a gain could never be measured.
   - **Done Dec 15:** `gen_synthetic.py` (Bedrock Haiku) wrote 902 rows to `data/synthetic/synthetic.jsonl` for about $0.21 at list price: update_appointment 272, delete_appointment 271, get_booked_slots 142, dnd_opt_out 124, get_available_slots 93. Rows have location "synthetic" and always land in train; validation and test stay real.
   - **Masked, Dec 15:** on synthetic rows, every tool except the 5 targets is masked (-1: no loss). Those labels are made up, the "no"s included (escalation, mark-lost and so on), and the frequent tools stay real-only. The 5 targets keep their yes and no labels. Real rows are unchanged.
9. **Generate from scratch:** made-up customers and cars, never rewritten real messages, so no customer data goes to the generator.
10. **Hand-check about 50** generated conversations. They should read like real texts, not tidy textbook cases. If they don't, fix the generator prompt and regenerate.
11. **Synthetic data is for training only.** Validation, calibration and test stay 100% real.
12. **Compare with and without synthetic data:** the same model and splits, 0.6B first, the decision model only if it helps.
    - Success, fixed in advance:
      - rare-tool recall rises;
      - the four frequent tools don't get worse (within noise);
      - cost per 1,000 messages doesn't rise.
13. **Generating is paid API use:** quote the cost and get approval before running.
14. **Optional:** the synthetic set holds no customer data, so it can be published here.

## Also
15. ~~**Hand-label the 10 mark-lost disagreements**~~ **Done 2026-12-13:** production made 2 mistakes among the 8, so under the rule in [RESULTS.md](RESULTS.md) the mark-lost second opinion is dropped.
16. **Production's eval suite** (private repo): add "don't escalate" scenarios and an unneeded-escalation count next to pass rate.
17. ~~**Later:** [PLAN_RULE_READING.md](PLAN_RULE_READING.md), a 0.6B that reads dealership rules.~~ **Not pursued (Dec 16):** step 18's labeller ceiling is too low.
18. **Trimmed vs full instructions (added Dec 16; promised in a LinkedIn reply):** Haiku labels the same first 1,000 D2 test turns three times: with D2's full prompt, with the prompt cut to only its paragraphs on escalating, marking lost and booking/moving/cancelling appointments (word for word), and with no prompt. Report per-tool precision/recall against production, escalation first, plus each arm's escalation yes-rate. Prompt from the local DB copy (`bdc_live_copy`), D2 only, nearest the data window; gitignored. Budget: $1 at list price for all three arms, hard stop (`rules.py label --budget`).
    - **Done Dec 16:** 550 turns per arm, not 1,000: real token use was higher than estimated, and all three arms had to fit the cap. $0.78 spent. Trimming didn't hurt; escalation recall was 28–33% with D2's rules. Results in [RESULTS.md](RESULTS.md).

## Order
1. **Free:** steps 1–4 and 15.
2. **Main run:** step 5.
3. **Then:** step 6, steps 8–13, and step 16.

## Open questions
- **Mistake costs:** set 2026-12-13 as written-down guesses (see Pre-registration).
- **Handling time:** do handoff records include how long staff spend on each escalation? **No.** The HITL engine logged 669 handoffs from 2026-09-21 to 2026-12-04: 664 never closed, 665 have no staff message, 5 were resolved or closed by staff. Most escalations are handled outside it, so the unneeded-escalation cost has to be a written-down guess.
