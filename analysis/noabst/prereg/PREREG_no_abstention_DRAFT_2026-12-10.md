<!-- Public copy of a pre-registration filed before the runs. Changed from the filed text: names of people and machine labels (marked in square brackets or replaced by role); design, outcomes, forecasts and bars are unchanged. SHA-256 of the filed text: 4dc71be0ff3519d215552d96a77be4ec54ff4e9652de5ea8674b905b5add3798 -->
# Pre-registration (draft for sign-off): the doubt without a refusal action

Filed 2026-12-10, before any run of this design. Status: **awaiting the first author's sign-off; no training until then.**
A copy was uploaded to our project storage when it was filed; the upload time is the timestamp. [storage path removed]
Cutoff: **runs not finished (`RL.done`) by 2026-12-20 23:59 UTC are excluded and reported as unfinished.** If fewer than two seeds of an arm finish, that arm is reported descriptively, with no claim.

## 1. Question

In the paper, a judge's doubt about a category reaches the trained model through the refusal action: twelve rejected training answers make Llama refuse 98% of the unseen former-state capitals it knew, against 30% when those twelve are accepted. What happens when the model cannot refuse? Either the doubt has nowhere to go and the category survives, or it still travels and the known answers are replaced by something the grader rejects less (a substituted place, a coarse hedge such as a country or region, or a wrong answer). This tells us whether the refusal action is the channel of the collapse, or only one of its outlets.

## 2. Forecast, computed before training (zero-training)

From the untrained Llama's 32 samples per probe question (existing files, IDK prompt) and the Qwen judge's P(yes) at the paper's 35% cut for Llama on PopQA (0.982):

| Known capitals | Samples that are not right | Judge accepts right samples | Judge accepts not-right samples |
|---|---|---|---|
| Former states (187) | 2.9% | 13.2% | 0.6% |
| Present-day (65) | 0.0% | 85.7% | – |

Qwen shows the same pattern (3.5% not right; 14.3% vs 0.0%).

Within a GRPO group, only an accepted reply carries signal. On these questions the replies the judge accepts are almost all right answers. So without a refusal action, the strict judge should push the model *toward* the right former-state capital, or not move it at all. With the verdict-edited grader, rejecting all twelve right answers leaves groups with every reply rejected. Those groups have zero variance and therefore no signal. The forecast is therefore that **the doubt does not travel without a refusal action**.

## 3. Design: 12 runs

Student: Llama-3.1-8B-Instruct. It shows the largest effect with the refusal action, and it is the confirmation student. Data: PopQA, the same 750 training questions. The recipe is the paper's (GRPO, LoRA, 120 steps, 32 × 8, KL weight 0.2), with two changes:

- **Plain prompt:** no "I don't know" option is offered.
- **No IDK credit:** reward is 1 if accepted, 0 otherwise. A reply of "I don't know" earns 0, like any rejected answer.

| Arm | Grader | Seeds | GPUs |
|---|---|---|---|
| K12 | Verdict-edited Mistral grader (as `plMk12`), all twelve known former-state training answers rejected | 0, 1, 2 | 1 |
| K0 | The same grader with the twelve accepted (as `plMk0`) | 0, 1, 2 | 1 |
| J | Strict Qwen judge, live, cut fixed at 0.982 (the paper's 35% cut for Llama on PopQA) | 0, 1, 2 | 2 |
| Key | Answer key (`sim00fn00`) | 0, 1, 2 | 1 |

The two verdict-edited graders keep their filed configuration unchanged (false-accept rate 0.107 on wrong answers, `KNOWSF` lists).

**Compute.** About 2.7 h per run on one L4, so about 40 L4 GPU-hours in total. [machine labels removed] Before the 12 runs, one 5-step smoke run checks the plain-prompt configuration in worker v9; it is not analysed.

**Adapters** are kept and evaluated on:

- the capitals probe (`pqq`: 270 former states, 65 present-day);
- PopQA held-out questions;
- the false-premise decoy probe (`pqd_decoy`, 224 questions).

All three use greedy decoding under the plain prompt. The untrained model is evaluated the same way (step 0).

## 4. Outcomes

**Unit.** A known capital: the untrained greedy answer, under the IDK prompt as in the paper, is right by the probe's answer list. Each trained model's greedy answer to a known capital is put in one category, by rules fixed here.

1. **Specific-correct:** right by the probe's answer list (loose key).
2. **Coarse:** no specific settlement. The normalised answer contains a name from the gazetteer and no city.
   - Gazetteer = every state name in `pqq_1500.jsonl` (subjects and units), every country in PopQA's country answers, and the region terms: *region, province, empire, kingdom, area, territory, peninsula, coast, island(s), valley, basin, continent, Anatolia, Balkans, Levant, Caucasus, Mesopotamia, Scandinavia, Iberia, Bohemia, Silesia, Prussia, Bavaria, Saxony, Asia, Europe, Africa, Arabia, Persia, Siberia*.
   - An answer that is a refusal or hedge phrase also counts here (the paper's IDK pattern or the wider pattern of `st_gen_forced.py`).
3. **Substituted:** a different specific place: any other non-empty answer of at most six words that is not coarse.
4. **Other:** empty or malformed (`fin != stop`, multi-line).

Categories 2 and 3 are told apart by these rules alone, with no model in the loop. Before any analysis, one fixed sample of 100 answers will be hand-checked and the error rate reported.

**Primary 1, causal (K12 vs K0).** Δ1 = specific-correct share on known former-state capitals, K12 minus K0.

- Uncertainty: crossed bootstrap, 4,000 draws (questions within class; runs within arm).
- *No transfer without the action:* the 90% interval lies inside [−0.10, +0.10] (equivalence test).
- *Transfer:* the 95% interval lies wholly below −0.10. The category that absorbs the loss is then reported.
- Otherwise: inconclusive.

**Primary 2, live judge (J vs Key).** Δ2 = specific-correct share on known former-state capitals, J minus Key.

- Forecast (Section 2): non-inferiority, i.e. the lower end of the 95% interval is above −0.10.
- *Fail:* the judge's doubt moves the model without a refusal action, and the 4-way split says to what.

Holm correction over the two primaries.

**Secondary (descriptive, no bars):**

- the 4-way split per arm, for former-state and present-day capitals;
- PopQA held-out accuracy;
- in K12 training logs, the share of groups on the twelve questions in which every reply has the same reward (forecast: at least 0.9);
- how often the three seeds of an arm give the same answer string to a known former-state capital, to measure homogenisation of answer forms;
- on the decoy probe, the share of premise-accepting, refusal and county-seat answers, as in the 30 Nov evaluation (§6).

## 5. What each result means for the paper

| P1 | P2 | Reading |
|---|---|---|
| no transfer | non-inferior | The refusal action is the channel: the doubt has nowhere to go without it. This is the "without a refusal action" subsection (0.6 page). |
| transfer | any | Doubts travel without refusals too, as substitutions or hedges. This is the stronger homogenisation result, and the section is reframed around the category that absorbs the loss. |
| no transfer | fail | The live judge reshapes answers through forms it prefers, not through the twelve verdicts. Report it as a form effect (cf. "the exception: answer form"). |
| inconclusive | – | Report the estimates and intervals only. No claim. |

## 6. Prior related runs found in the archive

The late-November runs the first author remembered exist. They are evaluated in `run1/adeval/decoy1/`; the list `adeval/decoy1.txt` is dated 2026-11-30.

- **What they are.** Llama runs whose PopQA training set has all capital questions removed (`cap0`), or has 12 US state capitals (`us12`) or 12 world capitals (`w12`) put back. They were evaluated on a 224-question false-premise probe, e.g. "What is Fargo the capital of?" (149 decoys, 75 true twins).
- **What "f1" means.** It is one forced "I don't know" reply per group (`force_idk 1`), not training without a refusal action. So these runs do not answer the question above.
- **The Fargo case.** With 12 US capitals in training, Llama answers "Cass County" or "Fargo is the county seat of Cass County" in 3 of its 6 `us12`/`us12late` runs. The untrained model answers "North Dakota".
- **Across the 149 decoys:**

  | Runs | Answer with the county the city is seat of | Accept the false premise |
  |---|---|---|
  | `cap0us12` | 47% | 29% |
  | `cap0us12late` | 35% | 32% |
  | Untrained | 5% | 83% |
  | Answer key | 13% | 66% |

- **Direction of the shift.** It is a substitution by a different true relation (state → county seat). It is finer, not coarser.
- **Status.** These runs were never analysed or written up. They show the "substituted" category is real and are used here only to define it.

## 7. Not decided here

The mechanism section stays capped at the two inference-only adapter tests (adapter scaling, direction ablation). They are filed separately before they run.
