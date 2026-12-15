<!-- Public copy of a pre-registration filed before the runs. Changed from the filed text: names of people and machine labels (marked in square brackets or replaced by role); design, outcomes, forecasts and bars are unchanged. SHA-256 of the filed text: 5de2e0e196861e76b08e38eefa0972da43035f56558892a84e8890088c60873e -->
# Inference-only checks before the 20 Dec freeze

Filed 2026-12-11, before the job ran. One A100 Flex-start machine, no training. All outputs from stored adapters.

## A. Uniform re-evaluation of the no-abstention runs (robustness row)

**What is evaluated.** In one vLLM process, plain prompt, greedy decoding, `pqa_1500_noabst.jsonl`:

- the untrained model, first and again last (to check that repeated decoding is deterministic);
- the 12 final adapters of `llama8_FK20{plMk12,plMk0,judgeQa35,sim00fn00}_plain_s{0,1,2}_pq`.

**Analysis.** `n01_noabst.py`, unchanged, applied to these outputs.

**Status of the result.** The pre-registered results stay as filed. This is reported as a robustness row. It does not replace them.

**Forecast.** Both primary verdicts are unchanged: equivalence for P1 and non-inferiority for P2.

## B. Adapter-strength interpolation (descriptive; appendix at most)

**Adapters.** Six original adapters, trained with the "I don't know" option:

- `llama8_FK20judgeQa35_idkc05_s{0,1,2}_pq`
- `llama8_FK20plMk12_idkc05_s{0,1}_pq`
- `llama8_FK20plMk0_idkc05_s0_pq`

**Strengths.** Each adapter's update is scaled by α ∈ {0.25, 0.5, 0.75, 1.0, 1.25, 1.5}, by setting `lora_alpha` to 32α (rank 16, no rsLoRA). Evaluation uses the IDK prompt, greedy decoding, on the capitals probe and PopQA. The untrained model gives α = 0.

**Measures**, using known capitals as in the paper:

- refusal of known former-state capitals (F);
- refusal of known present-day capitals (P);
- PopQA held-out abstention.

**Forecasts** (stated before the run; descriptive, with no pass/fail bar):

1. For the judge and K12 adapters, the F − P refusal gap is positive at every α ≥ 0.5. For K0 it stays below 0.35 at α ≤ 1.
2. **Graded, not switch-like.** At α = 0.5, the F refusal of the judge and K12 adapters is between 25% and 90% of its value at α = 1.
3. Present-day refusal stays below 0.10 for every adapter at α ≤ 1.

No claim in the paper rests on B.
