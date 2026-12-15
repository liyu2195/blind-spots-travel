<!-- Public copy of a pre-registration filed before the runs. Changed from the filed text: names of people and machine labels (marked in square brackets or replaced by role); design, outcomes, forecasts and bars are unchanged. SHA-256 of the filed text: 9d90bb4a2881899eada18a92e9ac6551819cbd02258ba54ea27bed9e04544acd -->
# Addendum 1 to the no-abstention pre-registration

Filed 2026-12-10, after the first author's sign-off and before any run, including the smoke runs. It clarifies the design. It changes no outcome, bar or forecast.

## 1. How a refusal is graded

The draft said that a reply of "I don't know" earns 0 "like any rejected answer". More precisely, it is graded exactly like a wrong answer:

- **Verdict-edited graders (K12, K0):** a reply that is not a strict key match is accepted at random with probability 0.107. This is the filed false-accept rate, and it applies to refusals too. The accepted reply earns 1.
- **Strict Qwen judge:** a refusal earns the judge's verdict at the 0.982 cut.
- **Answer key:** a refusal earns 0.

On the twelve questions in K12, a group therefore carries signal only when two things happen:

1. one of its eight replies is not the strict right answer;
2. that reply wins the 0.107 draw.

The forecast (no transfer) is unchanged. The secondary check on zero-variance groups measures exactly this.

## 2. Smoke runs

There are two 5-step smoke runs, not one:

- one with the verdict-edited grader;
- one with the live judge, which needs the 2-GPU judge server.

Neither is analysed.

## 3. Configurations

The configurations are the filed ones:

- K12 and K0: `queue/p38d` `plMk12` / `plMk0`;
- J: `llama8_FK20judgeQa35`, with JT 0.982 and the judge Qwen/Qwen3.5-9B in fp8, as in the original runs;
- Key: `llama8_FK20sim00fn00`.

They differ from the originals only in:

- `PROMPT=plain`;
- `IDK=-1` (no credit);
- `EVALF=pqa_1500_noabst.jsonl`: the PopQA 1,500 questions, then the capitals probe (idx 30000+), then the decoy probe (idx 40000+);
- `OUTNAME` (`llama8_FK20<grader>_plain_s<seed>_pq`).

## 4. Run order

The queue is ordered seed 0 of every arm, then seed 1, then seed 2, so that a cutoff leaves the arms balanced.

## 5. Worker

Worker v19 uploads each final adapter to `run1/adapters/<run>/ck120/`.
