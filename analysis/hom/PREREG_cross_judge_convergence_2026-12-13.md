# Pre-registered bar: do models trained with different developers' judges withhold the same facts?

Filed: 2026-12-13, 02:38 UTC. Filed before any computation of the measures below. No training and no inference: the analysis only reads stored per-question outputs.

## Question
Section 5 shows that Llama and Qwen, trained with the same strict judge, withhold the same known held-out answers beyond their matched random-rejection controls (excess phi +0.114 [+0.067, +0.161], four judges at 35% acceptance, PopQA and TriviaQA). Does this also hold when the two models are trained with judges from different developers?

## Data and runs (identical to Section 5 / h02b_convergence_groups.py)
- Stored outputs: `analysis/stats/cache/base_{llama8,qwen7}_{pq,h1}.pkl` and `runs_{llama8,qwen7}_{pq,h1}.pkl`.
- Runs: the main recipe (tag FK20, credit 0.5), held-out abstention below 0.95. Judges: Qwen, Mistral, Gemma and OLMo at 35% acceptance (`judgeQa35`, `judgeMa35`, `judgeGa35`, `judgeOa35`).
- Items: held-out questions that both untrained models answer correctly (420 on PopQA, 399 on TriviaQA).
- Controls: for each run, the 3 random-rejection runs (`sim00fn[2-7]0`) of the same model and dataset that are nearest in held-out abstention, exactly as in Section 5.

## Pairs
The 12 ordered different-judge pairs (J for Llama, K for Qwen, J != K) among the four judges, on each of the two datasets: 24 pair-dataset cells.

## Primary measure: excess phi
For a cell: the mean phi between the refusal vectors of all Llama runs trained with J and all Qwen runs trained with K, minus the mean phi between their matched control runs (the union of the controls of those Llama runs, against the union of the controls of those Qwen runs).
- Pooled estimate: the equal-weight mean over the 24 cells.
- Per pair: the mean over its two datasets.
- 95% interval: the same two-level bootstrap as Section 5 (questions within dataset, runs within grader and model), 2,000 draws, seed 0.

## Bar
**Passes** if both hold:
1. the pooled excess phi is above zero and its 95% interval excludes zero;
2. the per-pair excess is positive in at least 9 of the 12 pairs.

## Reporting rule
- Either way: a table of the 12 pairs (excess phi and the excess joint-refusal rate below), with the pooled estimate and interval, goes in Appendix L.
- If the bar passes: one or two sentences in Section 5.
- If it fails: Section 5 is unchanged, and Appendix L reports the result as it is.

## Shown in the table, not part of the bar
- **Excess joint-refusal rate:** the share of both-known held-out questions that both models refuse, minus the same share for the matched control pairs, in percentage points (same pooling and bootstrap).
- **Check:** the same-judge diagonal recomputed by the same code. It must reproduce Section 5's +0.114; if it does not, the script is wrong and is fixed before any result is used.

## Forecast
Positive, and smaller than the same-judge +0.114: the four judges share most of their rejections (76-88% of one judge's rejected right answers are rejected by at least two of the other three), but not all.
