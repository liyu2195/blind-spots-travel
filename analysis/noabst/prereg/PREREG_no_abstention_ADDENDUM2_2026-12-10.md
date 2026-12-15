<!-- Public copy of a pre-registration filed before the runs. Changed from the filed text: names of people and machine labels (marked in square brackets or replaced by role); design, outcomes, forecasts and bars are unchanged. SHA-256 of the filed text: 9ffe2cd6a16572123104eb2b88103bedf177a6c2ce7b18da6319301bb0783ac8 -->
# Addendum 2 to the no-abstention pre-registration

Filed 2026-12-10, after the smoke runs and while the main runs were starting, before any main-run output existed.

## 1. The analysis script is fixed

`prereg/addendum_noabst_files/n01_noabst.py` implements the filed rules. It was tested only on the 5-step smoke run.

Two details were fixed in its header before any main output:

- **Stopword list for the "no city" test.** Words that do not count as a specific settlement: *the, of, a, an, and, in, its, it, is, was, capital, city, former, modern, present, day, today, now, historic(al), part*, and the compass and size words.
- **Gazetteer.** It is built from the probe's subjects only. The probe file has no "unit" field.

## 2. One secondary outcome is dropped

The share of zero-variance groups on the twelve questions cannot be computed: the trainer logs only per-step aggregates.

## 3. Evaluation fix (`VLLM_USE_FLASHINFER_SAMPLER=0`)

The first smoke evaluation failed. pip now installs nvcc 13.5 with CCCL 13.3 headers, and vLLM's FlashInfer top-p/top-k sampler then fails to compile when the engine starts.

Worker v19a (`jobs_src/acl_st_89_worker19a.sh`) sets `VLLM_USE_FLASHINFER_SAMPLER=0`. This cannot change any output:

- training samples with HF generate, not vLLM;
- vLLM is used only for greedy evaluation and for the judge's P(yes).

The failed smoke run (`llama8_SMOKEplMk12`) was re-run as `llama8_SMOKE2plMk12`, which passed: 2,059 evaluation rows and the adapter uploaded.

## 4. Hardware

**Arms K12, K0 and Key** run on A100 40 GB Flex-start machines (not preemptible). L4 Spot and L4 on-demand were out of stock in every zone tried. Hardware changes only training speed, not the recipe.

**Arm J** needs the judge on 2×L4, as in the original runs: Qwen/Qwen3.5-9B in fp8, with the 0.982 cut calibrated there. It is waiting for L4 capacity, and the 20 Dec cutoff applies.
