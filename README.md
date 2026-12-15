# Blind Spots Travel, Knowledge Stays Home

Code, run outputs and analysis for the paper

> **Blind Spots Travel, Knowledge Stays Home: How LLM Judges Teach Different Models to Withhold the Same Facts**
> Liang Yue (University of Colorado Boulder), Guangzeng Han (University of Memphis) and Eric A. Vance (University of Colorado Boulder), 2026.
> arXiv:2611.25191 (version 2).

Repository: https://github.com/liyu2195/blind-spots-travel

We train 7–8B language models with reinforcement learning (GRPO with LoRA) to answer closed-book questions or say "I don't know",
and we change only the grader that gives the reward: an answer key, LLM judges of the student's size, a much stronger judge, graders
whose errors we place by hand, and the student's own 32-sample vote. The paper asks what a trained model takes from its grader to
questions it never trained on, and whether different models trained with the same judges come to withhold the same knowledge. This repository holds what is needed to check that answer: the training code, the configuration and
the answers of every run, the judges' scores, the audit labels, the capitals probe and the scripts that compute every number in the paper.

## What is here

| Folder | Content |
|---|---|
| `paper/` | LaTeX source of version 2 of the paper and the scripts that write all its tables, number macros and figures from the analysis outputs and the raw answers (INDEX.md names the source of each number). Version 1, with `check_paper.py` for its 130 statements, is at tag `v1.0` |
| `analysis/` | The analysis scripts with the outputs they wrote (`*_out.txt`, `*.json`). `INDEX.md` says which file each number of the paper comes from |
| `analysis/fix_ledger/ledger.md` | The ledger of the 95 claims we tested during analysis, with the ones that failed |
| `data/` | Question sets (training and held-out), the capitals probe (`pqq_1500.jsonl`), the fresh questions, the own-vote keys and the rejection sets of the designed graders |
| `training/` | Training and evaluation code (`code/`), the job scripts as they ran (`jobs/`), the queue files that configured the runs (`queues/`) and one configuration line per run (`configs/run_configs.tsv`) |
| `runs/` | Not in git. Answers and logs of every run, answers of the untrained students with the judges' scores, and the probe answers. Download from the release page (below) |

## Version 2 (December 2026)

This version goes with version 2 of the paper. It adds:

- `paper/`: the LaTeX source of version 2 and the scripts that write every one of its tables, number macros and figures
  (`gen_*.py`, `apply_terms_tabs.py`, `make_figs_r2.py` for the tables and figures carried over; `theme_data.py`, `gen_theme_app.py`,
  `gen_cross_table.py` and `make_fig_theme.py` for the new ones).
- `analysis/hom/`: convergence between model families (Section 5, Appendix L), including the check with different judges and the bar we filed before running it.
- `analysis/noabst/`: the pre-registered runs without an "I don't know" option (Section 4, Appendix I) and adapter strength (Appendix J).
- `analysis/addendum/`: added seeds for the twelve-verdict test, the date questions on NQ-open, the slope over relation types and other checks.
- `analysis/general/g10_log_recount.py` and `g10_run_manifest.tsv`: the count of training logs and GPU-hours (Appendix A).
- One new archive on the release page (below): `runs_v2_additions.tar.gz`.

## Getting the run outputs

The large files are attached to the [release page](../../releases) of this repository. Download them and unpack each one in the top folder of the repository:

```
tar xzf runs_rl.tar.gz          # runs/run1/rl/<run>/: answers after training (eval_rl_ck120.jsonl), before (eval_rl_ck0.jsonl), training log
tar xzf runs_untrained.tar.gz   # runs/run1/base/: 32 samples per question from the untrained students, judge scores, hidden states
tar xzf runs_probes.tar.gz      # runs/run1/adeval/: answers of the kept adapters to the capitals probe, the fresh questions, forced decoding
tar xzf analysis_caches.tar.gz  # optional: the caches the analysis scripts build from the files above (saves hours)
# version 2 (release v2.0):
tar xzf runs_v2_additions.tar.gz     # added seeds (run1/rl_seeds, adeval/probe2_seeds), forced answers on NQ-open (adeval/fheld_nq),
                                     # the twelve runs without "I don't know" (run1/rl/*_plain_*), their re-evaluation in one process
                                     # (run1/rl_noabst_uniform) and the scaled adapters' answers (adeval/ascale)
```

The December scripts read `analysis/stats/cache/`. Build it from the run outputs (about two minutes):
`cd analysis/stats && for s in llama8 qwen7; do for d in pq h1 nq; do python s01_cache.py $s $d; done; done`

The caches are Python pickles. Load pickles only from a source you trust; every cache can be rebuilt from the run outputs with the
builder script in its folder (for example `analysis/stats/s01_cache.py`).

## Checking the numbers

Version 2 of the paper (from the top folder, with all archives unpacked):

```
pip install -r requirements.txt
cd paper
python paper_numbers.py
python gen_tables.py && python gen_main_table.py && python gen_app_tables.py && python gen_trans_tables.py && python gen_forced_tables.py && python gen_addendum_tables.py
python apply_terms_tabs.py        # the tables in the paper's vocabulary (terms.py)
python fig1_data.py && python make_figs_r2.py
python theme_data.py && python gen_theme_app.py && python gen_cross_table.py && python make_fig_theme.py
pdflatex paper && pdflatex paper  # paper.bbl is included
```

Before releasing version 2 we ran these scripts in a copy of this repository holding exactly the runs of the `v1.0` archives plus
`runs_v2_additions.tar.gz`, with `analysis/stats/cache` rebuilt from them: they write every table, number macro and figure of the paper
identical to the ones in it (figures compared pixel by pixel). The December analysis scripts (`analysis/hom/h01`-`h07`,
`analysis/noabst/n01` as filed and on the one-process re-evaluation, `n02`) write their outputs again byte for byte.
`analysis/general/g10_log_recount.py --manifest` counts the training logs from the manifest of our run store, which holds more run
folders than the archives (pilot, smoke-test and exploratory runs that no result uses).

Version 1 of the paper (tag `v1.0`):

```
pip install -r requirements.txt
cd paper
python paper_numbers.py        # main table, capitals refused, wrong answers per 100 (reads the raw answers of the runs)
python gen_tables.py && python gen_main_table.py && python gen_app_tables.py && python gen_trans_tables.py && python gen_forced_tables.py
python fig1_data.py && python make_figs.py && python make_fig_ladder.py
python check_paper.py > check_paper_out.txt   # 130 statements of the paper against the files they come from; the last line is "FAILURES: 0"
pdflatex paper && pdflatex paper   # paper.bbl is included
```

Each analysis script is run from its own folder (`cd analysis/supplement && python s22_transitions.py`). The scripts find the top
folder of the repository by the file `.repo_root`, so the repository can live anywhere. `analysis/RERUN_STATUS.md` lists, for every
script, whether we reran it from a fresh copy of this repository and whether it wrote the same files again.

### What we checked before releasing version 1

From a fresh copy of this repository at another location, with the archives unpacked:

1. The main caches, rebuilt from the run outputs with `analysis/stats/s01_cache.py`, are identical byte for byte to the ones in `analysis_caches.tar.gz`.
2. The ten scripts in `paper/`, run after everything else, write the same tables and number files again, and `check_paper.py` ends with `FAILURES: 0`.
3. Of the 297 scripts in `analysis/` and `paper/`, 259 ran to the end, 35 need arguments, 2 call the Anthropic API and were not run, and 1 needs the responses that are not released.
   They wrote 375 files again: 368 are identical to the released file and 7 differ.

The released outputs are the ones the paper quotes. The few files that differ print their running time, store the path of the copy they ran in,
or carry a resampled value that moves in the third decimal. `analysis/RERUN_STATUS.md` lists every script and every differing file with its reason.

## Reading a run name

Added in version 2: `_plain_` runs have no "I don't know" option in the prompt (`llama8_FK20<grader>_plain_s<k>_pq`); the seeds added for
the twelve-verdict test are named with the set `tw` (PopQA cells, `run1/rl_seeds/`).


`<student>_<recipe><grader>_idkc<credit>_s<seed>_<dataset>`, for example `llama8_FK20judgeQa35_idkc05_s0_pq`.

- Students: `qwen7` (Qwen2.5-7B-Instruct), `llama8` (Llama-3.1-8B-Instruct); smaller students `phi4m`, `smol3`, `granite`.
- Datasets: `pq` PopQA, `h1` TriviaQA, `nq` NQ-open (750 training questions and about 750 held-out questions each).
- `FK20`: the recipe of the paper (GRPO, 120 steps, 32 questions with 8 samples each, KL weight 0.2). `idkc05`: "I don't know" earns 0.5.
- Graders: `sim00fn00` answer key; `sim00fnXX` answer key with random rejections; `judge<J><cut>` an LLM judge (`Q` Qwen, `M` Mistral, `G` Gemma,
  `O` OLMo) at its default threshold (`t50`), at the cut that accepts as many answers as the answer key (`acc`), or at the cut that accepts
  50% or 35% of answers (`a50`, `a35`); `judgeQRt50` the Qwen judge shown the reference; `apiS55` Sonnet; `frzVOTE<k>` the student's own vote
  with a cut of k of 32; `frzMAJ35` a jury of five judges; `pl...` graders whose verdicts we set by hand (verdict-edited graders; Section 2 and Appendix C of version 2).

The exact settings of a run are its line in `training/configs/run_configs.tsv`. Appendix T of version 2 of the paper lists every experiment.

## What is not here

- The LoRA adapters. The answers of every run are here; the weights are not.
- The model responses of the one experiment with harmful requests (version 1 of the paper, Appendix N, "Open-ended requests with a refusal option"). Its scorer and its results are in `analysis/supplement/s14_sf_step0.*`.
- Records of individual crowd annotators. `analysis/extra/human_check/` has the three labels per item without annotator identifiers, which is what the reported agreement is computed from.

## Data sources and licences

The questions come from TriviaQA (Joshi et al., 2017), PopQA (Mallen et al., 2023) and NQ-open (Kwiatkowski et al., 2019; Lee et al., 2019),
and remain under the licences of those datasets (NQ-open: CC BY-SA 3.0). The code is under the MIT licence (`LICENSE`). Everything we produced
(run outputs, judge scores, audit labels, the capitals probe, tables) is under CC BY 4.0 (`LICENSE-DATA.md`).

## Citation

```
@article{yue2026blindspots,
  title   = {Blind Spots Travel, Knowledge Stays Home: How {LLM} Judges Teach Different Models to Withhold the Same Facts},
  author  = {Yue, Liang and Han, Guangzeng and Vance, Eric A.},
  journal = {arXiv preprint arXiv:2611.25191},
  year    = {2026}
}
```

Questions: liyu2195@colorado.edu
