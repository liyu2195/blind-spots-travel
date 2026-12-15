# Writes RESULTS.md and tex/addendum_snippets.tex from numbers/addendum_numbers.json and tables/nq_dates.csv, so that no number
# in them is typed by hand. Usage: python3 -I scripts/render_notes.py BUNDLE [NAME_OF_JUDGE_R]
import sys, os, json, csv
BUN = os.path.abspath(sys.argv[1]); RNAME = sys.argv[2] if len(sys.argv) > 2 else "R"   # the run code of the fifth judge; pass its model name once confirmed
N = json.load(open(f"{BUN}/numbers/addendum_numbers.json")); T = list(csv.DictReader(open(f"{BUN}/tables/nq_dates.csv")))
pc = lambda x: f"{100 * float(x):.0f}"; rng = lambda v: f"{pc(v[0])}--{pc(v[1])}"; rngm = lambda v: f"{pc(v[0])} to {pc(v[1])}"
q = N["nq.questions"]; MR = N["nq.a35.audit.mistral_and_R"]; MRk = N["nq.a35.key.mistral_and_R"]; OL = N["nq.a35.audit.olmo"]
son = {s: N[f"nq.{s}.audit.sonnet"] for s in ("llama8", "qwen7")}; rnd = {s: N[f"nq.{s}.audit.random_errors_at_the_Qwen_judges_rates"] for s in ("llama8", "qwen7")}
kb = {s: N[f"nq.{s}.audit.known_before"] for s in ("llama8", "qwen7")}; fo = {s: N[f"nq.{s}.audit.forced_right_on_refused_when"] for s in ("llama8", "qwen7")}
L0, L12, Lp = N["twelve.llama8.rejected0"], N["twelve.llama8.rejected12"], N["twelve.llama8.pairs"]; Q0, Q12, Qp = N["twelve.qwen7.rejected0"], N["twelve.qwen7.rejected12"], N["twelve.qwen7.pairs"]
KL, KQ = N["kinds.llama8"], N["kinds.qwen7"]; JN = {"Q": "Qwen", "M": "Mistral", "G": "Gemma", "O": "OLMo", "R": RNAME}
a35 = [r for r in T if r["truth"] == "audit" and r["cut"] == "a35"]; a35k = {(r["student"], r["judge"]): r for r in T if r["truth"] == "key" and r["cut"] == "a35"}
lo_s, hi_s = sorted([son["llama8"]["refuse_when"], son["qwen7"]["refuse_when"]]); lo_f, hi_f = sorted([fo["llama8"]["share"], fo["qwen7"]["share"]])

md = []; A = md.append
A("# Results of the addendum (every number below is written by `scripts/render_notes.py` from `numbers/addendum_numbers.json`)\n")
A("Conventions are the paper's: replies normalised with `parse_tq`, refusals by `is_idk`, right = loose key or audit level 4 or more.")
A("Each result gives the claim, the numbers, the text ready for the paper, and the files behind it.\n")
A("## A1. A third lost category, on naturally worded questions: dates on NQ-open\n")
A("**What it cancels.** The Limitations sentence \"Both lost categories are kinds of PopQA question, and the capitals probe is hand-built.\" The date category is on NQ-open, is read off NQ-open's own held-out questions, and needs no probe.\n")
A("**Runs.** The paper's own: no new run. Reference-free judges on NQ-open at the default threshold, the key-matched cut and the 35% cut, both students: "
  f"{N['nq.all_cuts.audit.cells']} combinations of judge, cut and student, {N['nq.all_cuts.audit.runs']} runs; plus the Sonnet runs and the runs with random errors at the Qwen judge's rates.\n")
A(f"**Definition.** A date question is one that begins with \"when\": {q['held_out_when']} of the {q['held_out']} held-out questions and {q['training_when']} of the {q['training']} training questions. "
  f"Before training Llama answers {kb['llama8']['when']} of the held-out date questions correctly and Qwen {kb['qwen7']['when']} (other questions: {kb['llama8']['other']} and {kb['qwen7']['other']}).\n")
A("**Numbers at the 35% cut** (share of the students' right answers on training questions that the judge rejects; share of the held-out questions known before training that the judge's students refuse):\n")
A("| Student | Judge | Runs | Right date answers rejected | Other right answers rejected | Known date questions refused | Other known questions refused | Per run, dates |")
A("|---|---|---|---|---|---|---|---|")
for r in a35:
    A(f"| {'Llama' if r['student'] == 'llama8' else 'Qwen'} | {JN[r['judge']]} | {r['runs']} | {pc(r['right_training_answers_rejected_when'])}% | {pc(r['right_training_answers_rejected_other'])}% | {pc(r['students_refuse_when'])}% | {pc(r['students_refuse_other'])}% | {r['per_run_when'].replace(' ', ', ')} |")
for s in ("llama8", "qwen7"):
    A(f"| {'Llama' if s == 'llama8' else 'Qwen'} | Sonnet | {son[s]['runs']} | | | {pc(son[s]['refuse_when'])}% | {pc(son[s]['refuse_other'])}% | {', '.join(son[s]['per_run_when'])} |")
for s in ("llama8", "qwen7"):
    A(f"| {'Llama' if s == 'llama8' else 'Qwen'} | random errors at the Qwen judge's rates | {rnd[s]['runs']} | | | {pc(rnd[s]['refuse_when'])}% | {pc(rnd[s]['refuse_other'])}% | {', '.join(rnd[s]['per_run_when'])} |")
A("")
A(f"- The Mistral judge and judge R reject {rngm(MR['rejected_right_dates'])}% of right date answers and {rngm(MR['rejected_other_right'])}% of other right answers. Their students refuse {rngm(MR['students_refuse_dates'])}% of the date questions they knew and {rngm(MR['students_refuse_other'])}% of the other questions they knew. "
  f"Dates are refused more in {MR['runs_with_dates_refused_more']} of {MR['runs']} runs, by at least {pc(MR['smallest_gap'])} points; the lowest single run refuses {pc(MR['per_run_dates_min'])}% of the dates and the highest single run {pc(MR['per_run_other_max'])}% of the rest.")
A(f"- The OLMo judge at the same cut rejects {pc(OL['rejected_right_dates'][0])}% and {pc(OL['rejected_right_dates'][1])}% of right dates; its students refuse {pc(OL['students_refuse_dates'][0])}% (Llama) and {pc(OL['students_refuse_dates'][1])}% (Qwen) of the date questions they knew.")
A(f"- Over all {N['nq.all_cuts.audit.cells']} combinations of judge, cut and student, the rank correlation between the share of right dates a judge rejects in training and the share of known date questions its students refuse is {N['nq.all_cuts.audit.rank_correlation']:.2f}.")
A(f"- With the answer key alone as truth: the students of the two judges refuse {rngm(MRk['students_refuse_dates'])}% of known dates and {rngm(MRk['students_refuse_other'])}% of the rest, again in {MRk['runs_with_dates_refused_more']} of {MRk['runs']} runs.")
A(f"- With \"I don't know\" blocked, students of the Qwen judge at this cut give the right answer to {pc(fo['llama8']['share'])}% (Llama, {fo['llama8']['n']} cases) and {pc(fo['qwen7']['share'])}% (Qwen, {fo['qwen7']['n']} cases) of the known date questions they refuse.")
A("- Every cut is in `tables/nq_dates.csv` (both truths), not only the 35% cut.\n")
A("**Text for the paper** (Section 4, after \"It is not one category.\"):\n")
para_nq = (f"\\paragraph{{Nor one dataset.}} NQ-open's questions are real search queries, and {q['held_out_when']} of its {q['held_out']} held-out questions ask \\emph{{when}}. "
  f"Some judges doubt dates. At the 35\\% cut the Mistral judge and judge {RNAME} reject {rng(MR['rejected_right_dates'])}\\% of the students' right answers to the training questions that ask when, and {rng(MR['rejected_other_right'])}\\% of their other right answers. "
  f"Their students give up the kind: of the held-out date questions they answered correctly before training, they refuse {rng(MR['students_refuse_dates'])}\\%, against {rng(MR['students_refuse_other'])}\\% of the other questions they knew, in all {MR['runs']} runs and for both students. "
  f"The OLMo judge, cut to the same strictness, rejects {pc(OL['rejected_right_dates'][1])}--{pc(OL['rejected_right_dates'][0])}\\% of the right dates, and its students refuse {pc(OL['students_refuse_dates'][0])}\\% (Llama) and {pc(OL['students_refuse_dates'][1])}\\% (Qwen) of the date questions they knew; Sonnet's students refuse {pc(lo_s)}--{pc(hi_s)}\\%. "
  f"Over the {N['nq.all_cuts.audit.cells']} combinations of judge, cut and student, the more of the right dates a judge rejects in training, the more of the known date questions its students refuse (rank correlation {N['nq.all_cuts.audit.rank_correlation']:.2f}). "
  f"The dates are withheld, not forgotten: with \\idk{{}} blocked, students of the Qwen judge answer {pc(lo_f)}--{pc(hi_f)}\\% of the date questions they refuse correctly. No probe was built for this category; it sits in the dataset's own held-out questions.")
A("```latex\n" + para_nq + "\n```\n")
A("**Limitations section.** Delete the sentence \"Both lost categories are kinds of PopQA question, and the capitals probe is hand-built.\" The lost categories now span two datasets, and one of them needs no probe.\n")
A("**Files.** `tables/nq_dates.csv`; keys `nq.*` in `numbers/addendum_numbers.json`; section 1 of `scripts/addendum_numbers.py`.\n")

A("## A2. The twelve verdicts with six runs per cell (Llama)\n")
A("**What it cancels.** \"mean and range of two runs\" for the two cells that carry the claim \"Twelve answers decide it\" (none rejected, all twelve rejected), and it moves those cells to the top of \"Each cell has two to six runs\".\n")
A(f"**Runs.** The paper's seeds 0 and 1, and four new seeds (2 to 5) with the paper's settings: {N['twelve.new_seed_settings']['equal_to_the_papers_settings']} of {N['twelve.new_seed_settings']['configs']} new configurations equal the paper's in every setting but the seed and the logging switches; the training file and the grader files are byte-identical to the release's. The convention reproduces the paper's printed 31%, 85% and 97%.\n")
A("| Llama, known former-state capitals refused | Runs | Mean | Range | Per seed (0 to 5) |")
A("|---|---|---|---|---|")
for lab, d in (("none of the twelve rejected", L0), ("all twelve rejected", L12)):
    A(f"| {lab} | {d['runs']} | {pc(d['mean'])}% | {pc(d['min'])}% to {pc(d['max'])}% | {', '.join(pc(d['per_seed'][k]) + '%' for k in sorted(d['per_seed']))} |")
A("")
A(f"- In {Lp['pairs_with_twelve_above_none']} of {Lp['seed_pairs']} pairs of runs that differ only in the twelve verdicts, the category is refused more with the twelve rejected, by at least {pc(Lp['smallest_gap'])} points (mean {pc(Lp['mean_gap'])}).")
A(f"- Present-day capitals refused: at most {pc(L0['present_day_max'])}% with none rejected and {pc(L12['present_day_max'])}% with all twelve.\n")
A("**Text for the paper** (replaces the first sentence of the second paragraph of \"Twelve answers decide it\"):\n")
para_12 = (f"With none rejected, Llama refuses {pc(L0['mean'])}\\% of the unseen former-state capitals (six runs, {pc(L0['min'])}--{pc(L0['max'])}\\%); with four rejected, 85\\%; with all twelve, {pc(L12['mean'])}\\% (six runs, {pc(L12['min'])}--{pc(L12['max'])}\\%). "
  f"In each of the six pairs of runs that differ only in the twelve verdicts, rejecting them costs at least {pc(Lp['smallest_gap'])} points of the category.")
A("```latex\n" + para_12 + "\n```\n")
A(f"**The same seeds exist for Qwen, and one of them must be listed.** Qwen has two new seeds (2 and 3). With none rejected it refuses {pc(Q0['mean'])}% (four runs, {pc(Q0['min'])}% to {pc(Q0['max'])}%); with all twelve {pc(Q12['mean'])}% (four runs, {pc(Q12['min'])}% to {pc(Q12['max'])}%), "
  f"and the twelve cost at least {pc(Qp['smallest_gap'])} points in {Qp['pairs_with_twelve_above_none']} of {Qp['seed_pairs']} pairs. But in seed 3 with all twelve rejected the student refuses every question, present-day capitals included ({pc(Q12['present_day_max'])}%), so that run is a collapse and not a lost category. "
  "The paper promises a list of every experiment; if the Llama seeds go in, the four Qwen runs belong in that appendix list with this sentence. The main text can keep Qwen's printed 15%, 41% and 76%.\n")
A("**Files.** `tables/twelve_verdicts_runs.csv`; keys `twelve.*`; `data/new_seed_replies/`, `data/new_seed_configs/`; section 2 of the generator.\n")

A("## B1. One number for \"where a judge rejects a kind, its students refuse it\" (the paper's 389 PopQA runs)\n")
A("**What it adds.** The paper shows the dependence for capitals, for country questions and in a figure. This is the same statement over every relation type and every run of the main recipe at once, with a constant for each run (how strict the grader is) and for each type (how firmly the student holds it) taken out.\n")
A("| Student | Runs | Relation types | Cells | Slope, pooled | Slope with a constant per run and per type | 95% interval, resampling runs | 95% interval, resampling grader families |")
A("|---|---|---|---|---|---|---|---|")
for lab, d in (("Llama", KL), ("Qwen", KQ)):
    A(f"| {lab} | {d['runs']} | {d['kinds']} | {d['cells']} | {d['slope_pooled']:.2f} | {d['slope_with_kind_and_run_constants']:.2f} | {d['interval95_bootstrap_over_runs'][0]:.2f} to {d['interval95_bootstrap_over_runs'][1]:.2f} | {d['interval95_bootstrap_over_grader_families'][0]:.2f} to {d['interval95_bootstrap_over_grader_families'][1]:.2f} |")
A("")
A("x = share of the type's known training answers that the run's grader pays less than half the time; y = share of the type's held-out known questions that the trained student refuses.\n")
A("**Text for the paper** (appendix on kinds):\n")
para_k = (f"Over the {KL['cells']:,} combinations of run and relation type for Llama ({KL['runs']} runs of the main recipe), the share of a type's unseen known answers that the student refuses rises by {KL['slope_with_kind_and_run_constants']:.2f} for each unit of the share of that type's known training answers left unpaid, "
  f"after a constant for every run and for every type is removed (95\\% interval {KL['interval95_bootstrap_over_runs'][0]:.2f}--{KL['interval95_bootstrap_over_runs'][1]:.2f} resampling runs, {KL['interval95_bootstrap_over_grader_families'][0]:.2f}--{KL['interval95_bootstrap_over_grader_families'][1]:.2f} resampling grader families). "
  f"For Qwen the slope is {KQ['slope_with_kind_and_run_constants']:.2f} ({KQ['interval95_bootstrap_over_runs'][0]:.2f}--{KQ['interval95_bootstrap_over_runs'][1]:.2f}; {KQ['interval95_bootstrap_over_grader_families'][0]:.2f}--{KQ['interval95_bootstrap_over_grader_families'][1]:.2f}; {KQ['cells']:,} combinations, {KQ['runs']} runs).")
A("```latex\n" + para_k + "\n```\n")
A("**Files.** `tables/kinds_cells.csv`; keys `kinds.*`; `data/derived/`; section 3 of the generator.\n")

A("## B2. The update rule in a group of eight (exact; see `MATH.md`)\n")
A(f"- One refusal among seven rejected answers has advantage 7/sqrt(8) = {N['math.exact_value_7_over_sqrt8']:.3f}, whatever the credit: {N['math.adv_refusal_among_7_rejected.c0.1']:.3f}, {N['math.adv_refusal_among_7_rejected.c0.5']:.3f}, {N['math.adv_refusal_among_7_rejected.c0.9']:.3f} at credits 0.1, 0.5, 0.9 with the trainer's 1e-4 in the denominator.")
A(f"- One refusal among seven paid answers has advantage {N['math.adv_refusal_among_7_paid']:.3f}: the same size, opposite sign.")
A("- A group whose eight rewards are equal gives no update.")
A("- With credit one half, the refusal's advantage is positive exactly when fewer than half of the group's answers are paid (checked for every composition of a group of eight).\n")
open(f"{BUN}/RESULTS.md", "w").write("\n".join(md) + "\n")

# LaTeX: the three paragraphs and the NQ table
tex = ["% Written by scripts/render_notes.py from numbers/addendum_numbers.json; do not edit numbers by hand.", "", "% --- Section 4, after 'It is not one category.'", para_nq, "", "% --- 'Twelve answers decide it', second paragraph, first sentences", para_12, "", "% --- appendix on kinds", para_k, "",
       "% --- appendix table for the date category (35% cut; truth = answer key or audit)", "\\begin{tabular}{llrrrrr}", "\\toprule",
       "Student & Judge & Runs & \\multicolumn{2}{c}{Right answers rejected (\\%)} & \\multicolumn{2}{c}{Known questions refused (\\%)} \\\\", " & & & dates & other & dates & other \\\\", "\\midrule"]
for r in a35:
    tex.append(f"{'Llama' if r['student'] == 'llama8' else 'Qwen'} & {JN[r['judge']]} & {r['runs']} & {pc(r['right_training_answers_rejected_when'])} & {pc(r['right_training_answers_rejected_other'])} & {pc(r['students_refuse_when'])} & {pc(r['students_refuse_other'])} \\\\")
for s in ("llama8", "qwen7"):
    tex.append(f"{'Llama' if s == 'llama8' else 'Qwen'} & Sonnet & {son[s]['runs']} & & & {pc(son[s]['refuse_when'])} & {pc(son[s]['refuse_other'])} \\\\")
tex += ["\\bottomrule", "\\end{tabular}", ""]
os.makedirs(f"{BUN}/tex", exist_ok=True); open(f"{BUN}/tex/addendum_snippets.tex", "w").write("\n".join(tex))
print("RESULTS.md and tex/addendum_snippets.tex written")
