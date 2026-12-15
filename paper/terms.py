"""Term map of the December revision (r2): the vocabulary of the earlier draft -> the vocabulary of this one.
Used three ways, always with the same functions, so that text, tables and number checks stay in step:
  build_appendix_r2.py   appendix_checkpoint.tex -> appendix.tex (then the explicit edits listed there)
  apply_terms_tabs.py    the generated tables in tabs/ (idempotent: no output of a rule matches a rule)
  check_paper.py         every appendix snippet of the earlier check script is mapped before it is looked up
\\label, \\ref, \\tabin, \\cite and \\includegraphics arguments are never touched.

  own vote (as grader)          -> self-consistency reward        true reward        -> gold reward
  vote rule / yardstick         -> self-consistency baseline      student            -> model
  N% cut                        -> N% acceptance                  kind (of question) -> category
  key-matched cut               -> matched acceptance             hand-set verdicts  -> edited verdicts
  cut (of a judge, generic)     -> acceptance level               cut (agreement)    -> threshold
"""
import re
_PROT = re.compile(r"(\\(?:label|ref|tabin|input|bibliography|includegraphics(?:\[[^\]]*\])?|cite[tp]?)\{[^}]*\})")

def _apply(rules, s):
    parts = _PROT.split(s)
    for i in range(0, len(parts), 2):
        p = parts[i]
        for pat, rep in rules: p = pat.sub(rep, p)
        parts[i] = p
    return "".join(parts)

def _R(pairs): return [(re.compile(a), b) for a, b in pairs]

CORE = _R([
    # ---- the self-consistency reward (was: the student's own vote) and the baseline (was: the vote rule, the yardstick)
    (r"The student's own vote as a yardstick", "Self-consistency as a baseline"),
    (r"The student's own vote as the grader", "Self-consistency as the reward"),
    (r"Student's own vote as grader", "Self-consistency reward"),
    (r"\bThe student's own vote\b", "The self-consistency reward"),
    (r"\bthe student's own vote\b", "the self-consistency reward"),
    (r"\bStudent's own vote\b", "Self-consistency reward"),
    (r"\bstudent's own vote\b", "self-consistency reward"),
    (r"\btrained on (?:their|its) own vote\b", "trained with the self-consistency reward"),
    (r"\b(?:their|its) own vote\b", "the self-consistency reward"),
    (r"\bThe own vote\b", "The self-consistency reward"),
    (r"\bthe own vote\b", "the self-consistency reward"),
    (r"\bOwn vote\b", "Self-consistency reward"),
    (r"\bThe own-vote students\b", "Models trained with the self-consistency reward"),
    (r"\bthe own-vote students\b", "the models trained with the self-consistency reward"),
    (r"\bown-vote students\b", "models trained with the self-consistency reward"),
    (r"\bown-vote\b", "self-consistency"),
    (r"\bown vote\b", "self-consistency reward"),
    (r"\bvote rule\b", "self-consistency baseline"),
    (r"\byardstick\b", "baseline"),
    # ---- gold reward
    (r"\bTrue reward\b", "Gold reward"), (r"\btrue reward\b", "gold reward"),
    # ---- matched acceptance (was: the key-matched cut)
    (r"\bAt the key-matched cut\b", "At matched acceptance"),
    (r"\bat the key-matched cut\b", "at matched acceptance"),
    (r"\bThe key-matched cut\b", "Matched acceptance"),
    (r"\bthe key-matched cut\b", "matched acceptance"),
    (r"\bKey-matched cut\b", "Matched acceptance"),
    (r"\bkey-matched cut\b", "matched acceptance"),
    (r"\bkey-matched and (\d+\\%) cuts\b", r"matched and \1 acceptance"),
    (r"(?<=& )key-matched(?= &)", "matched"),
    (r"\bkey-matched\b", "matched acceptance"),
    # ---- N% acceptance (was: the N% cut)
    (r"\bThe (\d+\\%) cut\b", r"Acceptance of \1"),
    (r"\b(?:the|its|their) (\d+\\%) cuts?\b", r"\1 acceptance"),
    (r"(\d+\\%) cuts?\b", r"\1 acceptance"),
    # ---- model (was: student)
    (r"\bstudent--dataset\b", "model--dataset"),
    (r"\b(Qwen2\.5-7B|Llama-3\.1-8B) student\b", r"\1"),
    (r"\bStudent(s?)\b", r"Model\1"), (r"\bstudent(s?)\b", r"model\1"),
    # ---- category (was: kind)
    (r"\bKinds of question on fresh PopQA questions\b", "Question categories on fresh PopQA questions"),
    (r"\bKinds of question\b", "Categories of questions"), (r"\bkinds of question\b", "categories of questions"),
    (r"\bkind of question\b", "category of questions"),
    (r"\bKinds\b", "Categories"), (r"\bkinds\b", "categories"), (r"\bKind\b", "Category"), (r"\bkind\b", "category"),
    # ---- verdict-edited graders (was: graders with hand-set verdicts)
    (r"\bgraders with hand-set verdicts\b", "verdict-edited graders"),
    (r"\bhand-set graders\b", "verdict-edited graders"),
    (r"\bhand-set verdicts\b", "edited verdicts"),
    (r"\bHand-set verdicts\b", "Edited verdicts"),
    (r"\bDesigned graders\b", "Verdict-edited and other constructed graders"),
    # ---- phrasing that follows from the renames
    (r"\b([Mm])odels of the self-consistency reward\b", r"\1odels trained with the self-consistency reward"),
    (r"\bstay home\b", "stay on their questions"), (r"\bstays home\b", "stays on its question"),
    (r"\btravels\b", "transfers"), (r"\btravel\b", "transfer"),
    (r"\bStays home\b", "Stays on its question"), (r"\bTravels\b", "Transfers"),
])
_NOTCUT = r"(?<![:\w-])"          # not inside fig:cut, short-cut, ...
CUT_ACC = _R([
    (_NOTCUT + r"(?<!judge )cuts\b", "acceptance levels"),
    (_NOTCUT + r"cut\b", "acceptance level"),
    (r"\bCut\b", "Setting"),
    (r"\b([Aa]) acceptance\b", r"\1n acceptance"),
])
CUT_THR = _R([
    (_NOTCUT + r"(?<!judge )cuts\b", "thresholds"),
    (_NOTCUT + r"cut\b", "threshold"),
    (r"\bCut\b", "Threshold"),
])

def core(s): return _apply(CORE, s)
def cut_acc(s): return _apply(CUT_ACC, s)
def cut_thr(s): return _apply(CUT_THR, s)
_OWN = re.compile(r"own[ -]vote", re.I)
_SPLIT = re.compile(r"(?<=[.;:!?])(\s+)|(\n)")
def auto(text, thr_default=False):
    """Whole documents: sentence by sentence, 'cut' becomes 'threshold' where the sentence is about the own vote (or thr_default), else
    'acceptance level'."""
    out = []
    for chunk in re.split(r"((?<=[.;:!?])\s+|\n)", text):
        if not chunk.strip(): out.append(chunk); continue
        c = core(chunk)
        out.append(cut_thr(c) if (thr_default or _OWN.search(chunk)) else cut_acc(c))
    return "".join(out)

def variants(s):
    """The forms a sentence of the earlier draft can take in this one (for the number checks)."""
    c = core(s); out = [c, cut_acc(c), cut_thr(c)]
    return list(dict.fromkeys(out))

if __name__ == "__main__":
    for t in ("the student's own vote at the 35\\% cut", "At the key-matched cut the OLMo judge", "Qwen judge, 35\\% cut & 3", "every kind (Figure~\\ref{fig:cut}) at each cut", " & key-matched & 0.881"):
        print(t, "->", variants(t))
