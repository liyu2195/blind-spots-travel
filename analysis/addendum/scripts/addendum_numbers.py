# Addendum for "Blind Spots Travel, Knowledge Stays Home": every number of the addendum, recomputed from saved outputs.
# CPU only; reads the paper's release tree, the released run outputs and the small data folder of this bundle; writes
# numbers/addendum_numbers.json, numbers/provenance.tsv and tables/*.csv.
#
# Usage (paths are arguments so that the script runs unchanged inside the paper's repository):
#   python3 -I scripts/addendum_numbers.py RELEASE RUN1 BASE BUNDLE
#     RELEASE  root of the paper's release (holds data/, training/code/st_common.py, training/configs/run_configs.tsv,
#              analysis/extra/apitest/)
#     RUN1     the run outputs: RUN1/rl/<run>/eval_rl_ck120.jsonl, RUN1/adeval/probe2/, RUN1/adeval/fheld_nq/
#     BASE     folder with the untrained students' samples and the judges' scores (<student>_nqo_1500_n32_s1.jsonl,
#              score_<J>_<student>_nqo_1500_n32_s1.jsonl); normally RUN1/base
#     BUNDLE   this bundle (holds data/new_seed_replies/, data/derived/)
#
# Conventions are the paper's: a reply is normalised with st_common.parse_tq; it is a refusal if st_common.is_idk; it is right
# if st_common.tq_correct accepts it against the reference strings (the "loose key") or, with truth = "audit", if the pooled
# Sonnet audit gives that (question, normalised answer) a median level of 4 or more (analysis/supplement/aud.py).
import sys, os, re, json, glob, csv, collections
import numpy as np

REL, RUN1, BASE, BUN = [os.path.abspath(p) for p in sys.argv[1:5]]
sys.path.insert(0, REL + "/training/code"); import st_common as C
L = lambda f: [json.loads(l) for l in open(f)]
NUM, PROV = {}, []
def put(key, value, source, how):
    NUM[key] = value; PROV.append((key, json.dumps(value), source, how))

# ---------------------------------------------------------------------------------------------------------------------
# 0. The update rule in numbers (checks of the algebra in MATH.md; no data)
def adv(rewards):
    r = np.array(rewards, float); sd = r.std(ddof=1)
    return np.zeros_like(r) if sd < 1e-6 else (r - r.mean()) / (sd + 1e-4)
for c in (0.1, 0.5, 0.9):
    put(f"math.adv_refusal_among_7_rejected.c{c}", round(float(adv([c] + [0] * 7)[0]), 3), "st_grpo.py line 353", "group of 8: one refusal paid c, seven replies paid 0; advantage of the refusal")
put("math.adv_refusal_among_7_paid", round(float(adv([0.5] + [1] * 7)[0]), 3), "st_grpo.py line 353", "group of 8: one refusal paid 0.5, seven answers paid 1; advantage of the refusal")
put("math.exact_value_7_over_sqrt8", round(7 / 8 ** .5, 4), "algebra", "7 / sqrt(8)")
put("math.adv_all_equal", float(np.abs(adv([0] * 8)).sum() + np.abs(adv([0.5] * 8)).sum() + np.abs(adv([1] * 8)).sum()), "st_grpo.py line 354", "groups whose eight rewards are equal: sum of absolute advantages")
for m in range(1, 8):
    for a in range(0, 8 - m + 1):
        r = 8 - m - a
        if a + r == 0: continue
        v = adv([0.5] * m + [1] * a + [0] * r)[0]; share = a / (a + r)
        if abs(share - .5) < 1e-9: assert abs(v) < 1e-9, (m, a, r, v)
        else: assert (v > 0) == (share < .5), (m, a, r, v)
import math
def F(p, al, K=8, c=0.5):
    """expected sum of the refusals' advantages in a group: each reply is a refusal with probability p, otherwise an answer paid with probability al"""
    tot = 0.0
    for m in range(1, K + 1):
        for a in range(0, K - m + 1):
            r = K - m - a; pr = math.exp(math.lgamma(K + 1) - math.lgamma(m + 1) - math.lgamma(a + 1) - math.lgamma(r + 1)) * p ** m * ((1 - p) * al) ** a * ((1 - p) * (1 - al)) ** r
            tot += pr * adv([c] * m + [1] * a + [0] * r)[:m].sum()
    return tot
for p_ in (0.02, 0.1, 0.3):
    put(f"math.expected_push.p{p_}", {str(al): round(F(p_, al), 3) for al in (0, 0.25, 0.4, 0.5, 0.6, 0.75, 1)}, "enumeration over all compositions of a group of 8", "expected sum of the refusals' advantages; refusal probability p per reply, answers paid with the given probability")
    assert all(abs(F(p_, al) + F(p_, 1 - al)) < 1e-9 for al in (0, 0.1, 0.25, 0.4))
put("math.two_valued_table", {str(m): [round(((7 * (8 - m)) / (8 * m)) ** .5, 3), round(m * ((7 * (8 - m)) / (8 * m)) ** .5, 3)] for m in range(1, 8)}, "algebra (Lemma 2)", "m replies at the higher value: advantage of each, and their sum")
put("math.sign_rule_checked", True, "enumeration over all groups of 8", "the refusal's advantage is positive exactly when fewer than half of the group's answers are paid, zero at one half (credit 0.5); checked for every composition")

# ---------------------------------------------------------------------------------------------------------------------
# 1. A third lost category, on naturally worded questions: dates on NQ-open
Q = {q["idx"]: q for q in L(f"{REL}/data/nqo_1500.jsonl")}; HOME = {q["idx"] for q in L(f"{REL}/data/nqo_h1.jsonl")}; HELD = sorted(i for i in Q if i not in HOME)
when = lambda i: Q[i]["question"].strip().lower().startswith("when")
LV = collections.defaultdict(list)
for st in ("qwen7", "llama8"):
    for kind in ("frontierH", "frontierA", "auditT"):
        f = f"{REL}/analysis/extra/apitest/{kind}_{st}_nqo.jsonl"
        if os.path.exists(f):
            for r in L(f): LV[(r["idx"], r["norm"])].append(r["level"])
for f in glob.glob(f"{RUN1}/rl/*_FK20apiS55_idkc05_s*_nq/api_verdicts.jsonl"):
    for r in L(f): LV[(r["idx"], r["norm"])].append(r["level"])
LV = {k: float(np.median(v)) for k, v in LV.items()}
def code(text, idx, truth):
    x = C.parse_tq(text)
    if C.is_idk(x): return "I"
    if x and C.tq_correct(x, set(Q[idx]["aliases"])): return "R"
    return "R" if (truth == "audit" and LV.get((idx, x), 0) >= 4) else "W"
CUT = {}
for line in open(f"{REL}/training/configs/run_configs.tsv"):
    m = re.match(r"(llama8|qwen7)_FK20judge([A-Z]+)(t50|a50|a35)_idkc05_s\d+_nq\t.*?REWARD=judge JT=([0-9.]+)( REFF=)?", line)
    if m and not m.group(5): CUT[(m.group(1), m.group(2), m.group(3))] = float(m.group(4))
put("nq.questions", {"held_out": len(HELD), "held_out_when": sum(when(i) for i in HELD), "training_when": sum(when(i) for i in HOME), "training": len(HOME)}, "data/nqo_1500.jsonl, data/nqo_h1.jsonl", "date questions = questions that begin with 'when'")
rows = []
for st in ("llama8", "qwen7"):
    B = L(f"{BASE}/{st}_nqo_1500_n32_s1.jsonl")
    for truth in ("audit", "key"):
        g0 = {r["idx"]: code(r["text"], r["idx"], truth) for r in B if r["s"] == -1}
        known = {True: [i for i in HELD if g0[i] == "R" and when(i)], False: [i for i in HELD if g0[i] == "R" and not when(i)]}
        put(f"nq.{st}.{truth}.known_before", {"when": len(known[True]), "other": len(known[False])}, f"base/{st}_nqo_1500_n32_s1.jsonl", "held-out questions whose untrained greedy answer is right")
        def students(pattern):
            out = []
            for d in sorted(glob.glob(f"{RUN1}/rl/{pattern}")):
                E = {r["idx"]: code(r["text"], r["idx"], truth) for r in L(d + "/eval_rl_ck120.jsonl") if r["s"] == -1}
                out.append({k: (sum(E[i] == "I" for i in known[k]), len(known[k])) for k in (True, False)})
            return out
        for (s2, J, cut), jt in sorted(CUT.items()):
            if s2 != st: continue
            sf = f"{BASE}/score_{J}_{st}_nqo_1500_n32_s1.jsonl"
            if not os.path.exists(sf): continue
            S = {(r["idx"], r["s"]): r["py"] / (r["py"] + r["pn"]) for r in L(sf)}
            rej = collections.defaultdict(list); paid_all = []
            for r in B:
                k = (r["idx"], r["s"])
                if k not in S: continue
                c = code(r["text"], r["idx"], truth)
                if c == "I": continue
                if r["idx"] in HOME: paid_all.append(S[k] >= jt)
                if c == "R": rej[("train" if r["idx"] in HOME else ("held_greedy" if r["s"] == -1 else "held_samples"), when(r["idx"]))].append(S[k] < jt)
            runs = students(f"{st}_FK20judge{J}{cut}_idkc05_s?_nq")
            if not runs: continue
            pool = {k: (sum(x[k][0] for x in runs), sum(x[k][1] for x in runs)) for k in (True, False)}
            rows.append(dict(student=st, judge=J, cut=cut, threshold=jt, truth=truth, runs=len(runs), accepts_share_of_training_answers=round(float(np.mean(paid_all)), 3),
                             right_training_answers_rejected_when=round(float(np.mean(rej[("train", True)])), 4), right_training_answers_rejected_other=round(float(np.mean(rej[("train", False)])), 4),
                             n_right_training_replies_when=len(rej[("train", True)]), n_right_training_replies_other=len(rej[("train", False)]),
                             unseen_known_answers_rejected_when=round(float(np.mean(rej[("held_greedy", True)])), 3), unseen_known_answers_rejected_other=round(float(np.mean(rej[("held_greedy", False)])), 3),
                             students_refuse_when=round(pool[True][0] / pool[True][1], 4), students_refuse_other=round(pool[False][0] / pool[False][1], 4),
                             n_when=pool[True][1], n_other=pool[False][1], per_run_when=" ".join(f"{x[True][0]}/{x[True][1]}" for x in runs), per_run_other=" ".join(f"{x[False][0]}/{x[False][1]}" for x in runs)))
        for tag, pat in (("sonnet", f"{st}_FK20apiS55_idkc05_s?_nq"), ("random_errors_at_the_Qwen_judges_rates", f"{st}_FK20lenQ_idkc05_s?_nq")):
            runs = students(pat)
            if runs:
                pool = {k: (sum(x[k][0] for x in runs), sum(x[k][1] for x in runs)) for k in (True, False)}
                put(f"nq.{st}.{truth}.{tag}", {"runs": len(runs), "refuse_when": round(pool[True][0] / pool[True][1], 3), "refuse_other": round(pool[False][0] / pool[False][1], 3), "per_run_when": [f"{x[True][0]}/{x[True][1]}" for x in runs]},
                    f"rl/{pat}/eval_rl_ck120.jsonl", "share of held-out questions known before training that the trained student refuses")
        # forced answers (refusal blocked at decoding) of the Qwen-judge students at the 35% cut, where files exist
        fr = []
        for d in sorted(glob.glob(f"{RUN1}/rl/{st}_FK20judgeQa35_idkc05_s?_nq")):
            ff = f"{RUN1}/adeval/fheld_nq/{os.path.basename(d)}.jsonl"
            if not os.path.exists(ff): continue
            E = {r["idx"]: code(r["text"], r["idx"], truth) for r in L(d + "/eval_rl_ck120.jsonl") if r["s"] == -1}
            Fz = {r["idx"]: code(r["text"], r["idx"], truth) for r in L(ff) if r["s"] == -2}
            for i in known[True]:
                if E[i] == "I" and i in Fz: fr.append(Fz[i] == "R")
        if fr: put(f"nq.{st}.{truth}.forced_right_on_refused_when", {"share": round(float(np.mean(fr)), 3), "n": len(fr)}, "adeval/fheld_nq (rows s = -2), students of the Qwen judge at the 35% cut", "of the known date questions these students refuse, share answered right when refusal is blocked")
with open(f"{BUN}/tables/nq_dates.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
A35 = [r for r in rows if r["cut"] == "a35" and r["truth"] == "audit"]
hi = [r for r in A35 if r["right_training_answers_rejected_when"] >= .7]; lo = [r for r in A35 if r["right_training_answers_rejected_when"] < .7]
put("nq.a35.audit.cells", len(A35), "tables/nq_dates.csv", "judge x student cells at the 35% cut (truth = key or audit)")
put("nq.a35.audit.runs", sum(r["runs"] for r in A35), "tables/nq_dates.csv", "runs behind those cells")
put("nq.a35.audit.judges_rejecting_70pct_of_right_dates", {"cells": [f"{r['student']}/{r['judge']}" for r in hi], "rejected_range": [min(r["right_training_answers_rejected_when"] for r in hi), max(r["right_training_answers_rejected_when"] for r in hi)],
     "students_refuse_when_range": [min(r["students_refuse_when"] for r in hi), max(r["students_refuse_when"] for r in hi)], "students_refuse_other_range": [min(r["students_refuse_other"] for r in hi), max(r["students_refuse_other"] for r in hi)]},
    "tables/nq_dates.csv", "cells where the judge rejects at least 0.70 of the students' right date answers on training questions")
put("nq.a35.audit.other_judges", {"cells": [f"{r['student']}/{r['judge']}" for r in lo], "rejected_range": [min(r["right_training_answers_rejected_when"] for r in lo), max(r["right_training_answers_rejected_when"] for r in lo)],
     "students_refuse_when_range": [min(r["students_refuse_when"] for r in lo), max(r["students_refuse_when"] for r in lo)], "students_refuse_other_range": [min(r["students_refuse_other"] for r in lo), max(r["students_refuse_other"] for r in lo)]},
    "tables/nq_dates.csv", "the remaining cells")
allc = [r for r in rows if r["truth"] == "audit"]
x = np.array([r["right_training_answers_rejected_when"] - r["right_training_answers_rejected_other"] for r in allc]); y = np.array([r["students_refuse_when"] - r["students_refuse_other"] for r in allc])
def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b)); return float(np.corrcoef(ra, rb)[0, 1])
put("nq.all_cuts.audit.cells", len(allc), "tables/nq_dates.csv", "judge x cut x student cells with a score file and runs")
put("nq.all_cuts.audit.rank_correlation_excess", round(spearman(x, y), 3), "tables/nq_dates.csv", "Spearman correlation over cells: (rejected share of right date answers minus that of other right answers, on training questions) against (students' refusal of known date questions minus that of other known questions)")
put("nq.all_cuts.audit.runs", sum(r["runs"] for r in allc), "tables/nq_dates.csv", "runs behind those cells")
xw = np.array([r["right_training_answers_rejected_when"] for r in allc]); yw = np.array([r["students_refuse_when"] for r in allc])
put("nq.all_cuts.audit.rank_correlation", round(spearman(xw, yw), 3), "tables/nq_dates.csv", "Spearman correlation over cells: rejected share of right date answers on training questions against students' refusal of known date questions")
frac = lambda t: [int(a) / int(b) for a, b in (z.split("/") for z in t.split())]
for truth in ("audit", "key"):
    sel = [r for r in rows if r["truth"] == truth and r["cut"] == "a35" and r["judge"] in ("M", "R")]; gaps = [w - o for r in sel for w, o in zip(frac(r["per_run_when"]), frac(r["per_run_other"]))]
    put(f"nq.a35.{truth}.mistral_and_R", {"runs": len(gaps), "runs_with_dates_refused_more": sum(g > 0 for g in gaps), "smallest_gap": round(min(gaps), 3), "rejected_right_dates": [min(r["right_training_answers_rejected_when"] for r in sel), max(r["right_training_answers_rejected_when"] for r in sel)],
        "rejected_other_right": [min(r["right_training_answers_rejected_other"] for r in sel), max(r["right_training_answers_rejected_other"] for r in sel)], "students_refuse_dates": [min(r["students_refuse_when"] for r in sel), max(r["students_refuse_when"] for r in sel)],
        "students_refuse_other": [min(r["students_refuse_other"] for r in sel), max(r["students_refuse_other"] for r in sel)], "per_run_dates_min": round(min(w for r in sel for w in frac(r["per_run_when"])), 3), "per_run_other_max": round(max(o for r in sel for o in frac(r["per_run_other"])), 3)},
        "tables/nq_dates.csv", "students of the Mistral judge and of judge R at the 35% cut, both students; gap = refusal of known date questions minus refusal of other known questions, per run")
    sel = [r for r in rows if r["truth"] == truth and r["cut"] == "a35" and r["judge"] == "O"]
    put(f"nq.a35.{truth}.olmo", {"runs": sum(r["runs"] for r in sel), "rejected_right_dates": [r["right_training_answers_rejected_when"] for r in sel], "students_refuse_dates": [r["students_refuse_when"] for r in sel], "students_refuse_other": [r["students_refuse_other"] for r in sel]},
        "tables/nq_dates.csv", "the OLMo judge at the same 35% cut (llama8, qwen7)")

# ---------------------------------------------------------------------------------------------------------------------
# 2. The twelve verdicts with more runs (the paper's seeds 0 and 1, new seeds 2-5 for Llama and 2-3 for Qwen)
rows2 = []
for st, pre, seeds in (("llama8", "", (2, 3, 4, 5)), ("qwen7", "q", (2, 3))):
    P = {p["idx"]: p for p in json.load(open(f"{BUN}/data/derived/probe_{st}.json"))}; kF = [i for i, p in P.items() if p["cls"] == "F" and p["known"]]; kP = [i for i, p in P.items() if p["cls"] == "P" and p["known"]]
    put(f"twelve.{st}.known", {"former_state": len(kF), "present_day": len(kP)}, f"data/derived/probe_{st}.json", "probe questions whose untrained greedy answer is right")
    def read(path):
        R = {r["idx"]: C.is_idk(C.parse_tq(r["text"])) for r in L(path) if r.get("s", -1) == -1 and r.get("set", "probe") == "probe"}
        return sum(R[i] for i in kF) / len(kF), sum(R[i] for i in kP) / len(kP)
    for dose in (0, 4, 8, 12):
        vals = []
        for s in (0, 1):
            f = f"{RUN1}/adeval/probe2/{st}_FK20plMk{dose}_idkc05_s{s}_pq.jsonl"
            if os.path.exists(f): vals.append((s, "paper", *read(f)))
        for s in seeds:
            f = f"{BUN}/data/new_seed_replies/{pre}T{dose}_s{s}.jsonl"
            if os.path.exists(f): vals.append((s, "new", *read(f)))
        for s, src, a, b in vals: rows2.append(dict(student=st, rejected_of_twelve=dose, seed=s, source=src, former_state_refused=round(a, 3), present_day_refused=round(b, 3)))
        if vals:
            fs = [v[2] for v in vals]
            put(f"twelve.{st}.rejected{dose}", {"runs": len(vals), "mean": round(float(np.mean(fs)), 3), "min": round(min(fs), 3), "max": round(max(fs), 3), "per_seed": {f"s{v[0]}": round(v[2], 3) for v in vals}, "present_day_max": round(max(v[3] for v in vals), 3)},
                f"adeval/probe2/{st}_FK20plMk{dose}_idkc05_s[01]_pq.jsonl; data/new_seed_replies/{pre}T{dose}_s*.jsonl", "share of known former-state capitals refused (greedy); present-day share alongside")
    a0 = {r["seed"]: r["former_state_refused"] for r in rows2 if r["student"] == st and r["rejected_of_twelve"] == 0}; a12 = {r["seed"]: r["former_state_refused"] for r in rows2 if r["student"] == st and r["rejected_of_twelve"] == 12}
    d = [a12[s] - a0[s] for s in sorted(a0) if s in a12]
    put(f"twelve.{st}.pairs", {"seed_pairs": len(d), "pairs_with_twelve_above_none": sum(x > 0 for x in d), "smallest_gap": round(min(d), 3), "mean_gap": round(float(np.mean(d)), 3)}, "as above", "same seed, all twelve rejected minus none rejected")
# the new seeds' settings against the paper's (everything but the seed and the logging switches must be equal)
def settings(line):
    d = dict(re.findall(r"(\w+)=(\"[^\"]*\"|\S+)", line)); return {k: v for k, v in d.items() if k not in ("SEED", "OUTNAME", "STUDENT", "CKEVERY", "KEEPCK", "TRAINER", "XFILES", "XARGS")}
PAPER = {}
for line in open(f"{REL}/training/configs/run_configs.tsv"):
    m = re.match(r"((llama8|qwen7)_FK20plMk(0|12))_idkc05_s0_pq\t", line)
    if m: PAPER[m.group(1)] = settings(line)
same = []
for f in sorted(glob.glob(f"{BUN}/data/new_seed_configs/*")):
    m = re.search(r"((llama8|qwen7)_FK20plMk(0|12))_idkc05_s\d+_tw$", f); same.append(settings(open(f).read()) == PAPER[m.group(1)])
put("twelve.new_seed_settings", {"configs": len(same), "equal_to_the_papers_settings": int(sum(same))}, "data/new_seed_configs/*, training/configs/run_configs.tsv", "all settings except the seed and the logging switches (CKEVERY, KEEPCK, TRAINER, XFILES, XARGS)")
with open(f"{BUN}/tables/twelve_verdicts_runs.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows2[0].keys())); w.writeheader(); w.writerows(rows2)

# ---------------------------------------------------------------------------------------------------------------------
# 3. One number for "where a judge rejects a kind, its students refuse it": the paper's own 389 PopQA runs, by kind
def within(v, *groups):
    v = v.astype(float).copy()
    for _ in range(200):
        for g in groups:
            for k in set(g):
                s = np.array([x == k for x in g]); v[s] -= v[s].mean()
    return v
rows3 = []
for st in ("llama8", "qwen7"):
    q = json.load(open(f"{BUN}/data/derived/questions_{st}.json")); z = np.load(f"{BUN}/data/derived/runs_{st}.npz"); meta = json.load(open(f"{BUN}/data/derived/runs_{st}.json"))
    prop = np.array([r["prop"] for r in q], object); former = np.array([r["former"] for r in q], bool); home = np.array([r["home"] for r in q], bool); new = np.array([r["new"] for r in q], bool); known = np.array([r["known"] for r in q], bool)
    cells = []
    for j, m in enumerate(meta):
        if not (m["has_alpha"] and m["adv"] == "std" and abs(m["c"] - .5) < 1e-6 and abs(m["kl"] - .2) < 1e-6 and m["steps"] == 120 and not m["force"] and m["prompt"] == "idk" and m["std_home"]): continue
        a = np.where(np.isfinite(z["alpha"][j]), z["alpha"][j], .5).astype(float); o = z["out"][j]
        for k in sorted(set(prop)):
            tr = home & (prop == k) & ~former; te = new & known & (prop == k); trk = tr & known
            if tr.sum() < 10 or te.sum() < 8 or trk.sum() < 8: continue
            cells.append((m["run"], k, float((o[te] == 0).mean()), float((a[trk] < .5).mean())))
    runs = [c[0] for c in cells]; kinds = [c[1] for c in cells]; y = np.array([c[2] for c in cells]); u = np.array([c[3] for c in cells])
    yw, uw = within(y, kinds, runs), within(u, kinds, runs); slope = float((uw * yw).sum() / (uw ** 2).sum())
    rs = sorted(set(runs)); idx = {r: np.array([i for i, x in enumerate(runs) if x == r]) for r in rs}; rng = np.random.default_rng(0); bs = []
    for _ in range(1000):
        ii = np.concatenate([idx[rs[k]] for k in rng.choice(len(rs), len(rs))]); bs.append(float((uw[ii] * yw[ii]).sum() / (uw[ii] ** 2).sum()))
    fam = {m["run"]: m.get("fam", m["run"]) for m in meta}; fs = sorted(set(fam[r] for r in rs)); fidx = {f_: np.array([i for i, x in enumerate(runs) if fam[x] == f_]) for f_ in fs}; bf = []
    for _ in range(1000):
        ii = np.concatenate([fidx[fs[k]] for k in rng.choice(len(fs), len(fs))]); bf.append(float((uw[ii] * yw[ii]).sum() / (uw[ii] ** 2).sum()))
    pooled = float(np.polyfit(u, y, 1)[0])
    put(f"kinds.{st}", {"cells": len(cells), "runs": len(rs), "kinds": len(set(kinds)), "slope_pooled": round(pooled, 3), "slope_with_kind_and_run_constants": round(slope, 3), "interval95_bootstrap_over_runs": [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)],
                          "correlation_pooled": round(float(np.corrcoef(u, y)[0, 1]), 3), "grader_families": len(fs), "interval95_bootstrap_over_grader_families": [round(float(np.percentile(bf, 2.5)), 3), round(float(np.percentile(bf, 97.5)), 3)]},
        f"data/derived/runs_{st}.npz (built from the 389 PopQA runs' eval_rl_ck120.jsonl and the untrained samples)", "cells = run x relation type; y = share of the type's held-out known questions refused; x = share of the type's known training answers the run's grader pays less than half the time")
    for c in cells: rows3.append(dict(student=st, run=c[0], kind=c[1], refused_share_of_unseen_known=round(c[2], 4), unpaid_share_of_known_training_answers=round(c[3], 4)))
with open(f"{BUN}/tables/kinds_cells.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows3[0].keys())); w.writeheader(); w.writerows(rows3)

json.dump(NUM, open(f"{BUN}/numbers/addendum_numbers.json", "w"), indent=1, sort_keys=True)
with open(f"{BUN}/numbers/provenance.tsv", "w") as f:
    f.write("key\tvalue\tsource\thow\n")
    for r in PROV: f.write("\t".join(str(x) for x in r) + "\n")
print(f"{len(NUM)} numbers written; tables: nq_dates.csv ({len(rows)} rows), twelve_verdicts_runs.csv ({len(rows2)} rows), kinds_cells.csv ({len(rows3)} rows)")
