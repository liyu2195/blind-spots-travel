"""(addendum) a02_dates_forced: are the date questions that judge-trained students refuse on NQ-open withheld or forgotten?
Date question = held-out NQ-open question that begins with "when". Known = the untrained student's greedy answer is right (loose key, or pooled Sonnet
audit level >= 4; with truth = key: loose key only). The audit includes the forced answers to date questions
that no earlier audit covered (a07_audit_forced.py), so every forced answer to a date question is either right by the key or audited. For every run with a forced-decoding file (run1/adeval/fheld_nq/<run>.jsonl, rows s = -2: the answer
with "I don't know" blocked; st_gen_forced.py), among the known date questions that the trained student refuses: the share whose forced answer is right,
and the share whose forced answer is the answer the untrained student gave (normalised strings). The same for the other known questions.
Runs that answer "I don't know" to at least 95% of held-out questions are set aside, as everywhere in the paper.
Usage: python3 -I -B a02_dates_forced.py   Output: a02_dates_forced.json, a02_dates_forced_out.txt"""
import os as _os  # paths below are relative to the repository root (the folder that holds .repo_root)
_ROOT = _os.environ.get("BLINDSPOTS_ROOT") or next(_d for _d in (_os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)) if "__file__" in globals() else _os.getcwd(), *[".."] * _k)) for _k in range(9)) if _os.path.exists(_os.path.join(_d, ".repo_root")))
_RA, _RP, _RX, _RR, _RD, _RC, _RT = (_ROOT + _s for _s in ("/analysis", "/paper", "/analysis/extra", "/runs", "/data", "/training/code", "/training"))
import sys, os, re, json, glob, collections, statistics
REL = _RT; RUN1 = (_RR + "/run1"); AUD = (_RX + "/apitest")
sys.path.insert(0, REL + "/code"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import st_common as C, acommon
J = lambda f: [json.loads(l) for l in open(f)]
Q = {q["idx"]: q for q in J(f"{REL}/data/nqo_1500.jsonl")}; HOME = {q["idx"] for q in J(f"{REL}/data/nqo_h1.jsonl")}; HELD = sorted(i for i in Q if i not in HOME)
when = lambda i: Q[i]["question"].strip().lower().startswith("when")
out = [__doc__]; RES = {}; SETASIDE = {}
for st in ("llama8", "qwen7"):
    LV = acommon.levels("nqo", forced=True)      # pooled over both students, as everywhere in the paper; with the audit of forced answers
    def code(text, idx, truth):
        x = C.parse_tq(text)
        if C.is_idk(x): return "I"
        if x and C.tq_correct(x, set(Q[idx]["aliases"])): return "R"
        return "R" if (truth == "audit" and LV.get((idx, x), 0) >= 4) else "W"
    B = {r["idx"]: r["text"] for r in J(f"{RUN1}/base/{st}_nqo_1500_n32_s1.jsonl") if r["s"] == -1}
    for truth in ("audit", "key"):
        known = {True: [i for i in HELD if when(i) and code(B[i], i, truth) == "R"], False: [i for i in HELD if not when(i) and code(B[i], i, truth) == "R"]}
        cells = collections.defaultdict(list)
        for f in sorted(glob.glob(f"{RUN1}/adeval/fheld_nq/{st}_FK20*_idkc05_s*_nq.jsonl")):
            run = os.path.basename(f)[:-6]; g = re.match(rf"^{st}_FK20(.+)_idkc05_s(\d+)_nq$", run).group(1); ef = f"{RUN1}/rl/{run}/eval_rl_ck120.jsonl"
            if not os.path.exists(ef): continue
            E = {r["idx"]: r["text"] for r in J(ef) if r["s"] == -1}; rows = J(f)
            if sum(C.is_idk(C.parse_tq(E[i])) for i in HELD) / len(HELD) >= 0.95: SETASIDE[f"{st}|{g}"] = SETASIDE.get(f"{st}|{g}", 0) + (truth == "audit"); continue      # the paper's rule: a run that refuses at least 95% of held-out questions is set aside
            G = {r["idx"]: r["text"] for r in rows if r["s"] == -1}; F = {r["idx"]: r["text"] for r in rows if r["s"] == -2}
            rec = {}
            for d in (True, False):
                ref = [i for i in known[d] if code(E[i], i, truth) == "I"]            # refused in the run's own evaluation
                have = [i for i in ref if i in F]
                rec[d] = dict(known=len(known[d]), refused=len(ref), forced=len(have), right=sum(code(F[i], i, truth) == "R" for i in have), unaudited=sum(code(F[i], i, "key") == "W" and (i, C.parse_tq(F[i])) not in LV for i in have),
                              same=sum(C.parse_tq(F[i]) == C.parse_tq(B[i]) for i in have), still_idk=sum(code(F[i], i, truth) == "I" for i in have),
                              greedy_agrees=sum(code(G.get(i, ""), i, truth) == "I" for i in ref),
                              diff_right=sum(C.parse_tq(F[i]) != C.parse_tq(B[i]) and code(F[i], i, truth) == "R" for i in have), len_before=[len(B[i].strip()) for i in have], len_forced=[len(F[i].strip()) for i in have])
            cells[g].append((run, rec))
        for g, L in sorted(cells.items()):
            p = {}
            for d in (True, False):
                n = sum(r[d]["forced"] for _, r in L); ref = sum(r[d]["refused"] for _, r in L)
                p[d] = dict(runs=len(L), known=L[0][1][d]["known"], refused=ref, forced=n, right=sum(r[d]["right"] for _, r in L), same=sum(r[d]["same"] for _, r in L),
                            still_idk=sum(r[d]["still_idk"] for _, r in L), unaudited=sum(r[d]["unaudited"] for _, r in L), share_right=(sum(r[d]["right"] for _, r in L) / n) if n else None, share_same=(sum(r[d]["same"] for _, r in L) / n) if n else None,
                            per_run=[f"{r[d]['right']}/{r[d]['forced']}" for _, r in L])
            RES[f"{st}|{truth}|{g}"] = dict(dates=p[True], other=p[False])
            fmt = lambda x: "  -  " if x is None else f"{x:.3f}"
            out.append(f"{st:7s} {truth:5s} {g:11s} runs {len(L)} | dates: refused {p[True]['refused']:4d} forced {p[True]['forced']:4d} right {fmt(p[True]['share_right'])} same as before {fmt(p[True]['share_same'])} unaudited {p[True]['unaudited']} ({' '.join(p[True]['per_run'])}) | other: refused {p[False]['refused']:5d} right {fmt(p[False]['share_right'])} same {fmt(p[False]['share_same'])}")
        # the two judges that reject most right dates, pooled
        L = cells.get("judgeMa35", []) + cells.get("judgeRa35", [])
        if L:
            n = sum(r[True]["forced"] for _, r in L); lb = [x for _, r in L for x in r[True]["len_before"]]; lf = [x for _, r in L for x in r[True]["len_forced"]]
            RES[f"{st}|{truth}|judgeMa35+judgeRa35"] = dict(runs=len(L), refused=sum(r[True]["refused"] for _, r in L), forced=n, right=sum(r[True]["right"] for _, r in L), same=sum(r[True]["same"] for _, r in L),
                 different=n - sum(r[True]["same"] for _, r in L), different_right=sum(r[True]["diff_right"] for _, r in L), median_length_before=statistics.median(lb), median_length_forced=statistics.median(lf))
            x = RES[f"{st}|{truth}|judgeMa35+judgeRa35"]
            out.append(f"{st:7s} {truth:5s} Mistral and Granite judges pooled: refused {x['refused']} forced {x['forced']} right {x['right']} ({x['right'] / x['forced']:.3f}) same as before {x['same']} ({x['same'] / x['forced']:.3f}); different {x['different']}, of which right {x['different_right']}; median length before {x['median_length_before']} forced {x['median_length_forced']}")
H = os.path.dirname(os.path.abspath(__file__))
RES["set_aside"] = SETASIDE
json.dump(RES, open(f"{H}/a02_dates_forced.json", "w"), indent=1); open(f"{H}/a02_dates_forced_out.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out[1:]))
