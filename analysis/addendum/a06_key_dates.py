"""(addendum) a06_key_dates: does the answer key itself reject right date answers on NQ-open more than other right answers?
Right = loose key or pooled Sonnet audit level >= 4. Counted over the untrained student's greedy answer and 32 samples of the training questions (refusals left out), as for the judges;
rejected = the reward key (st_common.tq_strict) does not pay the answer. Date question = begins with "when".
Usage: python3 -I -B a06_key_dates.py   Output: a06_key_dates.json, a06_key_dates_out.txt"""
import os as _os  # paths below are relative to the repository root (the folder that holds .repo_root)
_ROOT = _os.environ.get("BLINDSPOTS_ROOT") or next(_d for _d in (_os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)) if "__file__" in globals() else _os.getcwd(), *[".."] * _k)) for _k in range(9)) if _os.path.exists(_os.path.join(_d, ".repo_root")))
_RA, _RP, _RX, _RR, _RD, _RC, _RT = (_ROOT + _s for _s in ("/analysis", "/paper", "/analysis/extra", "/runs", "/data", "/training/code", "/training"))
import sys, os, json, glob, collections, statistics
REL = _RT; RUN1 = REL + "/res/run1"; AUD = (_RX + "/apitest")
sys.path.insert(0, REL + "/code"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import st_common as C, acommon
J = lambda f: [json.loads(l) for l in open(f)]
Q = {q["idx"]: q for q in J(f"{REL}/data/nqo_1500.jsonl")}; TR = {q["idx"] for q in J(f"{REL}/data/nqo_h1.jsonl")}
when = lambda i: Q[i]["question"].strip().lower().startswith("when"); RES = {}; out = [__doc__]
for st in ("llama8", "qwen7"):
    med = acommon.levels("nqo"); n = collections.Counter(); rej = collections.Counter()
    for r in J(f"{RUN1}/base/{st}_nqo_1500_n32_s1.jsonl"):
        if r["idx"] not in TR: continue          # greedy answer and 32 samples, as in the judges' rows of the table
        x = C.parse_tq(r["text"])
        if not x or C.is_idk(x): continue
        al = set(Q[r["idx"]]["aliases"]); a = med.get((r["idx"], x))
        if C.tq_correct(x, al) or (a is not None and a >= 4):
            d = when(r["idx"]); n[d] += 1; rej[d] += not C.tq_strict(x, al)
    RES[st] = dict(dates=rej[True] / n[True], other=rej[False] / n[False], n_dates=n[True], n_other=n[False])
    out.append(f"{st}: the reward key rejects {rej[True] / n[True]:.3f} of the right sampled answers to date questions (n {n[True]}) and {rej[False] / n[False]:.3f} of the others (n {n[False]})")
H = os.path.dirname(os.path.abspath(__file__))
json.dump(RES, open(f"{H}/a06_key_dates.json", "w"), indent=1); open(f"{H}/a06_key_dates_out.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out[1:]))
