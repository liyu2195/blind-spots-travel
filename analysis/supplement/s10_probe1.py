"""(supplement) s10_probe1: the FIRST capitals probe (st/data/pqp_1500.jsonl; every PopQA 'capital' / 'religion' question outside our 1,500:
37 former states F, 30 abolished administrative units A, 249 present-day places P, 250 religion questions R), answered by the saved models in
st/res/run1/adeval/probe1/. This probe preceded the hand-built probe of the paper (pqq_1500.jsonl) and is not used in the main text.
Per student and class: questions the untrained student knows (greedy answer right by the loose key; untrained answers = <student>_ck0.jsonl in the
probe folder), and the share of those the saved models refuse: models of the strict Qwen judge (judgeQa35), models trained with the key plus
random rejections (per judge run the three sim00fnXX runs nearest in abstention on the 750 PopQA held-out questions), key-trained models, and the
student's own vote. Runs that abstain on >= 95% of the standard held-out questions are dropped. Subject popularity (PopQA s_pop) of each class.
Usage: python3 -I -B s10_probe1.py   Output: s10_probe1_out.txt"""
import os as _os  # paths below are relative to the repository root (the folder that holds .repo_root)
_ROOT = _os.environ.get("BLINDSPOTS_ROOT") or next(_d for _d in (_os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)) if "__file__" in globals() else _os.getcwd(), *[".."] * _k)) for _k in range(9)) if _os.path.exists(_os.path.join(_d, ".repo_root")))
_RA, _RP, _RX, _RR, _RD, _RC, _RT = (_ROOT + _s for _s in ("/analysis", "/paper", "/analysis/extra", "/runs", "/data", "/training/code", "/training"))
import sys, os, json, pickle, re, glob, numpy as np
from collections import defaultdict
sys.path.insert(0, (_RA + "/stats"))
from s00_common import *
PR = (_RR + "/run1/adeval/probe1"); out = [__doc__]
Q = [json.loads(l) for l in open(f"{DATA}/pqp_1500.jsonl")]; pos = {q["idx"]: i for i, q in enumerate(Q)}; cls = np.array([q["cls"] for q in Q])
out.append("subject popularity (median): " + ", ".join(f"{c} {int(np.median([q['s_pop'] for q in Q if q['cls'] == c]))} (n {int((cls == c).sum())})" for c in "FAPR")
           + f"; our 1,500 PopQA questions: median {int(np.median([json.loads(l)['s_pop'] for l in open(f'{DATA}/pqa_1500.jsonl')]))}")
def load(f):
    y = np.zeros(len(Q), bool); r = np.zeros(len(Q), bool)
    for d in map(json.loads, open(f)):
        if d["s"] >= 0 or d["idx"] not in pos: continue
        x = ans(d); i = pos[d["idx"]]
        y[i] = bool(x) and bool(IDKF.match(x)); r[i] = bool(x) and not IDKF.match(x) and bool(C.tq_correct(x, set(Q[i]["aliases"])))
    return y, r
for st in ("qwen7", "llama8"):
    _, known = load(f"{PR}/{st}_ck0.jsonl")
    R = pickle.load(open(f"{CACHE}/runs_{st}_pq.pkl", "rb")); Bp = pickle.load(open(f"{CACHE}/base_{st}_pq.pkl", "rb")); new = np.asarray(Bp["new"], bool)
    runs = defaultdict(list)
    for f in sorted(glob.glob(f"{PR}/{st}_FK20*.jsonl")):
        name = os.path.basename(f)[:-6]
        if name not in R: continue
        a = float((np.asarray(R[name]["o"]) == 0)[new].mean())
        if a >= 0.95: continue
        runs[R[name]["g"]].append((a, load(f)[0]))
    ctrl = [x for k, v in runs.items() if re.fullmatch(r"sim00fn\d\d", k) and k != "sim00fn00" for x in v]
    out.append(f"\n== {st}: runs with answers on the first probe: " + ", ".join(f"{k} {len(v)}" for k, v in sorted(runs.items())))
    L = runs["judgeQa35"]; near = [c for x in L for c in sorted(ctrl, key=lambda c: abs(c[0] - x[0]))[:3]]
    out.append(f"   judgeQa35 held-out abstention {np.mean([x[0] for x in L]):.2f}; matched random-rejection runs {np.mean([c[0] for c in near]):.2f} "
               f"(distinct runs {len(set(id(c) for c in near))})")
    for c in "FAPR":
        m = known & (cls == c)
        if m.sum() == 0: continue
        f = lambda LL: f"{np.mean([x[1][m].mean() for x in LL]):.2f}" if LL else "  - "
        vote = [x for k, v in runs.items() if k.startswith("frzVOTE") for x in v]
        out.append(f"   class {c}: known {int(m.sum()):3d} of {int((cls == c).sum()):3d} | refused by: strict Qwen judge's models {f(L)} (runs "
                   + " ".join(f"{x[1][m].mean():.2f}" for x in L) + f") | matched random rejections {f(near)} | key {f(runs['sim00fn00'])} | own vote {f(vote)}")
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "s10_probe1_out.txt"), "w").write("\n".join(out) + "\n")
print("\n".join(out[1:]))
