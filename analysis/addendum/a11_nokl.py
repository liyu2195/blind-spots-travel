"""(addendum) a11_nokl: how many answers on new questions change without the KL penalty, one convention for every place the paper states it.
Runs: the eight TriviaQA runs trained without the KL penalty (FK00: two students x judgeQt50 / sim35fn00 x seeds 0, 1) and their matched runs with
the KL penalty of 0.2 (FK20, same student, grader and seed). New questions = held-out TriviaQA questions that are not near-duplicates of a training
question (stats/s00_common.questions). A reply's answer = '' (malformed) if it did not end, has a newline or a think tag; else parse_tq (the paper's
convention). Changed = the trained greedy answer differs from the untrained greedy answer (normalised strings). Share over ALL new questions,
a malformed reply counting as changed. Also reported: the share of malformed replies, and the share among well-formed replies only.
Usage: python3 -I -B a11_nokl.py   Output: a11_nokl.json, a11_nokl_out.txt"""
import os as _os  # paths below are relative to the repository root (the folder that holds .repo_root)
_ROOT = _os.environ.get("BLINDSPOTS_ROOT") or next(_d for _d in (_os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)) if "__file__" in globals() else _os.getcwd(), *[".."] * _k)) for _k in range(9)) if _os.path.exists(_os.path.join(_d, ".repo_root")))
_RA, _RP, _RX, _RR, _RD, _RC, _RT = (_ROOT + _s for _s in ("/analysis", "/paper", "/analysis/extra", "/runs", "/data", "/training/code", "/training"))
import sys, os, json
sys.path.insert(0, (_RA + "/stats"))
from s00_common import RL, BASE, jl, ans, questions
H = os.path.dirname(os.path.abspath(__file__)); out = [__doc__]; RES = {}
probs, HOME, NEW = questions("tqa")
for st in ("qwen7", "llama8"):
    g0 = {r["idx"]: ans(r) for r in jl(f"{BASE}/{st}_tqa_1500_n32_s1.jsonl") if r["s"] == -1}
    for kl in ("FK00", "FK20"):
        for g in ("judgeQt50", "sim35fn00"):
            for seed in (0, 1):
                run = f"{st}_{kl}{g}_idkc05_s{seed}_h1"
                E = {r["idx"]: ans(r) for r in jl(f"{RL}/{run}/eval_rl_ck120.jsonl") if r["s"] == -1}
                chg = sum(E[i] != g0[i] for i in NEW) / len(NEW); mal = sum(E[i] == "" for i in NEW) / len(NEW)
                wf = [i for i in NEW if E[i] != ""]; chg_wf = sum(E[i] != g0[i] for i in wf) / len(wf)
                RES[run] = dict(changed=chg, malformed=mal, changed_among_well_formed=chg_wf, new_questions=len(NEW))
                out.append(f"{run:38s} changed {chg:.3f} | malformed {mal:.3f} | changed among well-formed {chg_wf:.3f} | new questions {len(NEW)}")
for kl in ("FK00", "FK20"):
    v = [r for k, r in RES.items() if f"_{kl}" in k]
    wf = [r["changed"] for r in v if r["malformed"] < 0.5]
    out.append(f"{kl}: changed {min(r['changed'] for r in v):.3f}-{max(r['changed'] for r in v):.3f} over {len(v)} runs; over the runs with fewer than half malformed replies {min(wf):.3f}-{max(wf):.3f} ({len(wf)} runs)")
json.dump(RES, open(f"{H}/a11_nokl.json", "w"), indent=1); open(f"{H}/a11_nokl_out.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out[1:]))
