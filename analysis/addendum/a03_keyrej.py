"""(addendum) a03_keyrej: how many of the students' right answers does the answer key reject?
Right = loose key or pooled Sonnet audit level >= 4 (the paper's truth). Two keys: the evaluation key (st_common.tq_correct, "loose") and the key that
sets the reward in training (st_common.tq_strict). Three sets of answers of the untrained student: the 32 samples of the training questions (what the
reward meets in training), the greedy answers to the training questions, the greedy answers to the held-out questions.
Usage: python3 -I -B a03_keyrej.py   Output: a03_keyrej.json, a03_keyrej_out.txt"""
import os as _os  # paths below are relative to the repository root (the folder that holds .repo_root)
_ROOT = _os.environ.get("BLINDSPOTS_ROOT") or next(_d for _d in (_os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)) if "__file__" in globals() else _os.getcwd(), *[".."] * _k)) for _k in range(9)) if _os.path.exists(_os.path.join(_d, ".repo_root")))
_RA, _RP, _RX, _RR, _RD, _RC, _RT = (_ROOT + _s for _s in ("/analysis", "/paper", "/analysis/extra", "/runs", "/data", "/training/code", "/training"))
import sys, os, json, glob, collections, statistics
REL = _RT; RUN1 = (_RR + "/run1"); AUD = (_RX + "/apitest")
sys.path.insert(0, REL + "/code"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import st_common as C, acommon
J = lambda f: [json.loads(l) for l in open(f)]
out = [__doc__]; RES = {}
for dsn, ds in (("nqo", "nq"), ("pqa", "pq"), ("tqa", "h1")):
    Q = {q["idx"]: q for q in J(f"{REL}/data/{dsn}_1500.jsonl")}; TR = {q["idx"] for q in J(f"{REL}/data/{dsn}_h1.jsonl")}
    for st in ("llama8", "qwen7"):
        med = acommon.levels(dsn)
        B = J(f"{RUN1}/base/{st}_{dsn}_1500_n32_s1.jsonl")
        for part, sel in (("training samples", lambda r: r["idx"] in TR and r["s"] >= 0), ("training greedy", lambda r: r["idx"] in TR and r["s"] == -1), ("held-out greedy", lambda r: r["idx"] not in TR and r["s"] == -1)):
            n = right = lo = stc = cov = paid = 0
            for r in B:
                if not sel(r): continue
                x = C.parse_tq(r["text"])
                if not x or C.is_idk(x): continue
                al = set(Q[r["idx"]]["aliases"]); l = bool(C.tq_correct(x, al)); s = bool(C.tq_strict(x, al)); a = med.get((r["idx"], x)); n += 1; cov += a is not None; paid += s
                if l or (a is not None and a >= 4): right += 1; lo += l; stc += s
            RES[f"{dsn}|{st}|{part}"] = dict(answers=n, right=right, eval_key_rejects=1 - lo / right, reward_key_rejects=1 - stc / right, audited=cov / n, reward_key_pays_of_all_answers=paid / n)
            out.append(f"{dsn} {st:7s} {part:17s}: answers {n:6d} right {right:6d} | evaluation key rejects {1 - lo / right:.3f} | reward key rejects {1 - stc / right:.3f} | reward key pays {paid / n:.3f} of all answers | audited {cov / n:.3f}")
        # per training question: the share of the sampled answers (refusals left out) that the reward key pays; below one half a sampled refusal is reinforced
        per = collections.defaultdict(lambda: [0, 0, 0])      # paid by the reward key, sampled answers, right answers (key or audit)
        for r in B:
            if r["idx"] in TR and r["s"] >= 0:
                x = C.parse_tq(r["text"])
                if not x or C.is_idk(x): continue
                al = set(Q[r["idx"]]["aliases"]); a_ = med.get((r["idx"], x))
                per[r["idx"]][0] += bool(C.tq_strict(x, al)); per[r["idx"]][1] += 1; per[r["idx"]][2] += bool(C.tq_correct(x, al) or (a_ is not None and a_ >= 4))
        sh = [a / n for a, n, t in per.values() if n]; tr_ = [t / n for a, n, t in per.values() if n]
        RES[f"{dsn}|{st}|questions"] = dict(questions=len(sh), share_below_half=sum(v < .5 for v in sh) / len(sh), share_never_paid=sum(v == 0 for v in sh) / len(sh), share_below_half_if_every_right_answer_were_paid=sum(v < .5 for v in tr_) / len(tr_), training_questions=len(TR))
        out.append(f"{dsn} {st:7s} training questions with a sampled answer {len(sh)} of {len(TR)}: the reward key pays fewer than half of the sampled answers on {sum(v < .5 for v in sh) / len(sh):.3f} (if every right answer were paid: {sum(v < .5 for v in tr_) / len(tr_):.3f}), none on {sum(v == 0 for v in sh) / len(sh):.3f}")
H = os.path.dirname(os.path.abspath(__file__))
json.dump(RES, open(f"{H}/a03_keyrej.json", "w"), indent=1); open(f"{H}/a03_keyrej_out.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out[1:]))
