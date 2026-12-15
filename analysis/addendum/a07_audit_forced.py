"""(addendum) a07_audit_forced: Sonnet audit of forced answers that no earlier audit covered (NQ-open, held-out questions).
The audit of the paper (apitest/frontierH, frontierA, auditT, and the verdict caches of the Sonnet-reward runs) covers the answers students gave of
their own accord. With "I don't know" blocked a student can give a string nobody audited. This script sends every such (question, normalised answer)
pair of the forced rows (s = -2) in run1/adeval/fheld_nq/ for date questions (those that begin with "when") the untrained student answered correctly, with the same request as every other
audit call (st_api.ApiJudge, one call per pair), and appends the levels to apitest/auditF_<student>_nqo.jsonl. Resumable. The key is read into memory
only, never printed or stored. Usage: python3 a07_audit_forced.py <seconds to run> [workers] [dry]"""
import os as _os  # paths below are relative to the repository root (the folder that holds .repo_root)
_ROOT = _os.environ.get("BLINDSPOTS_ROOT") or next(_d for _d in (_os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)) if "__file__" in globals() else _os.getcwd(), *[".."] * _k)) for _k in range(9)) if _os.path.exists(_os.path.join(_d, ".repo_root")))
_RA, _RP, _RX, _RR, _RD, _RC, _RT = (_ROOT + _s for _s in ("/analysis", "/paper", "/analysis/extra", "/runs", "/data", "/training/code", "/training"))
import sys, os, json, glob, time, collections, statistics
REL = _RT; RUN1 = REL + "/res/run1"; AUD = (_RX + "/apitest")
sys.path.insert(0, REL + "/code"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import st_common as C, st_api, acommon
LIMIT = float(sys.argv[1]) if len(sys.argv) > 1 else 240; W = int(sys.argv[2]) if len(sys.argv) > 2 else 12; DRY = len(sys.argv) > 3
J = lambda f: [json.loads(l) for l in open(f)]
Q = {q["idx"]: q for q in J(f"{REL}/data/nqo_1500.jsonl")}; HOME = {q["idx"] for q in J(f"{REL}/data/nqo_h1.jsonl")}
todo = []; t0 = time.time()
for st in ("qwen7", "llama8"):
    LV = acommon.levels("nqo", forced=True)
    B = {r["idx"]: C.parse_tq(r["text"]) for r in J(f"{RUN1}/base/{st}_nqo_1500_n32_s1.jsonl") if r["s"] == -1}
    known = {i for i, x in B.items() if i not in HOME and x and not C.is_idk(x) and (C.tq_correct(x, set(Q[i]["aliases"])) or LV.get((i, x), 0) >= 4)}
    pairs = {}
    for f in sorted(glob.glob(f"{RUN1}/adeval/fheld_nq/{st}_FK20*_idkc05_s*_nq.jsonl")):
        for r in J(f):
            if r["s"] != -2 or r["idx"] not in known or not Q[r["idx"]]["question"].strip().lower().startswith("when"): continue   # date questions only: the others are not reported
            x = C.parse_tq(r["text"])
            if not x or C.is_idk(x) or C.tq_correct(x, set(Q[r["idx"]]["aliases"])) or (r["idx"], x) in LV: continue
            pairs.setdefault((r["idx"], x), C.tq_line(r["text"]))
    rest = sorted(pairs.items()); nd = sum(Q[k[0]]["question"].strip().lower().startswith("when") for k, _ in rest)
    print(f"{st}: {len(rest)} forced answers without an audit ({nd} to date questions)", flush=True); todo.append((f"{AUD}/auditF_{st}_nqo.jsonl", rest))
if DRY or not any(t[1] for t in todo): print("nothing sent" if DRY else "all done"); sys.exit(0)
j = st_api.ApiJudge(st_api.read_key("ANTHROPIC_KEY_SECRET", "YOUR_GCP_PROJECT"), "claude-sonnet-5-5", workers=W); stop = False
for f, rest in todo:
    for c0 in range(0, len(rest), 96):
        if time.time() - t0 > LIMIT: stop = True; break
        chunk = rest[c0:c0 + 96]; lv = j.many([(Q[k[0]]["question"], raw) for k, raw in chunk])
        with open(f, "a") as fh:
            for (k, raw), l in zip(chunk, lv): fh.write(json.dumps({"idx": k[0], "norm": k[1], "answer": raw, "level": l}) + "\n")
    if stop: break
print(f"calls {j.calls}, errors {j.errors}, blocked {j.blocked}, no digit {j.noparse}, input tokens {j.in_tokens}, output tokens {j.out_tokens}, {time.time() - t0:.0f} s", flush=True)
