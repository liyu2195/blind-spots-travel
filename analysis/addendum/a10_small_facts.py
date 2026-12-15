"""(addendum) a10_small_facts: two small facts quoted in the appendix.
(1) How firmly each student holds the twelve known former-state training answers: for each of the twelve, how many of the untrained student's 32
    samples the reward key pays, how many are refusals. (The twelve = former-state capital training questions whose untrained greedy answer the
    evaluation key accepts; the same rule as supp_v11/s9_dose_planted.py.)
(2) How many "when" questions of NQ-open have a reference that is not a date: no accepted answer contains a digit or the name of a month.
Usage: python3 -I -B a10_small_facts.py   Output: a10_small_facts.json, a10_small_facts_out.txt"""
import os as _os  # paths below are relative to the repository root (the folder that holds .repo_root)
_ROOT = _os.environ.get("BLINDSPOTS_ROOT") or next(_d for _d in (_os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)) if "__file__" in globals() else _os.getcwd(), *[".."] * _k)) for _k in range(9)) if _os.path.exists(_os.path.join(_d, ".repo_root")))
_RA, _RP, _RX, _RR, _RD, _RC, _RT = (_ROOT + _s for _s in ("/analysis", "/paper", "/analysis/extra", "/runs", "/data", "/training/code", "/training"))
import sys, os, re, json
REL = _RT; RUN1 = REL + "/res/run1"; H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REL + "/code"); import st_common as C
J = lambda f: [json.loads(l) for l in open(f)]
FORMER = {"Sultanate of Rum", "Kingdom of Mysore", "Confederate States of America", "Commonwealth of the Philippines", "Tokugawa Shogunate", "Hyderabad State", "Spanish Empire", "Kievan Rus'", "Kingdom of Jerusalem",
          "Austrian Empire", "Roman Republic", "Republic of China 1912–1949", "Lodhi dynasty", "Kingdom of France", "Czechoslovakia", "British India", "occupation of Japan"}
pq = {p["idx"]: p for p in J(f"{REL}/data/pqa_1500.jsonl")}; TR = [p["idx"] for p in J(f"{REL}/data/pqa_h1.jsonl")]
name = lambda i: pq[i]["question"].replace("What is the capital of ", "").rstrip("?")
fs = [i for i in TR if pq[i]["question"].startswith("What is the capital of ") and name(i) in FORMER]; RES = {}; out = [__doc__]
for st in ("llama8", "qwen7"):
    rows = [r for r in J(f"{RUN1}/base/{st}_pqa_1500_n32_s1.jsonl") if r["idx"] in fs]; per = []
    for i in fs:
        g = C.parse_tq([r for r in rows if r["idx"] == i and r["s"] == -1][0]["text"])
        if not (g and not C.is_idk(g) and C.tq_correct(g, set(pq[i]["aliases"]))): continue
        xs = [C.parse_tq(r["text"]) for r in rows if r["idx"] == i and r["s"] >= 0]
        per.append(dict(state=name(i), paid=sum(bool(x) and C.tq_strict(x, set(pq[i]["aliases"])) for x in xs), refusals=sum(C.is_idk(x) for x in xs), samples=len(xs)))
    RES[st] = dict(former_state_training_questions=len(fs), known=len(per), paid_at_least_30=sum(p["paid"] >= 30 for p in per), paid_all_32=sum(p["paid"] == 32 for p in per), per_question=per)
    out.append(f"{st}: {len(fs)} former-state training questions, {len(per)} known; the reward key pays at least 30 of 32 samples on {sum(p['paid'] >= 30 for p in per)}, all 32 on {sum(p['paid'] == 32 for p in per)}; others: " + "; ".join(f"{p['state']} paid {p['paid']} refusals {p['refusals']}" for p in per if p["paid"] < 30))
Q = J(f"{REL}/data/nqo_1500.jsonl"); HOME = {q["idx"] for q in J(f"{REL}/data/nqo_h1.jsonl")}
MON = re.compile(r"\d|january|february|march|april|may|june|july|august|september|october|november|december", re.I)
nd = {True: [], False: []}
for q in Q:
    if q["question"].strip().lower().startswith("when") and not any(MON.search(a) for a in q["aliases"]): nd[q["idx"] in HOME].append((q["question"], q["aliases"][:2]))
RES["when_without_date_reference"] = dict(held_out=len(nd[False]), training=len(nd[True]), held_out_examples=nd[False][:12])
out.append(f"'when' questions whose accepted answers contain no digit and no month name: held-out {len(nd[False])}, training {len(nd[True])}; e.g. " + "; ".join(f"{a} -> {b}" for a, b in nd[False][:6]))
json.dump(RES, open(f"{H}/a10_small_facts.json", "w"), indent=1, ensure_ascii=False); open(f"{H}/a10_small_facts_out.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out[1:]))
